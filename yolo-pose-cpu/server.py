"""Upload an SVG or image, get YOLO26 pose keypoints back, on the CPU. Testing only."""

import base64
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cairosvg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
MAX_UPLOAD = 20 * 1024 * 1024
RENDER_WIDTH = 1280
MODEL = YOLO(str(HERE / "yolo26x-pose.pt"))
LOCK = threading.Lock()  # one inference at a time


def load_image(data: bytes, content_type: str) -> Image.Image:
    """Decode the upload onto a white background; SVGs are rasterised first."""
    if "svg" in content_type:
        # cairosvg's default safe mode refuses external files and XML entities.
        data = cairosvg.svg2png(bytestring=data, output_width=RENDER_WIDTH)
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(white, image).convert("RGB")


def fill_outline(image: Image.Image) -> Image.Image:
    """Turn a line drawing on white into a black silhouette, which the model can detect."""
    lines = image.convert("L").filter(ImageFilter.MinFilter(5))  # thicken to close small gaps
    mask = ImageOps.expand(lines.point(lambda v: 255 if v > 200 else 0), border=1, fill=255)
    ImageDraw.floodfill(mask, (0, 0), 128)  # mark the background reachable from the border
    mask = mask.crop((1, 1, image.width + 1, image.height + 1))
    return mask.point(lambda v: 255 if v == 128 else 0).convert("RGB")


def data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def analyse(image: Image.Image, confidence: float, size: int) -> dict:
    started = time.perf_counter()
    with LOCK:
        options = {"conf": confidence, "imgsz": size, "device": "cpu", "verbose": False}
        result = MODEL.predict(image, **options)[0]
        used = "image as uploaded"
        if len(result.boxes) == 0:  # bare outlines are usually missed
            retry = MODEL.predict(fill_outline(image), **options)[0]
            if len(retry.boxes):
                result, used = retry, "filled silhouette of the outline"
    seconds = round(time.perf_counter() - started, 2)
    people = []
    for index, box in enumerate(result.boxes):
        points = result.keypoints.data[index].tolist()
        people.append({
            "confidence": float(box.conf),
            "box_xyxy": box.xyxy[0].tolist(),
            "keypoints": [
                {"name": KEYPOINTS[i],
                 "x": x, "y": y, "confidence": c}
                for i, (x, y, c) in enumerate(points)
            ],
        })
    overlay = Image.fromarray(result.plot(img=np.ascontiguousarray(np.array(image)[..., ::-1]))[..., ::-1])
    return {"seconds": seconds, "width": image.width, "height": image.height, "people": people,
            "detected_on": used,
            "input_png": data_url(image), "overlay_png": data_url(overlay)}


KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


class Handler(BaseHTTPRequestHandler):
    def reply(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self.reply(200, (HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/healthz":
            self.reply(200, b'{"ok": true}')
        else:
            self.reply(404, b'{"error": "not found"}')

    def do_POST(self) -> None:
        url = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        if url.path != "/analyze" or not 0 < length <= MAX_UPLOAD:
            self.reply(400, b'{"error": "POST an image of up to 20 MB to /analyze"}')
            return
        try:
            query = parse_qs(url.query)
            confidence = float(query.get("confidence", ["0.25"])[0])
            size = int(query.get("size", ["640"])[0])
            if size not in (640, 960, 1280):
                raise ValueError("size must be 640, 960 or 1280")
            image = load_image(self.rfile.read(length), self.headers.get("Content-Type", ""))
            self.reply(200, json.dumps(analyse(image, confidence, size)).encode())
        except Exception as exc:  # show the reason on the page
            self.reply(422, json.dumps({"error": str(exc)}).encode())


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8800), Handler).serve_forever()
