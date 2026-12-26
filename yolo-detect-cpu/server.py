"""Upload an SVG or image, get the objects YOLO finds in it back, on the CPU. Testing only."""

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
from PIL import Image
from ultralytics import YOLO, YOLOE

HERE = Path(__file__).resolve().parent
MAX_UPLOAD = 20 * 1024 * 1024
RENDER_WIDTH = 1280
MODELS = {
    "typed": YOLOE(str(HERE / "yoloe-26x-seg.pt")),  # finds the names you give it
    "everything": YOLO(str(HERE / "yoloe-26x-seg-pf.pt")),  # prompt-free, thousands of names
    "common": YOLO(str(HERE / "yolo26x.pt")),  # the 80 COCO classes
}
LOCK = threading.Lock()  # one inference at a time


def load_image(data: bytes, content_type: str) -> Image.Image:
    """Decode the upload onto a white background; SVGs are rasterised first."""
    if "svg" in content_type:
        # cairosvg's default safe mode refuses external files and XML entities.
        data = cairosvg.svg2png(bytestring=data, output_width=RENDER_WIDTH)
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(white, image).convert("RGB")


def data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def analyse(image: Image.Image, model: str, names: list[str], confidence: float, size: int, masks: bool) -> dict:
    started = time.perf_counter()
    with LOCK:
        if model == "typed":
            MODELS[model].set_classes(names)
        result = MODELS[model].predict(image, conf=confidence, imgsz=size, device="cpu", verbose=False)[0]
    seconds = round(time.perf_counter() - started, 2)
    objects = [
        {"name": result.names[int(box.cls)], "confidence": float(box.conf), "box_xyxy": box.xyxy[0].tolist()}
        for box in result.boxes
    ]
    if masks and result.masks is not None:  # the 80-class model has boxes only
        for item, polygon in zip(objects, result.masks.xy):
            item["outline_xy"] = polygon.round(1).tolist()
    pixels = np.ascontiguousarray(np.array(image)[..., ::-1])
    overlay = Image.fromarray(result.plot(img=pixels, masks=masks)[..., ::-1])
    return {"seconds": seconds, "width": image.width, "height": image.height, "objects": objects,
            "input_png": data_url(image), "overlay_png": data_url(overlay)}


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
            model = query.get("model", ["typed"])[0]
            if model not in MODELS:
                raise ValueError("model must be typed, everything or common")
            names = [n.strip() for n in query.get("names", [""])[0].split(",") if n.strip()]
            if model == "typed" and not names:
                raise ValueError("type at least one name to look for")
            size = int(query.get("size", ["640"])[0])
            if size not in (640, 960, 1280):
                raise ValueError("size must be 640, 960 or 1280")
            image = load_image(self.rfile.read(length), self.headers.get("Content-Type", ""))
            self.reply(200, json.dumps(analyse(image, model, names, confidence, size, query.get("masks", ["0"])[0] == "1")).encode())
        except Exception as exc:  # show the reason on the page
            self.reply(422, json.dumps({"error": str(exc)}).encode())


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8800), Handler).serve_forever()
