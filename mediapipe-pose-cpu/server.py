"""Local test page for a character drawing: its body joints, face points, silhouette and rough proportions.

Testing only, not part of the product. Upload a drawing, sketch or photo to ``POST /analyze`` (or use the page at ``/``)
and get back MediaPipe Pose Landmarker's 33 landmarks (eyes, ears, nose and mouth corners included), a skeleton drawn
over the picture, the silhouette, and a few distances. It runs on the CPU with one pose model file, which the
Dockerfile downloads and checks against a pinned sha256.

It serves on 127.0.0.1 unless ``--host`` says otherwise (the container binds 0.0.0.0 and compose.yml publishes it to
this machine only). Run natively, after ``pip install -r requirements.txt`` and downloading the model into
``models/`` (the Dockerfile has the URL)::

    python server.py
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import multiprocessing
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import parse_qs, urlparse

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "models" / "pose_landmarker_heavy.task"
PAGE = HERE / "page.html"
PORT = 8800
MAX_UPLOAD = 20 * 1024 * 1024  # bytes
DETECT_SIDE = 1536  # longest side the detector sees; landmarks are normalised, so drawing uses the full size
MAX_POSES = 4
DEFAULT_CONFIDENCE = 0.3  # MediaPipe's default is 0.5, which misses many drawings
LOW_VISIBILITY = 0.5  # landmarks below this are drawn grey and listed as guesses

# The 33 pose landmarks in MediaPipe's order. Odd indices are the subject's left side, even are right, 0 is the nose.
NAMES: tuple[str, ...] = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)
HEAD_LABELS: dict[int, str] = {
    0: "nose",
    1: "L eye in",
    2: "L eye",
    3: "L eye out",
    4: "R eye in",
    5: "R eye",
    6: "R eye out",
    7: "L ear",
    8: "R ear",
    9: "mouth L",
    10: "mouth R",
}
FACE_EDGES = [(1, 2), (2, 3), (4, 5), (5, 6), (0, 1), (0, 4), (9, 10), (7, 2), (8, 5)]
TORSO = {11, 12, 23, 24}
BODY_EDGES = [
    (11, 12),
    (23, 24),
    (11, 23),
    (12, 24),  # torso
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),  # subject's left arm and hand
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),  # subject's right arm and hand
    (23, 25),
    (25, 27),
    (27, 29),
    (27, 31),
    (29, 31),  # subject's left leg and foot
    (24, 26),
    (26, 28),
    (28, 30),
    (28, 32),
    (30, 32),  # subject's right leg and foot
]
FACE_COLOUR = (255, 196, 0, 255)
CENTRE_COLOUR = (80, 220, 120, 255)
LEFT_COLOUR = (70, 140, 255, 255)
RIGHT_COLOUR = (255, 90, 70, 255)
GREY = (150, 150, 150, 255)
MEASURE_PAIRS: dict[str, tuple[int, int]] = {
    "shoulder_width": (11, 12),
    "hip_width": (23, 24),
    "head_width_ears": (7, 8),
    "eye_span": (2, 5),
    "upper_arm_left": (11, 13),
    "forearm_left": (13, 15),
    "upper_arm_right": (12, 14),
    "forearm_right": (14, 16),
    "thigh_left": (23, 25),
    "shin_left": (25, 27),
    "thigh_right": (24, 26),
    "shin_right": (26, 28),
}


class BadInput(ValueError):
    """The request is wrong (unreadable image, bad query value): answered with HTTP 400."""


class DetectorCrashed(RuntimeError):
    """MediaPipe stopped while analysing this image: answered with HTTP 422, and the detector is restarted."""


@dataclass(frozen=True)
class Options:
    """The query settings of one analysis."""

    poses: int
    confidence: float


class Detector:
    """MediaPipe Pose Landmarker on the CPU, with one landmarker per (poses, confidence) pair made on first use.

    Runs inside the detector child process (see DetectorProcess), never in the HTTP server process.
    """

    def __init__(self, model: Path) -> None:
        """Remember the model file; no landmarker is created until one is needed."""
        self.model = model
        self._landmarkers: dict[tuple[int, float], vision.PoseLandmarker] = {}
        self._lock = threading.Lock()  # MediaPipe runs one image at a time here

    def warm(self) -> None:
        """Create the default landmarker now, so the first upload does not wait for the model to load."""
        self._landmarker(1, DEFAULT_CONFIDENCE)

    def detect(
        self, rgb: np.ndarray, poses: int, confidence: float
    ) -> tuple[list[list[tuple[float, float, float, float]]], list[np.ndarray]]:
        """Run the detector on an RGB array.

        Returns each person's 33 landmarks as (x, y, visibility, presence), with x and y normalised to the image, and
        each person's segmentation mask as a float array in [0, 1].
        """
        with self._lock:
            landmarker = self._landmarker(poses, confidence)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            result = landmarker.detect(image)
            people = [[(lm.x, lm.y, lm.visibility, lm.presence) for lm in person] for person in result.pose_landmarks]
            masks = [np.array(m.numpy_view(), dtype=np.float32, copy=True) for m in result.segmentation_masks or []]
        return people, [m.reshape(m.shape[:2]) for m in masks]

    def _landmarker(self, poses: int, confidence: float) -> vision.PoseLandmarker:
        """The landmarker for these settings, created and cached on first use. The caller holds the lock."""
        key = (poses, confidence)
        if key not in self._landmarkers:
            options = vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(self.model)),
                running_mode=vision.RunningMode.IMAGE,
                num_poses=poses,
                min_pose_detection_confidence=confidence,
                min_pose_presence_confidence=confidence,
                output_segmentation_masks=True,
            )
            self._landmarkers[key] = vision.PoseLandmarker.create_from_options(options)
        return self._landmarkers[key]


def _detector_worker(conn: Any, model: str) -> None:
    """Child process: load the detector, then answer one request at a time until the pipe closes."""
    detector = Detector(Path(model))
    detector.warm()
    conn.send("ready")
    while True:
        try:
            rgb, poses, confidence = conn.recv()
        except EOFError:
            return
        try:
            conn.send(("ok", detector.detect(rgb, poses, confidence)))
        except Exception as exc:  # a normal error: report it; a native abort kills this process instead
            conn.send(("error", f"{type(exc).__name__}: {exc}"))


class DetectorProcess:
    """The detector in a child process. MediaPipe's native code can abort the whole process on some images; the
    child takes that hit, the server answers with DetectorCrashed, and a fresh child is started on the next request.
    """

    REPLY_TIMEOUT = 120  # seconds a single image may take before the child is treated as stuck

    def __init__(self, model: Path) -> None:
        """Remember the model file; the child is started by warm() or on the first request."""
        self.model = model
        self._context = multiprocessing.get_context("spawn")
        self._conn: Any = None
        self._process: Any = None
        self._lock = threading.Lock()

    def warm(self) -> None:
        """Start the child and wait until the model is loaded."""
        with self._lock:
            self._ensure_started()

    def detect(
        self, rgb: np.ndarray, poses: int, confidence: float
    ) -> tuple[list[list[tuple[float, float, float, float]]], list[np.ndarray]]:
        """Run one image in the child. Raises DetectorCrashed if the child died or hung on it."""
        with self._lock:
            self._ensure_started()
            try:
                self._conn.send((np.ascontiguousarray(rgb), poses, confidence))
                if not self._conn.poll(self.REPLY_TIMEOUT):
                    raise TimeoutError("no reply from the detector")
                status, payload = self._conn.recv()
            except (EOFError, OSError, TimeoutError):
                self._reset()
                raise DetectorCrashed(
                    "MediaPipe stopped while analysing this image, so the detector was restarted. "
                    "Try a different image, or a clearer figure on a plain background."
                ) from None
            if status == "error":
                raise RuntimeError(payload)
            return payload

    def _ensure_started(self) -> None:
        """Start the child if it is not running. The caller holds the lock."""
        if self._process is not None and self._process.is_alive():
            return
        self._reset()
        parent, child = self._context.Pipe()
        process = self._context.Process(target=_detector_worker, args=(child, str(self.model)), daemon=True)
        process.start()
        child.close()
        try:
            if not parent.poll(300) or parent.recv() != "ready":
                raise RuntimeError("the detector did not start")
        except (EOFError, OSError, RuntimeError) as exc:
            parent.close()
            process.kill()
            process.join()
            raise RuntimeError(f"the detector failed to start: {exc}") from None
        self._conn, self._process = parent, process

    def _reset(self) -> None:
        """Forget the current child (if any) and make sure it is gone."""
        if self._conn is not None:
            self._conn.close()
        if self._process is not None:
            if self._process.is_alive():
                self._process.kill()
            self._process.join()
        self._conn, self._process = None, None


def decode(data: bytes) -> Image.Image:
    """The uploaded picture as RGB. Transparent areas (typical for sketches) are put on white first."""
    image = Image.open(io.BytesIO(data))
    image.load()
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
    return image.convert("RGB")


def analyse(data: bytes, options: Options, detector: Detector) -> dict[str, Any]:
    """Find the people in one uploaded picture and return their landmarks, measurements and drawn images."""
    started = time.perf_counter()
    try:
        image = decode(data)
    except Exception as exc:  # Pillow raises several types for a bad file
        raise BadInput("the upload is not a readable image (PNG, JPEG, WebP, GIF or BMP)") from exc
    width, height = image.size
    scale = min(1.0, DETECT_SIDE / max(width, height))
    small = (
        image if scale == 1.0 else image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    )
    people_raw, masks = detector.detect(np.asarray(small), options.poses, options.confidence)

    silhouette = np.zeros((height, width), dtype=bool)
    for mask in masks:
        mask_img = Image.fromarray((np.clip(mask, 0.0, 1.0) * 255).astype(np.uint8))
        silhouette |= np.asarray(mask_img.resize((width, height), Image.Resampling.BILINEAR)) >= 128

    people: list[dict[str, Any]] = []
    for index, lms in enumerate(people_raw):
        landmarks = [
            {
                "name": NAMES[j],
                "x": round(x * width, 1),
                "y": round(y * height, 1),
                "visibility": round(vis, 3),
                "presence": round(pres, 3),
            }
            for j, (x, y, vis, pres) in enumerate(lms)
        ]
        points = [(p["x"], p["y"]) for p in landmarks]
        visible = [p["visibility"] >= LOW_VISIBILITY for p in landmarks]
        people.append(
            {
                "index": index,
                "landmarks": landmarks,
                "measurements": measure(points, visible),
                "guessed": [p["name"] for p, seen in zip(landmarks, visible) if not seen],
            }
        )

    notes: list[str] = []
    if not people:
        notes.append(
            "No person found. Try a lower confidence (for example 0.1), or a clearer figure on a plain background."
        )
    if any(person["guessed"] for person in people):
        notes.append(
            f"Landmarks under visibility {LOW_VISIBILITY} are guesses: drawn grey, and any distance that uses one is left blank."
        )
    if options.poses > 1 and len(people) == options.poses:
        notes.append(f"All {options.poses} requested people were found; raise People if there may be more.")

    overlay = draw_overlay(image, people, silhouette)
    return {
        "image": {"width": width, "height": height},
        "settings": {"poses": options.poses, "confidence": options.confidence, "model": DEFAULT_MODEL.stem},
        "people": people,
        "notes": notes,
        "overlay_png": png_data_url(overlay),
        "silhouette_png": png_data_url(Image.fromarray((silhouette * 255).astype(np.uint8))),
        "seconds": round(time.perf_counter() - started, 2),
    }


def measure(points: list[tuple[float, float]], visible: list[bool]) -> dict[str, Any]:
    """Distances in pixels between landmarks, and each as a ratio of the torso length (shoulders to hips).

    A distance is None when any landmark it uses is a guess, so a hidden knee never produces a number.
    """

    def seen(*indices: int) -> bool:
        return all(visible[i] for i in indices)

    def between(a: int, b: int) -> float | None:
        return _dist(points[a], points[b]) if seen(a, b) else None

    torso = _dist(_mid(points[11], points[12]), _mid(points[23], points[24])) if seen(11, 12, 23, 24) else None
    pixels: dict[str, float | None] = {name: between(a, b) for name, (a, b) in MEASURE_PAIRS.items()}
    pixels["torso_length"] = torso
    pixels["eyes_to_mouth"] = (
        _dist(_mid(points[2], points[5]), _mid(points[9], points[10])) if seen(2, 5, 9, 10) else None
    )
    ratios = {name: (round(value / torso, 3) if value is not None and torso else None) for name, value in pixels.items()}
    rounded = {name: (round(value, 1) if value is not None else None) for name, value in pixels.items()}
    return {"pixels": rounded, "ratios_to_torso": ratios}


def edge_colour(a: int, b: int) -> tuple[int, int, int, int]:
    """Colour of one skeleton line: face, centre (torso), or the subject's left or right side."""
    if a <= 10 and b <= 10:
        return FACE_COLOUR
    if a in TORSO and b in TORSO:
        return CENTRE_COLOUR
    limb = b if a in TORSO else a
    return LEFT_COLOUR if limb % 2 else RIGHT_COLOUR


def joint_colour(index: int) -> tuple[int, int, int, int]:
    """Colour of one joint, following the same left, right, face and centre split as the lines."""
    if index == 0:
        return CENTRE_COLOUR
    if index <= 10:
        return FACE_COLOUR
    return LEFT_COLOUR if index % 2 else RIGHT_COLOUR


def draw_overlay(image: Image.Image, people: list[dict[str, Any]], silhouette: np.ndarray) -> Image.Image:
    """The picture with the silhouette tinted, then each person's skeleton and head labels on top."""
    base = image.convert("RGBA")
    if silhouette.any():
        tint = Image.new("RGBA", base.size, (0, 200, 255, 0))
        tint.putalpha(Image.fromarray((silhouette * 90).astype(np.uint8)))
        base = Image.alpha_composite(base, tint)
    draw = ImageDraw.Draw(base)
    short_side = min(base.size)
    line_width = max(2, round(short_side / 250))
    radius = max(3, round(short_side / 120))
    font = _label_font(max(10, round(short_side / 45)))
    for person in people:
        points = [(p["x"], p["y"]) for p in person["landmarks"]]
        visible = [p["visibility"] >= LOW_VISIBILITY for p in person["landmarks"]]
        for a, b in FACE_EDGES + BODY_EDGES:
            colour = edge_colour(a, b) if visible[a] and visible[b] else GREY
            draw.line([points[a], points[b]], fill=colour, width=line_width)
        for j, (x, y) in enumerate(points):
            colour = joint_colour(j) if visible[j] else GREY
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=colour, outline=(0, 0, 0, 255))
            if j in HEAD_LABELS and visible[j]:
                draw.text(
                    (x + radius + 2, y - radius),
                    HEAD_LABELS[j],
                    font=font,
                    fill=(255, 255, 255, 255),
                    stroke_width=max(1, line_width // 2),
                    stroke_fill=(0, 0, 0, 255),
                )
    return base.convert("RGB")


def png_data_url(image: Image.Image) -> str:
    """The image as a PNG data URL, so the page and a JSON reader both get it in one response."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def parse_options(query: str) -> Options:
    """The ``poses`` and ``confidence`` query values, checked against their limits."""
    params = parse_qs(query)
    try:
        poses = int(params.get("poses", ["1"])[0])
        confidence = float(params.get("confidence", [str(DEFAULT_CONFIDENCE)])[0])
    except ValueError as exc:
        raise ValueError("poses must be a whole number and confidence a decimal number") from exc
    if not 1 <= poses <= MAX_POSES:
        raise ValueError(f"poses must be between 1 and {MAX_POSES}")
    if not 0.05 <= confidence <= 0.95:
        raise ValueError("confidence must be between 0.05 and 0.95")
    return Options(poses=poses, confidence=round(confidence, 2))


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Straight-line distance between two points."""
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _mid(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    """Midpoint of two points."""
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _label_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """The default font at a readable size; falls back to Pillow's small bitmap font if sizing is unavailable."""
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):
        return ImageFont.load_default()


class Server(ThreadingHTTPServer):
    """HTTP server that holds the one shared detector."""

    detector: Detector


class Handler(BaseHTTPRequestHandler):
    """Serves the page, a health check, and ``POST /analyze`` with the raw image as the request body."""

    server_version = "CharacterSkeleton"

    def do_GET(self) -> None:
        """Serve the page at ``/`` and a health check at ``/healthz``."""
        path = urlparse(self.path).path
        if path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif path == "/healthz":
            self._send_json(200, {"ok": True})
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        """Analyse the uploaded image: the body is the file, with its image type in Content-Type."""
        url = urlparse(self.path)
        if url.path != "/analyze":
            self._send_json(404, {"error": "not found"})
            return
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            self._send_json(411, {"error": "send the image with a Content-Length header"})
            return
        size = int(length_header)
        if size <= 0:
            self._send_json(400, {"error": "the request body is empty"})
            return
        if size > MAX_UPLOAD:
            self.close_connection = True  # do not read the rest of an oversized body
            self._send_json(413, {"error": f"the image is larger than {MAX_UPLOAD // (1024 * 1024)} MB"})
            return
        data = self.rfile.read(size)
        try:
            options = parse_options(url.query)
            report = analyse(data, options, cast(Server, self.server).detector)
        except ValueError as exc:  # bad query values and BadInput (an unreadable image)
            self._send_json(400, {"error": str(exc)})
        except DetectorCrashed as exc:  # the image made MediaPipe stop; the server itself is fine
            traceback.print_exc()
            self._send_json(422, {"error": str(exc)})
        except Exception:
            traceback.print_exc()
            self._send_json(500, {"error": "analysis failed; see the server log"})
        else:
            self._send_json(200, report)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        """Send a JSON response."""
        self._send(status, "application/json", json.dumps(payload).encode("utf-8"))

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        """Send a response with its type and length; nothing is cached."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        """Print one line per request to stderr."""
        sys.stderr.write(f"{self.address_string()} {format % args}\n")


def main(argv: list[str] | None = None) -> None:
    """Parse the command line, load the model, and serve until interrupted."""
    parser = argparse.ArgumentParser(description="Character skeleton test page (MediaPipe Pose Landmarker, CPU).")
    parser.add_argument("--host", default="127.0.0.1", help="address to bind (the container uses 0.0.0.0)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="pose_landmarker .task file")
    args = parser.parse_args(argv)
    if not args.model.is_file():
        sys.exit(f"model not found: {args.model} (download it as the Dockerfile does)")
    detector = DetectorProcess(args.model)
    detector.warm()
    server = Server((args.host, args.port), Handler)
    server.detector = detector
    print(f"Character skeleton on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
