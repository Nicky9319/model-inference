"""Sketch2Pose test page: upload one sketch, run the upstream src/pose.py on the CPU, and return what it wrote.

Testing only. The upstream code needs the SMPL-X body model (see README.md). One run at a time: a run can take minutes.

    POST /analyze   raw image bytes in the body (Content-Type: image/*)  -> JSON with the output files
    GET  /files/<run-id>/<path>                                          -> one output file
    GET  /healthz                                                        -> {"ok": true}
    GET  /                                                               -> the page
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from PIL import Image

SRC = Path(os.environ.get("SKETCH2POSE_SRC", "/app/src"))
WORK = Path(os.environ.get("WORK_DIR", "/app/work"))
PYTHON = os.environ.get("SKETCH2POSE_PYTHON", sys.executable)
PAGE = Path(__file__).resolve().parent / "page.html"
PORT = int(os.environ.get("PORT", "8080"))
MAX_UPLOAD = 20 * 1024 * 1024  # bytes
RUN_TIMEOUT = int(os.environ.get("RUN_TIMEOUT", "3600"))  # seconds; the optimisation is slow on a CPU
MAX_LOG_LINES = 60

# The configuration upstream's run.sh uses for its main result.
POSE_ARGS = ["--device", "cpu", "--use-contacts", "--use-natural", "--use-cos", "--use-angle-transf"]

_lock = threading.Lock()  # one optimisation at a time


class BadInput(ValueError):
    """The upload is not an image: answered with HTTP 400."""


class RunFailed(RuntimeError):
    """pose.py exited with an error: answered with HTTP 422 and its log tail."""

    def __init__(self, message: str, log_tail: list[str]) -> None:
        super().__init__(message)
        self.log_tail = log_tail


def to_png(data: bytes) -> bytes:
    """Re-encode the upload as an RGB PNG, with any transparency put on white."""
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:  # Pillow raises several types for a bad file
        raise BadInput("the upload is not a readable image (PNG, JPEG, WebP, GIF or BMP)") from exc
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def run_pose(png: bytes, run_dir: Path) -> dict[str, Any]:
    """Save the image, run pose.py on it, and list what it wrote."""
    input_dir = run_dir / "input"
    output_dir = run_dir / "output"
    input_dir.mkdir(parents=True)
    output_dir.mkdir()
    image_path = input_dir / "sketch.png"
    image_path.write_bytes(png)

    command = [PYTHON, "src/pose.py", "--save-path", str(output_dir), "--img-path", str(image_path), *POSE_ARGS]
    started = time.perf_counter()
    try:
        done = subprocess.run(command, cwd=SRC, capture_output=True, text=True, timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        raise RunFailed(f"the run took longer than {RUN_TIMEOUT} seconds", _tail(exc.stdout, exc.stderr)) from None
    except OSError as exc:  # pose.py or the Python interpreter could not be started at all
        raise RunFailed(f"could not start pose.py: {exc}", []) from None
    elapsed = round(time.perf_counter() - started, 1)
    log_tail = _tail(done.stdout, done.stderr)
    if done.returncode != 0:
        raise RunFailed(f"pose.py exited with code {done.returncode}", log_tail)

    files = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(output_dir).as_posix()
            files.append({"path": rel, "bytes": path.stat().st_size})
    return {"elapsed_s": elapsed, "files": files, "log_tail": log_tail}


def _tail(stdout: Any, stderr: Any) -> list[str]:
    """The last lines of the run's output, decoded if needed."""

    def text(value: Any) -> str:
        if value is None:
            return ""
        return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)

    lines = (text(stdout) + "\n" + text(stderr)).splitlines()
    return [line for line in lines if line.strip()][-MAX_LOG_LINES:]


def analyse(data: bytes) -> dict[str, Any]:
    """One upload in, one run out. Holds the lock for the whole run."""
    png = to_png(data)
    run_id = uuid.uuid4().hex[:12]
    run_dir = WORK / run_id
    with _lock:
        result = run_pose(png, run_dir)
    return {"run_id": run_id, "status": "ok", **result}


class Server(ThreadingHTTPServer):
    """HTTP server; the results live under WORK, one folder per run."""


class Handler(BaseHTTPRequestHandler):
    """Serves the page, a health check, the analysis endpoint, and the output files."""

    server_version = "Sketch2PoseCPU"

    def do_GET(self) -> None:
        """Page, health check, or one output file."""
        path = urlparse(self.path).path
        if path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
        elif path == "/healthz":
            self._send_json(200, {"ok": True})
        elif path.startswith("/files/"):
            self._send_file(unquote(path[len("/files/") :]))
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        """Run the upstream pose estimation on the uploaded image."""
        if urlparse(self.path).path != "/analyze":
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
            report = analyse(data)
        except BadInput as exc:
            self._send_json(400, {"error": str(exc)})
        except RunFailed as exc:
            traceback.print_exc()
            self._send_json(422, {"error": str(exc), "log_tail": exc.log_tail})
        except Exception:
            traceback.print_exc()
            self._send_json(500, {"error": "analysis failed; see the server log"})
        else:
            self._send_json(200, report)

    def _send_file(self, rel: str) -> None:
        """Serve one file from a run's output folder, refusing anything outside WORK."""
        target = (WORK / rel).resolve()
        if WORK.resolve() not in target.parents or "output" not in target.relative_to(WORK.resolve()).parts:
            self._send_json(404, {"error": "not found"})
            return
        if not target.is_file():
            self._send_json(404, {"error": "not found"})
            return
        kind = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".html": "text/html; charset=utf-8",
            ".ply": "text/plain; charset=utf-8",
            ".pkl": "application/octet-stream",
        }.get(target.suffix.lower(), "application/octet-stream")
        self._send(200, kind, target.read_bytes())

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
    """Parse the command line and serve until interrupted."""
    parser = argparse.ArgumentParser(description="Sketch2Pose test page (CPU).")
    parser.add_argument("--host", default="127.0.0.1", help="address to bind (the container uses 0.0.0.0)")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args(argv)
    WORK.mkdir(parents=True, exist_ok=True)
    server = Server((args.host, args.port), Handler)
    print(f"Sketch2Pose on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
