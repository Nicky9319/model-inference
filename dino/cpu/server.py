"""Run DINO jobs on uploaded images with a chosen model. Testing only."""

import base64
import json
import multiprocessing
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import meta
from models import GPU_ONLY, MODELS
from worker import serve

HERE = Path(__file__).resolve().parent
# next to this file in the container, in ../web in the repository
PAGE = HERE / "page.html" if (HERE / "page.html").is_file() else HERE.parent / "web" / "page.html"
MAX_UPLOAD = 30 * 1024 * 1024
SIZES = (224, 448, 672)
REPOS = {key: repo for key, _, repo, _ in MODELS}
WORKERS = {}  # key -> (process, pipe, info)
LOCK = threading.Lock()  # one job at a time, so timings are not contended


def models() -> list:
    """Each model with the devices it can run on here. ui.py adds the GPU ones."""
    from huggingface_hub import try_to_load_from_cache  # here so that the Modal page can import this file without it

    listed = []
    for key, label, repo, gated in MODELS:
        devices = {}
        if key in meta.BACKBONES:  # DINOv3 from Meta's files, see fetch_weights.py
            found = all(Path(meta.FOLDER, name).is_file() for name in meta.needed(key))
            devices["cpu"] = {"available": found, "cached": found}
        elif key not in GPU_ONLY:
            cached = any(isinstance(try_to_load_from_cache(repo, name), str) for name in ("model.safetensors", "pytorch_model.bin"))
            devices["cpu"] = {"available": cached or not gated or bool(os.environ.get("HF_TOKEN")), "cached": cached}
        listed.append({"key": key, "label": label, "gpu_only": key in GPU_ONLY, "devices": devices})
    return listed


def default_model() -> str:
    wanted = os.environ.get("MODEL", "")
    available = [m["key"] for m in models() if m["devices"].get("cpu", {}).get("available") and not m["key"].startswith("d-")]
    for key in [k for k, repo in REPOS.items() if repo == wanted] + ["v3-b", "v2-b"]:
        if key in available:
            return key
    return available[0] if available else "v2-b"


def worker(key: str):
    """The running process for this model, started on first use."""
    if key in WORKERS and WORKERS[key][0].is_alive():
        return WORKERS[key], False
    context = multiprocessing.get_context("spawn")
    pipe, child = context.Pipe()
    process = context.Process(target=serve, args=(key, REPOS[key], child), daemon=True)
    process.start()
    child.close()
    status, info = receive(pipe)
    if status != "ok":
        process.join(timeout=5)
        raise RuntimeError(info)
    WORKERS[key] = (process, pipe, info)
    return WORKERS[key], True


def receive(pipe):
    try:
        return pipe.recv()
    except EOFError:
        return "error", "the model process died, possibly out of memory"


def run(key: str, job: str, images: list, options: dict) -> dict:
    with LOCK:
        if key in GPU_ONLY:
            raise RuntimeError("this model runs on the GPU only")
        (_, pipe, _), loaded_now = worker(key)
        pipe.send((job, images, options))
        status, result = receive(pipe)
    if status != "ok":
        raise RuntimeError(result)
    result["stats"]["loaded_now"] = loaded_now
    result["model"] = REPOS[key]
    return result


class Handler(BaseHTTPRequestHandler):
    def reply(self, status: int, body: bytes, content_type: str = "application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def fail(self, status: int, message: str):
        self.reply(status, json.dumps({"error": message}).encode())

    def do_GET(self):
        if self.path == "/" and not os.environ.get("BACKEND_ONLY"):
            self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/models":
            self.reply(200, json.dumps({"models": models(), "default": default_model()}).encode())
        else:
            self.fail(404, "not found")

    def do_POST(self):
        url = urlparse(self.path)
        job = url.path.strip("/")
        if job not in ("match", "segment", "hybrid", "depth"):
            return self.fail(404, "not found")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_UPLOAD:
                return self.fail(413, "upload is empty or over 30 MB")
            body = json.loads(self.rfile.read(length))
            query = {name: values[0] for name, values in parse_qs(url.query).items()}
            key = query.get("model") or ("d-da-s" if job == "depth" else default_model())
            allowed = [k for k in REPOS if k.startswith("d-") == (job == "depth")]
            if key not in allowed:
                return self.fail(400, f"model must be one of {allowed}")
            size = int(query.get("size", 448))
            if size not in SIZES:
                return self.fail(400, f"size must be one of {SIZES}")
            options = {"size": size, "lines_only": query.get("lines") == "1", "crop": query.get("crop", "1") == "1"}
            parts = min(max(int(query.get("parts", 6)), 2), 48)
            if job in ("match", "hybrid"):
                if job == "hybrid":
                    options["parts"] = parts
                options["all_matches"] = query.get("all") == "1"
                images = [base64.b64decode(body[name]) for name in ("a", "b")]
            else:
                if job == "depth":
                    options = {"size": size, "crop": options["crop"], "mask": query.get("mask", "1") == "1"}
                else:
                    options["parts"] = parts
                images = [base64.b64decode(body[name]) for name in ("a", "b") if body.get(name)]
                if not images:
                    return self.fail(400, "no image uploaded")
            result = run(key, job, images, options)
        except Exception as error:  # a bad upload should not look like a dead server
            return self.fail(400, f"{type(error).__name__}: {error}")
        self.reply(200, json.dumps(result).encode())


if __name__ == "__main__":
    print("ready on :8800", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8800), Handler).serve_forever()
