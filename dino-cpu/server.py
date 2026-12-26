"""Run DINO jobs on uploaded images with a chosen model. Testing only."""

import base64
import json
import multiprocessing
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from huggingface_hub import try_to_load_from_cache

from worker import serve

HERE = Path(__file__).resolve().parent
MAX_UPLOAD = 30 * 1024 * 1024
SIZES = (224, 448, 672)
V3 = "facebook/dinov3-{}-pretrain-lvd1689m"
MODELS = [  # key, label, Hugging Face repository, gated
    ("v2-s", "DINOv2 ViT-S (22M)", "facebook/dinov2-small", False),
    ("v2-b", "DINOv2 ViT-B (86M)", "facebook/dinov2-base", False),
    ("v2-l", "DINOv2 ViT-L (304M)", "facebook/dinov2-large", False),
    ("v3-s", "DINOv3 ViT-S (21M)", V3.format("vits16"), True),
    ("v3-b", "DINOv3 ViT-B (86M)", V3.format("vitb16"), True),
    ("v3-l", "DINOv3 ViT-L (303M)", V3.format("vitl16"), True),
]
REPOS = {key: repo for key, _, repo, _ in MODELS}
WORKERS = {}  # key -> (process, pipe, info)
LOCK = threading.Lock()  # one job at a time, so timings are not contended


def models() -> list:
    listed = []
    for key, label, repo, gated in MODELS:
        cached = isinstance(try_to_load_from_cache(repo, "model.safetensors"), str)
        listed.append({"key": key, "label": label, "cached": cached, "available": cached or not gated or bool(os.environ.get("HF_TOKEN"))})
    return listed


def default_model() -> str:
    wanted = os.environ.get("MODEL", "")
    available = [m["key"] for m in models() if m["available"]]
    for key in [k for k, repo in REPOS.items() if repo == wanted] + ["v3-b", "v2-b"]:
        if key in available:
            return key
    return available[0]


def worker(key: str):
    """The running process for this model, started on first use."""
    if key in WORKERS and WORKERS[key][0].is_alive():
        return WORKERS[key], False
    context = multiprocessing.get_context("spawn")
    pipe, child = context.Pipe()
    process = context.Process(target=serve, args=(REPOS[key], child), daemon=True)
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
        if self.path == "/":
            self.reply(200, (HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/models":
            self.reply(200, json.dumps({"models": models(), "default": default_model()}).encode())
        else:
            self.fail(404, "not found")

    def do_POST(self):
        url = urlparse(self.path)
        job = url.path.strip("/")
        if job not in ("match", "segment", "hybrid"):
            return self.fail(404, "not found")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_UPLOAD:
                return self.fail(413, "upload is empty or over 30 MB")
            body = json.loads(self.rfile.read(length))
            query = {name: values[0] for name, values in parse_qs(url.query).items()}
            key = query.get("model") or default_model()
            if key not in REPOS:
                return self.fail(400, f"model must be one of {list(REPOS)}")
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
