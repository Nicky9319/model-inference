"""EdgeSAM and FastSAM-s on the CPU, as a backend for ../web/ui.py. Testing only."""

import base64
import hashlib
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import fastsam
from common import mask_url, read_image, read_prompts
from edgesam import EdgeSam
from models import BY_KEY

WEIGHTS = Path("/weights")
THREADS = int(os.environ.get("THREADS", 8))
MAX_UPLOAD = 20 * 1024 * 1024
LOCK = threading.Lock()  # one job at a time, so timings are not contended
loaded = {}  # the model, its load time, and the last image's embedding


def memory_mb(field: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field):
            return round(int(line.split()[1]) / 1024)
    return 0


def segment_fastsam(key: str, body: dict) -> dict:
    prompts = read_prompts(body)
    if not prompts["points"] and not prompts["box"] and not prompts["text"]:
        raise ValueError("add a point, a box or text")
    image = read_image(base64.b64decode(body["image"]))
    with LOCK:
        loaded_now = key not in loaded
        if loaded_now:  # imported here so that EdgeSAM alone stays light
            import torch
            from ultralytics import FastSAM

            torch.set_num_threads(THREADS)
            started = time.perf_counter()
            loaded[key] = FastSAM(str(WEIGHTS / "FastSAM-s.pt")), round(time.perf_counter() - started, 3)
        model, load_seconds = loaded[key]
        cpu, started = time.process_time(), time.perf_counter()
        masks, scores = fastsam.predict(model, image, prompts, "cpu")
        done, cpu = time.perf_counter(), time.process_time() - cpu
    return {"masks": [mask_url(mask) for mask in masks], "scores": [round(s, 3) for s in scores], "stats": {
        "loaded_now": loaded_now, "load_seconds": load_seconds, "total_seconds": round(done - started, 3),
        "cpu_seconds": round(cpu, 2), "threads": THREADS, "memory_mb": memory_mb("VmRSS"),
        "peak_memory_mb": memory_mb("VmHWM"), "parameters_millions": BY_KEY[key]["params"]}}


def segment(key: str, body: dict) -> dict:
    if key == "fastsam-s":
        return segment_fastsam(key, body)
    if key != "edgesam":
        raise ValueError("only EdgeSAM and FastSAM-s run on the CPU")
    prompts = read_prompts(body)
    if not prompts["points"] and not prompts["box"]:
        raise ValueError("add a point or a box")
    data = base64.b64decode(body["image"])
    image = read_image(data)
    with LOCK:
        loaded_now = "model" not in loaded
        if loaded_now:
            started = time.perf_counter()
            loaded["model"] = EdgeSam(str(WEIGHTS / "encoder.onnx"), str(WEIGHTS / "decoder.onnx"), THREADS)
            loaded["load_seconds"] = round(time.perf_counter() - started, 3)
        digest = hashlib.sha256(data).hexdigest()
        cpu, started = time.process_time(), time.perf_counter()
        reused = loaded.get("digest") == digest
        if not reused:
            loaded["embedding"], loaded["digest"] = loaded["model"].encode(image), digest
        encoded = time.perf_counter()
        mask, score = loaded["model"].decode(*loaded["embedding"], image.size, prompts["points"], prompts["box"])
        done, cpu = time.perf_counter(), time.process_time() - cpu
    return {"masks": [mask_url(mask)], "scores": [round(score, 3)], "stats": {
        "loaded_now": loaded_now, "load_seconds": loaded["load_seconds"],
        "encode_seconds": 0 if reused else round(encoded - started, 3), "decode_seconds": round(done - encoded, 3),
        "embedding_reused": reused, "cpu_seconds": round(cpu, 2), "threads": THREADS,
        "memory_mb": memory_mb("VmRSS"), "peak_memory_mb": memory_mb("VmHWM"),
        "parameters_millions": BY_KEY[key]["params"]}}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status: int, data: dict):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(200, {"ok": True})

    def do_POST(self):
        url = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if url.path != "/segment" or not 0 < length <= MAX_UPLOAD:
                return self.reply(400, {"error": "POST up to 20 MB of JSON to /segment"})
            key = parse_qs(url.query).get("model", ["edgesam"])[0]
            self.reply(200, segment(key, json.loads(self.rfile.read(length))))
        except Exception as error:  # a bad upload should not look like a dead server
            self.reply(400, {"error": f"{type(error).__name__}: {error}"})


if __name__ == "__main__":
    print("ready on :8800", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8800), Handler).serve_forever()
