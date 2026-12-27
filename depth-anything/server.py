"""The test page and its API. CPU runs happen here, each model in its own process; GPU runs go to Modal.

Testing only.
"""

import base64
import json
import multiprocessing
import os
import signal
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from models import BY_KEY, MODELS

try:
    if not Path(os.environ.get("MODAL_CONFIG_PATH", "~/.modal.toml")).expanduser().is_file():
        raise RuntimeError("no Modal login file")
    import gpu
    NO_GPU = ""
except Exception as error:  # the page still works on the CPU
    gpu, NO_GPU = None, f"{type(error).__name__}: {error}"

HERE = Path(__file__).resolve().parent
PORT = 8089  # as published on the host, see docker-compose.yml
HOSTS = (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
MAX_UPLOAD = 30 * 1024 * 1024
MAX_IMAGES = 6
SIZES = (392, 518, 700)
MAX_LOADED = int(os.environ.get("MAX_LOADED", "1"))  # model processes kept in memory
WORKERS = {}  # key -> (process, pipe, info), least recently used first
LOCK = threading.Lock()  # one job at a time, so timings are not contended


def memory_mb(field: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return round(int(line.split()[1]) / 1024)
    return 0


def serve(key: str, pipe):
    """Model process: load, then answer (images, options) messages until the pipe closes."""
    try:
        import torch

        import engine

        threads = int(os.environ.get("THREADS", "6"))
        torch.set_num_threads(threads)
        chosen = BY_KEY[key]
        started = time.perf_counter()
        runner = engine.HFDepth(chosen["repo"])
        info = {"load_seconds": round(time.perf_counter() - started, 2), "threads": threads} | engine.information(runner)
        from PIL import Image

        runner.predict(Image.new("RGB", (224, 224), "white"))  # warm-up
        pipe.send(("ok", info))
    except Exception as error:
        traceback.print_exc()
        pipe.send(("error", f"{type(error).__name__}: {error}"))
        return

    while True:
        try:
            images, options = pipe.recv()
        except EOFError:
            return
        try:
            try:
                Path("/proc/self/clear_refs").write_text("5")  # restart the peak-memory counter
            except OSError:
                pass
            wall, cpu = time.perf_counter(), time.process_time()
            result = engine.run(runner, chosen["kind"], images, **options)
            wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
            result["stats"] = info | {
                "inference_seconds": result.pop("inference_seconds"),
                "total_seconds": round(wall, 3),
                "cpu_seconds": round(cpu, 2),
                "peak_memory_mb": memory_mb("VmHWM"),
            }
            pipe.send(("ok", result))
        except Exception as error:
            traceback.print_exc()
            pipe.send(("error", f"{type(error).__name__}: {error}"))


def receive(pipe):
    try:
        return pipe.recv()
    except EOFError:
        return "error", "the model process died, possibly out of memory"


def stop(key: str):
    process, pipe, _ = WORKERS.pop(key)
    pipe.close()
    process.join(timeout=10)
    if process.is_alive():
        process.kill()


def worker(key: str):
    if key in WORKERS and WORKERS[key][0].is_alive():
        WORKERS[key] = WORKERS.pop(key)  # now the most recently used
        return WORKERS[key], False
    WORKERS.pop(key, None)
    while len(WORKERS) >= MAX_LOADED:
        stop(next(iter(WORKERS)))
    context = multiprocessing.get_context("spawn")
    pipe, child = context.Pipe()
    process = context.Process(target=serve, args=(key, child), daemon=True)
    process.start()
    child.close()
    status, info = receive(pipe)
    if status != "ok":
        process.join(timeout=5)
        raise RuntimeError(info)
    WORKERS[key] = (process, pipe, info)
    return WORKERS[key], True


def run_on_cpu(key: str, images: list, options: dict) -> dict:
    with LOCK:
        if BY_KEY[key]["gpu_only"]:
            raise RuntimeError("this model runs on the GPU only")
        (_, pipe, _), loaded_now = worker(key)
        pipe.send((images, options))
        status, result = receive(pipe)
    if status != "ok":
        raise RuntimeError(result)
    result["stats"]["loaded_now"] = loaded_now
    return result


def models() -> list:
    """Each model with the devices it can run on."""
    from huggingface_hub import try_to_load_from_cache

    ready, listed = None, []
    if gpu:
        try:
            ready = gpu.refresh()
        except Exception as error:  # Modal unreachable or login expired
            print(f"Modal: {type(error).__name__}: {error}", flush=True)
    for m in MODELS:
        devices = {}
        if not m["gpu_only"]:
            cached = any(isinstance(try_to_load_from_cache(m["repo"], n), str) for n in ("model.safetensors", "pytorch_model.bin"))
            devices["cpu"] = {"available": True, "cached": cached}
        if ready is not None:
            devices["gpu"] = {"cached": m["key"] in ready, "available": m["key"] in ready or m["kind"] != "dinov3"}
        listed.append(m | {"devices": devices})
    return listed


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
        if self.headers.get("Host") not in HOSTS:
            return self.fail(403, "forbidden")
        if self.path == "/":
            self.reply(200, (HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/models":
            self.reply(200, json.dumps({"models": models()}).encode())
        else:
            self.fail(404, "not found")

    def do_POST(self):
        origin = self.headers.get("Origin")  # other websites must not be able to start GPU jobs
        if self.headers.get("Host") not in HOSTS or (origin and origin.split("//")[-1] not in HOSTS):
            return self.fail(403, "forbidden")
        url = urlparse(self.path)
        if url.path != "/depth":
            return self.fail(404, "not found")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_UPLOAD:
                return self.fail(413, "upload is empty or over 30 MB")
            query = {name: values[0] for name, values in parse_qs(url.query).items()}
            key = query.get("model", "da2-s")
            if key not in BY_KEY:
                return self.fail(400, f"model must be one of {list(BY_KEY)}")
            size = int(query.get("size", 518))
            if size not in SIZES:
                return self.fail(400, f"size must be one of {SIZES}")
            images = [base64.b64decode(data) for data in json.loads(self.rfile.read(length))["images"]]
            if not 0 < len(images) <= MAX_IMAGES:
                return self.fail(400, f"send 1 to {MAX_IMAGES} images")
            options = {"size": size, "crop": query.get("crop", "1") == "1", "mask": query.get("mask", "1") == "1"}
            device = query.get("device", "cpu")
            if device not in ("cpu", "gpu"):
                return self.fail(400, "device must be cpu or gpu")
            if device == "gpu" and not gpu:
                return self.fail(400, f"GPU is not set up: {NO_GPU}")
            result = (gpu.run if device == "gpu" else run_on_cpu)(key, images, options)
        except Exception as error:  # a bad upload should not look like a dead server
            return self.fail(400, f"{type(error).__name__}: {error}")
        self.reply(200, json.dumps(result).encode())


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # so that `docker compose down` stops the Modal app
    print(f"ready on http://127.0.0.1:{PORT}" + (f" (CPU only: {NO_GPU})" if NO_GPU else ""), flush=True)
    try:
        ThreadingHTTPServer(("0.0.0.0", 8800), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
