"""
The one DINO page: CPU runs go to the local dino-cpu service, GPU runs to Modal.

  ../start.sh                # starts the CPU side too, then this
  MODAL_ENVIRONMENT=paarth-rabbitlabs python ui.py      # then open http://127.0.0.1:8088

Needs the `modal` package. Nothing is deployed: Ctrl+C stops the app.
"""

import json
import signal
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import modal

DINO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(DINO / "gpu"), str(DINO / "cpu")]

from app import app, download, downloaded, marker, meta, present, runner_for, token

import server  # from ../cpu

PORT = 8088
CPU_SERVICE = "http://127.0.0.1:8189"  # the dino-cpu container, which serves no page of its own
HOSTS = (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
have = set()
HISTORY = DINO / "data" / "timings.jsonl"  # one line per successful run, kept across restarts
HISTORY_LOCK = threading.Lock()


def record(device: str, job: str, key: str, size: int, images: int, stats: dict, waited: float):
    """waited is the whole request as the page sees it, so it includes starting a cold GPU."""
    kept = ("inference_seconds", "total_seconds", "load_seconds", "loaded_now", "peak_memory_mb")
    line = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "model": key, "device": device, "job": job, "size": size,
            "images": images, "waited_seconds": round(waited, 2)} | {name: stats.get(name) for name in kept}
    HISTORY.parent.mkdir(exist_ok=True)
    with HISTORY_LOCK, HISTORY.open("a") as out:
        out.write(json.dumps(line) + "\n")


def summary() -> list:
    """Typical figures per model, device, task, size and number of images."""
    groups = {}
    for text in HISTORY.read_text().splitlines() if HISTORY.is_file() else []:
        try:
            line = json.loads(text)
            key = tuple(line[name] for name in ("model", "device", "job", "size", "images"))
        except (ValueError, KeyError):
            continue  # a half-written line must not hide the rest
        groups.setdefault(key, []).append(line)
    labels = {key: label for key, label, _, _ in server.MODELS}
    middle = lambda lines, name: round(statistics.median(l[name] for l in lines), 3) if lines else None
    return [{"model": labels.get(key[0], key[0]), "device": key[1], "job": key[2], "size": key[3], "images": key[4],
             "runs": len(lines), "inference_seconds": middle(lines, "inference_seconds"),
             "fastest_seconds": min(l["inference_seconds"] for l in lines),
             "slowest_seconds": max(l["inference_seconds"] for l in lines),
             "load_seconds": middle([l for l in lines if l["loaded_now"]], "load_seconds"),
             "waited_seconds": middle(lines, "waited_seconds"), "last": lines[-1]["at"]}
            for key, lines in sorted(groups.items())]


def from_meta(key: str) -> bool:
    return key == meta.DEPTH_KEY or key in meta.FEATURES


def cpu_models() -> dict:
    """What the local service offers; nothing if it is not running."""
    try:
        with urllib.request.urlopen(f"{CPU_SERVICE}/models", timeout=5) as response:
            return {m["key"]: m["devices"].get("cpu") for m in json.load(response)["models"]}
    except OSError:
        return {}


def models() -> list:
    have.update(downloaded())
    local, listed = cpu_models(), []
    for key, label, repo, gated in server.MODELS:
        cached = present(key, repo, have)
        devices = {"gpu": {"cached": cached, "available": cached or (not from_meta(key) and (not gated or bool(token())))}}
        if local.get(key):
            devices["cpu"] = local[key]
        listed.append({"key": key, "label": label, "gpu_only": key in server.GPU_ONLY, "devices": devices})
    return listed


def run_on_gpu(key: str, job: str, images: list, options: dict) -> dict:
    repo = server.REPOS[key]
    if not present(key, repo, have):
        have.update(downloaded())
    if not present(key, repo, have):
        if from_meta(key):
            raise RuntimeError("weights not in the Volume, see fetch_meta in the README")
        download.remote(repo)
        have.add(marker(repo))
    started = time.perf_counter()
    result = runner_for(key).run.remote(key, job, repo, images, options)
    record("gpu", job, key, options["size"], len(images), result["stats"], time.perf_counter() - started)
    return result


class Handler(server.Handler):
    def do_GET(self):
        if self.headers.get("Host") not in HOSTS:
            return self.fail(403, "forbidden")
        if self.path == "/timings":
            return self.reply(200, json.dumps(summary()).encode())
        super().do_GET()

    def do_POST(self):
        origin = self.headers.get("Origin")  # other websites must not be able to start GPU jobs
        if self.headers.get("Host") not in HOSTS or (origin and origin.split("//")[-1] not in HOSTS):
            return self.fail(403, "forbidden")
        if parse_qs(urlparse(self.path).query).get("device") == ["gpu"]:
            return super().do_POST()  # server.run is run_on_gpu
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= server.MAX_UPLOAD:
            return self.fail(413, "upload is empty or over 30 MB")
        body, url = self.rfile.read(length), urlparse(self.path)
        request = urllib.request.Request(CPU_SERVICE + self.path, body)
        try:
            started = time.perf_counter()
            with urllib.request.urlopen(request, timeout=900) as response:
                answer = response.read()
            query = {name: values[0] for name, values in parse_qs(url.query).items()}
            record("cpu", url.path.strip("/"), query.get("model", ""), int(query.get("size", 448)),
                   sum(1 for data in json.loads(body).values() if data), json.loads(answer)["stats"], time.perf_counter() - started)
            self.reply(200, answer)
        except urllib.error.HTTPError as error:
            self.reply(error.code, error.read())
        except OSError as error:
            self.fail(502, f"the local CPU service did not answer ({error}); start it with docker compose up -d in dino/cpu")

    def log_message(self, *args):
        pass


server.models, server.run = models, run_on_gpu

if __name__ == "__main__":
    web = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # `kill` stops the Modal app too, like Ctrl+C
    with modal.enable_output(), app.run():
        print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
        try:
            web.serve_forever()
        except KeyboardInterrupt:
            pass
