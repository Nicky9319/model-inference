"""
Local test page for Qwen-Image-Edit-2511. The page runs on this machine; the model runs on a Modal GPU.

  MODAL_ENVIRONMENT=paarth-rabbitlabs python ui.py      then open http://127.0.0.1:8092

Needs the `modal` package. Nothing is deployed: Ctrl+C stops the app and any run still going.
"""

import base64
import collections
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import modal

from app import IMAGE_KEYS, SAMPLING, SMOKE_PROMPT, Model, app, progress

PORT = 8092
HERE = Path(__file__).parent
PAGE = HERE / "page.html"
HISTORY = HERE / "results" / "history"  # one folder per finished run
SAMPLES = HERE / "results" / "testsets"  # optional: <name>/{frame_a,frame_b,rough}.png
MAX_UPLOAD = 30 * 1024 * 1024
LOCK = threading.Lock()  # several tabs poll at once; never save a job twice
JOBS = {}  # run id -> {"call", "prompt", "seed", "steps", "sent", "images", "error"}
EVENTS = []
CHECKS = {"modal": None}  # None = not tried yet, True = worked, False = failed
LOGS = collections.deque(maxlen=300)  # (line number, text) from the containers
LOG_STREAM = None  # the `modal app logs -f` process
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
VERDICTS = HERE / "results" / "verdicts.json"  # optional: hand-written judgement per run


def log(message):
    EVENTS.append(f"{time.strftime('%H:%M:%S')}  {message}")
    del EVENTS[:-200]
    print(EVENTS[-1], flush=True)


def save(run, job, result):
    folder = HISTORY / run
    folder.mkdir(parents=True, exist_ok=True)
    for key in IMAGE_KEYS:
        (folder / f"{key}.png").write_bytes(job["images"][key])
    (folder / "out.png").write_bytes(result.pop("png"))
    meta = {k: job[k] for k in ("prompt", "seed", "steps", "sample")}
    meta.update(result, wall_seconds=round(time.time() - job["sent"], 1))
    (folder / "meta.json").write_text(json.dumps(meta))
    return meta


def collect():
    """Save finished runs even when no page is open to ask for them."""
    while True:
        time.sleep(5)
        try:
            status()
        except Exception:
            traceback.print_exc()


def follow_logs(app_id):
    """Stream the app's container logs into LOGS."""
    global LOG_STREAM
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "COLUMNS": "200"}
    LOG_STREAM = subprocess.Popen([sys.executable, "-m", "modal", "app", "logs", app_id, "-f"], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    def read(stream):
        number = 0
        for line in stream:
            line = ANSI.sub("", line).rstrip()
            if line:
                number += 1
                LOGS.append((number, line))

    threading.Thread(target=read, args=(LOG_STREAM.stdout,), daemon=True).start()


def report():
    verdicts = json.loads(VERDICTS.read_text()) if VERDICTS.is_file() else {"summary": "", "runs": {}}
    runs = []
    for run in reversed(history()):  # oldest first
        judged = verdicts["runs"].get(run["id"], {})
        name = judged.get("set") or run.get("sample") or ""
        runs.append({**run, "set": name, "grade": judged.get("grade", "not judged"), "note": judged.get("note", ""),
                     "truth": bool(name) and (SAMPLES / name / "truth.png").is_file()})
    return {"summary": verdicts["summary"], "runs": runs}


def history():
    runs = sorted(HISTORY.glob("*/meta.json"), reverse=True)[:50]  # ids start with the date
    return [{"id": p.parent.name, **json.loads(p.read_text())} for p in runs]


def status():
    with LOCK:
        running = []
        for run, job in list(JOBS.items()):
            info = {"id": run, **{k: job[k] for k in ("prompt", "seed", "steps")}}
            if job["error"] is None:
                try:
                    meta = save(run, job, job["call"].get(timeout=0))
                    del JOBS[run]
                    log(f"{run}: finished in {meta['seconds']} s, peak {meta['peak_gpu_mib']} MiB")
                    continue
                except TimeoutError:
                    info.update(state="running", elapsed=round(time.time() - job["sent"]))
                except Exception as error:  # show the failure on the page
                    job["error"] = f"{type(error).__name__}: {error}"
                    log(f"{run}: FAILED, {job['error']}")
            if job["error"]:
                info.update(state="failed", error=job["error"])
            running.append(info)
    gpu = None
    try:
        gpu = progress.get("_gpu")  # also a real round trip to Modal
        for info in running:
            info["progress"] = progress.get(info["id"])
        CHECKS["modal"] = True
    except Exception as error:
        if CHECKS["modal"] is not False:
            log(f"Lost the connection to Modal: {error}")
        CHECKS["modal"] = False
    if not any(i["state"] == "running" for i in running):
        gpu = None  # the container stops when idle, so an old "ready" would be wrong
    return {"checks": CHECKS, "gpu": gpu, "events": EVENTS[-60:], "jobs": running, "history": history()}


def start(request):
    images = {key: base64.b64decode(request[key]) for key in IMAGE_KEYS}
    if not all(data.startswith(b"\x89PNG") for data in images.values()):
        raise ValueError("choose all three pictures first")
    prompt = str(request["prompt"]).strip()
    seed, steps = int(request["seed"]), int(request["steps"])
    if not prompt or not (1 <= steps <= 100 and 0 <= seed < 2**32):
        raise ValueError("give a prompt, a seed from 0 and 1-100 steps")
    with LOCK:  # a second press must not pay for the same picture twice
        if any(j["error"] is None and (j["images"], j["prompt"], j["seed"], j["steps"]) == (images, prompt, seed, steps)
               for j in JOBS.values()):
            raise ValueError("this exact run is already going; change the seed to run it again")
    sample = str(request.get("sample", ""))
    if not re.fullmatch(r"[A-Za-z0-9_-]*", sample):
        raise ValueError("bad sample name")
    run = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    call = Model().infer.spawn(run, {**images, "prompt": prompt, "seed": seed, "steps": steps})
    with LOCK:
        JOBS[run] = {"call": call, "prompt": prompt, "seed": seed, "steps": steps, "sample": sample,
                     "sent": time.time(), "images": images, "error": None}
    log(f"{run}: sent to Modal ({steps} steps, seed {seed})")


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def allowed(self):
        """Only this page may call the API: other websites cannot set X-UI without a preflight."""
        return self.local() and self.headers.get("X-UI") == "1"

    def do_GET(self):
        if self.path == "/" and self.local():
            return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/status" and self.allowed():
            return self.reply(200, status())
        if self.path == "/report" and self.allowed():
            return self.reply(200, report())
        if self.path == "/logs" and self.allowed():
            following = LOG_STREAM is not None and LOG_STREAM.poll() is None
            return self.reply(200, {"following": following, "lines": list(LOGS)})
        if self.path == "/setup" and self.allowed():
            samples = sorted(p.name for p in SAMPLES.glob("*") if (p / "rough.png").is_file())
            return self.reply(200, {"prompt": SMOKE_PROMPT, "steps": SAMPLING["num_inference_steps"],
                                    "samples": samples})
        # pictures: an <img> tag cannot send X-UI, so only the Host is checked
        match = re.fullmatch(r"/(history|samples)/([A-Za-z0-9_-]+)/(frame_a|frame_b|rough|out|truth)\.png", self.path)
        if match and self.local():
            path = (HISTORY if match[1] == "history" else SAMPLES) / match[2] / f"{match[3]}.png"
            if path.is_file():
                return self.reply(200, path.read_bytes(), "image/png")
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.allowed():
            return self.reply(403, {"error": "forbidden"})
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= MAX_UPLOAD:
            return self.reply(413, {"error": "send between 1 byte and 30 MB"})
        body = self.rfile.read(length)
        try:
            if self.path == "/run":
                start(json.loads(body))
                return self.reply(200, {})
            if self.path == "/cancel":  # also removes a failed run from the list
                run = json.loads(body)["id"]
                with LOCK:
                    job = JOBS.pop(run)
                if job["error"] is None:
                    job["call"].cancel()
                    log(f"{run}: stopped by you")
                return self.reply(200, {})
            self.reply(404, {"error": "not found"})
        except Exception as error:
            traceback.print_exc()
            self.reply(422, {"error": f"{type(error).__name__}: {error}"})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    with modal.enable_output(), app.run():
        progress.pop("_gpu", None)
        log("Connected to Modal")
        threading.Thread(target=collect, daemon=True).start()
        print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
        follow_logs(app.app_id)

        def stop(*_):  # `kill` should stop the app and the log stream like Ctrl+C does
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, stop)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            LOG_STREAM.kill()
