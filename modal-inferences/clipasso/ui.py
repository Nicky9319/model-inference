"""
Local test page for CLIPasso. The page runs on this machine; the work runs on Modal.

  MODAL_ENVIRONMENT=paarth-rabbitlabs python ui.py      then open http://127.0.0.1:8090

Needs the `modal` package. Nothing is deployed: Ctrl+C stops the app and any run still going.
"""

import base64
import json
import re
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import modal

from app import app, outputs, prepare, progress, run_name, sketch

PORT = 8090
PAGE = Path(__file__).parent / "page.html"
MAX_UPLOAD = 10 * 1024 * 1024
SAVED = Path(__file__).parent / "results" / "from-ui"  # finished runs, kept across restarts
SWEEP = Path(__file__).parent / "results" / "sweep"  # filled by fetch_report.py
LOCK = threading.Lock()  # several tabs poll at once; never show a half-finished job
JOBS = {}  # run name -> {"call", "target", "strokes", "iters", "result", "error"}
EVENTS = []  # what this server did, newest last
CHECKS = {"modal": None, "upload": None}  # None = not tried yet, True = worked, False = failed


def log(message):
    EVENTS.append(f"{time.strftime('%H:%M:%S')}  {message}")
    del EVENTS[:-200]
    print(EVENTS[-1], flush=True)


def save(name, job):
    SAVED.mkdir(parents=True, exist_ok=True)
    (SAVED / f"{name}.svg").write_text(job["svg"])
    keep = {k: job[k] for k in ("target", "strokes", "iters", "patience", "result", "svg")}
    (SAVED / f"{name}.json").write_text(json.dumps(keep))


def load_saved():
    for path in sorted(SAVED.glob("*.json"), key=lambda p: p.stat().st_mtime):
        JOBS[path.stem] = {**json.loads(path.read_text()), "call": None, "error": None}


def status():
    with LOCK:
        jobs = [job_state(name) for name in list(JOBS)]
    try:
        progress.get("_ping")  # a real round trip to Modal
        CHECKS["modal"] = True
    except Exception as error:
        if CHECKS["modal"] is not False:
            log(f"Lost the connection to Modal: {error}")
        CHECKS["modal"] = False
    return {"checks": CHECKS, "events": EVENTS[-60:], "jobs": jobs}


def job_state(name):
    job = JOBS[name]
    info = {"name": name, **{k: job[k] for k in ("target", "strokes", "iters", "patience")}}
    if job["result"] is None and job["error"] is None:
        try:
            result = job["call"].get(timeout=0)
            job["svg"] = b"".join(outputs.read_file(f"{name}/best_iter.svg")).decode()
            job["result"] = result
            save(name, job)
            log(f"{job['strokes']} strokes: finished, best loss {job['result']['best_loss']:.4f}")
        except TimeoutError:
            live = progress.get(name)
            if live and live["stage"] != job.get("stage"):
                job["stage"] = live["stage"]
                said = {"gpu": "GPU started", "loading": "loading models", "drawing": "drawing"}
                log(f"{job['strokes']} strokes: {said[live['stage']]}")
            return {**info, "state": "running", "live": live}
        except Exception as error:  # show the failure on the page
            job["error"] = f"{type(error).__name__}: {error}"
            log(f"{job['strokes']} strokes: FAILED, {job['error']}")
    if job["error"]:
        return {**info, "state": "failed", "error": job["error"], "stage": job.get("stage")}
    return {**info, "state": "done", "result": job["result"], "svg": job.get("svg")}


CONTAINER_LOGS = deque(maxlen=400)


def follow_container_logs(app_id):
    """Stream the containers' own stdout/stderr, as `docker logs -f` would."""
    command = [str(Path(sys.executable).parent / "modal"), "app", "logs", app_id, "-f", "--timestamps"]
    logs = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    def read():
        for line in logs.stdout:
            if line.strip():
                CONTAINER_LOGS.append(line.rstrip()[:400])
        CONTAINER_LOGS.append("(log stream ended; restart ui.py to reconnect)")

    threading.Thread(target=read, daemon=True).start()
    return logs


def collect():
    """Save finished runs even when no browser tab is asking."""
    while True:
        time.sleep(10)
        try:
            with LOCK:
                for name, job in list(JOBS.items()):
                    if job["result"] is None and job["error"] is None:
                        job_state(name)
        except Exception:
            traceback.print_exc()


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        """Only this page may call the API: other websites cannot set X-UI without a preflight."""
        local = self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
        return local and self.headers.get("X-UI") == "1"

    def do_GET(self):
        if self.path == "/":
            return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/status" and self.allowed():
            return self.reply(200, status())
        if self.path == "/logs" and self.allowed():
            return self.reply(200, list(CONTAINER_LOGS))
        if self.path == "/report" and self.allowed():
            runs = [{"name": p.parent.name, **json.loads(p.read_text())} for p in SWEEP.glob("*/summary.json")]
            return self.reply(200, runs)
        match = re.fullmatch(r"/frames/([A-Za-z0-9_-]+)", self.path)
        if match and self.allowed() and (SWEEP / match[1] / "frames.json").is_file():
            return self.reply(200, (SWEEP / match[1] / "frames.json").read_bytes())
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.allowed():
            return self.reply(403, {"error": "forbidden"})
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= MAX_UPLOAD:
            return self.reply(413, {"error": "send between 1 byte and 10 MB"})
        body = self.rfile.read(length)
        try:
            if self.path == "/prepare":
                filename = self.headers.get("X-Filename", "upload")
                log(f"Converting {filename}")
                try:
                    ready = prepare.remote(body, filename)
                except Exception as error:
                    CHECKS["upload"] = False
                    log(f"Could not convert {filename}: {error}")
                    raise
                CHECKS["upload"] = True
                log(f"Converted {filename} to PNG")
                ready["png"] = base64.b64encode(ready["png"]).decode()
                return self.reply(200, ready)
            if self.path == "/run":
                with LOCK:  # two tabs pressing Run together must not start the same paid run twice
                    started = self.start(json.loads(body))
                return self.reply(200, started)
            if self.path == "/cancel":
                job = JOBS[json.loads(body)["name"]]
                job["call"].cancel()
                job["error"] = "cancelled"
                log(f"{job['strokes']} strokes: stopped by you")
                return self.reply(200, {})
            self.reply(404, {"error": "not found"})
        except Exception as error:
            traceback.print_exc()
            self.reply(422, {"error": f"{type(error).__name__}: {error}"})

    def start(self, request):
        target, iters = str(request["id"]), int(request["iters"])
        counts = sorted({int(n) for n in request["strokes"]})  # up to 12; Modal runs 4 at a time
        patience = int(request.get("patience", 0))  # 0 = run exactly `iters`
        if patience and not (10 <= patience <= 1000 and patience % 10 == 0):
            raise ValueError("N must be a multiple of 10 from 10 to 1000 (loss is checked every 10 iterations)")
        if not re.fullmatch(r"up-[0-9a-f]{10}", target):
            raise ValueError("upload a picture first")
        if not (10 <= iters <= 2001 and counts and len(counts) <= 12 and 1 <= counts[0] and counts[-1] <= 256):
            raise ValueError("use 10-2001 iterations and 1-12 stroke counts between 1 and 256")
        target += ".png"
        for strokes in counts:
            name = run_name(target, strokes, iters, patience)
            if name in JOBS and JOBS[name]["result"] is None and JOBS[name]["error"] is None:
                continue  # already running
            progress.pop(name, None)
            JOBS.pop(name, None)  # a rerun moves to the end of the list
            log(f"{strokes} strokes, {iters} iterations: sent to Modal")
            JOBS[name] = {"call": sketch.spawn(target, strokes, iters, patience), "target": target, "strokes": strokes,
                          "iters": iters, "patience": patience, "result": None, "error": None}
        return {}

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    load_saved()
    with modal.enable_output(), app.run():
        log("Connected to Modal")
        threading.Thread(target=collect, daemon=True).start()
        logs = follow_container_logs(app.app_id)
        print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            logs.terminate()
