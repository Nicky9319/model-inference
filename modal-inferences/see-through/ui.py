"""
Local test page for See-through. The page runs on this machine; the work runs on Modal.

  MODAL_ENVIRONMENT=paarth-rabbitlabs python ui.py      then open http://127.0.0.1:8093

Needs the `modal` package. Nothing is deployed: Ctrl+C stops the app and any run still going.
"""

import base64
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import modal

from app import app, infer, outputs, prepare, progress

PORT = 8093
PAGE = Path(__file__).parent / "page.html"
MAX_UPLOAD = 10 * 1024 * 1024
SAVED = Path(__file__).parent / "results" / "from-ui"  # finished runs, kept across restarts
REPORT = Path(__file__).parent / "results" / "report.json"  # notes on the tested runs
CONTAINER = deque(maxlen=300)  # last lines from `modal app logs`
KINDS = {".png": "image/png", ".psd": "image/vnd.adobe.photoshop", ".json": "application/json"}
LOCK = threading.Lock()  # several tabs poll at once; never show a half-finished job
UPLOADS = {}  # upload id -> (file stem, PNG bytes)
JOBS = {}  # run name -> {"call", "tblr_split", "started", "result", "error"}
EVENTS = []  # what this server did, newest last
CHECKS = {"modal": None, "upload": None}  # None = not tried yet, True = worked, False = failed


def log(message):
    EVENTS.append(f"{time.strftime('%H:%M:%S')}  {message}")
    del EVENTS[:-200]
    print(EVENTS[-1], flush=True)


def follow_logs(app_id):
    """Stream the running app's container logs into CONTAINER. Returns the process, to be stopped on exit."""
    process = subprocess.Popen(
        [sys.executable, "-m", "modal", "app", "logs", app_id, "-f"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        env={**os.environ, "PYTHONUNBUFFERED": "1", "NO_COLOR": "1", "COLUMNS": "200"},
    )

    def read():
        for line in process.stdout:
            line = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", line).rstrip()
            if line:
                CONTAINER.append(line)
        CONTAINER.append("(log stream ended)")

    threading.Thread(target=read, daemon=True).start()
    return process


def report():
    """The tested runs: the notes in report.json joined with each run's saved result."""
    rows = []
    for row in json.loads(REPORT.read_text()) if REPORT.is_file() else []:
        saved = SAVED / row["name"] / "job.json"
        if saved.is_file():
            rows.append({**row, **json.loads(saved.read_text())})
    return rows


def fetch(name, result):
    """Copy one finished run from the outputs Volume into results/from-ui/<name>/."""
    files = [f"{name}.psd", f"{name}_depth.psd", f"{name}.psd.json", "preview.png", f"{name}/src_img.png"]
    files += [layer["file"] for layer in result["layers"]]
    for file in files:
        local = SAVED / name / ("input.png" if file.endswith("src_img.png") else file)
        local.parent.mkdir(parents=True, exist_ok=True)
        with open(local, "wb") as f:
            for chunk in outputs.read_file(f"{name}/{file}"):
                f.write(chunk)


def save(name, job):
    keep = {k: job[k] for k in ("tblr_split", "started", "result")}
    (SAVED / name / "job.json").write_text(json.dumps(keep))


def load_saved():
    for path in SAVED.glob("*/job.json"):
        JOBS[path.parent.name] = {**json.loads(path.read_text()), "call": None, "error": None}


def status():
    try:
        progress.get("_ping")  # a real round trip to Modal
        CHECKS["modal"] = True
    except Exception as error:
        if CHECKS["modal"] is not False:
            log(f"Lost the connection to Modal: {error}")
        CHECKS["modal"] = False
    with LOCK:
        jobs = [job_state(name) for name in sorted(JOBS, key=lambda n: JOBS[n]["started"], reverse=True)]
    return {"checks": CHECKS, "events": EVENTS[-60:], "jobs": jobs}


def job_state(name):
    job = JOBS[name]
    info = {"name": name, "tblr_split": job["tblr_split"], "started": job["started"]}
    if job["result"] is None and job["error"] is None:
        try:
            result = job["call"].get(timeout=0)
            fetch(name, result)
            job["result"] = result
            save(name, job)
            log(f"{name}: finished, {len(result['layers'])} layers in {result['seconds']:.0f} s, "
                f"peak {result['peak_gpu_mib']} MiB")
        except TimeoutError:
            live = progress.get(name)
            if live and live["stage"] != job.get("stage"):
                job["stage"] = live["stage"]
                said = {"loading": "GPU started", "layers": "separating layers", "depth": "estimating depth",
                        "saving": "saving files"}
                log(f"{name}: {said[live['stage']]}")
            return {**info, "state": "running", "live": live, "waited": time.time() - job["started"]}
        except Exception as error:  # show the failure on the page
            job["error"] = f"{type(error).__name__}: {error}"
            log(f"{name}: FAILED, {job['error']}")
    if job["error"]:
        return {**info, "state": "failed", "error": job["error"], "stage": job.get("stage")}
    return {**info, "state": "done", "result": job["result"]}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def allowed(self):
        """Only this page may call the API: other websites cannot set X-UI without a preflight."""
        return self.local() and self.headers.get("X-UI") == "1"

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "forbidden"})
        if self.path == "/":
            return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/status" and self.allowed():
            return self.reply(200, status())
        if self.path == "/report" and self.allowed():
            return self.reply(200, report())
        if self.path == "/logs" and self.allowed():
            return self.reply(200, {"lines": list(CONTAINER)})
        # <img> and download links cannot send X-UI, so result files only get the Host check
        match = re.fullmatch(r"/results/([A-Za-z0-9_-]+)/((?:layers/)?[A-Za-z0-9_.-]+)", self.path)
        if match and ".." not in match[2]:
            path = SAVED / match[1] / match[2]
            if path.suffix in KINDS and path.is_file():
                return self.reply(200, path.read_bytes(), KINDS[path.suffix])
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
                stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(filename).stem).strip("-")[:40] or "upload"
                upload = f"{stem}-{hashlib.sha1(ready['png']).hexdigest()[:8]}"
                UPLOADS[upload] = ready["png"]
                ready["png"] = base64.b64encode(ready["png"]).decode()
                return self.reply(200, {**ready, "id": upload})
            if self.path == "/run":
                return self.reply(200, self.start(json.loads(body)))
            if self.path == "/cancel":
                name = json.loads(body)["name"]
                with LOCK:
                    JOBS[name]["call"].cancel()
                    JOBS[name]["error"] = "cancelled"
                log(f"{name}: stopped by you")
                return self.reply(200, {})
            self.reply(404, {"error": "not found"})
        except Exception as error:
            traceback.print_exc()
            self.reply(422, {"error": f"{type(error).__name__}: {error}"})

    def start(self, request):
        upload, tblr = str(request["id"]), bool(request.get("tblr_split"))
        if upload not in UPLOADS:
            raise ValueError("upload a picture first")
        name = upload + ("-lr" if tblr else "")
        with LOCK:
            old = JOBS.get(name)
            if old and old["result"] is None and old["error"] is None:
                return {}  # already running
            progress.pop(name, None)
            log(f"{name}: sent to Modal")
            call = infer.spawn(UPLOADS[upload], f"{name}.png", tblr)
            JOBS[name] = {"call": call, "tblr_split": tblr, "started": time.time(), "result": None, "error": None}
        return {}

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    load_saved()
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # `kill` cleans up like Ctrl+C
    with modal.enable_output(), app.run():
        log("Connected to Modal")
        print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
        logs = follow_logs(app.app_id)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            logs.terminate()
