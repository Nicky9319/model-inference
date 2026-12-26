"""
Local test page for Sketch2Pose. The page runs on this machine; the work runs on Modal.

  MODAL_ENVIRONMENT=paarth-rabbitlabs python ui.py      then open http://127.0.0.1:8094

Needs the `modal` package. Nothing is deployed: Ctrl+C stops the app and any run still going.
Every run is saved in results/<run-id>/. Those files contain SMPL-X meshes (non-commercial): keep them private.
"""

import collections
import hashlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import modal

from app import app, infer, new_run_id, outputs, progress

PORT = 8094
PAGE = Path(__file__).parent / "page.html"
RESULTS = Path(__file__).parent / "results"
MAX_UPLOAD = 10 * 1024 * 1024
RUN_ID = r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}"
LOCK = threading.Lock()  # job threads write while the page polls
JOBS = {}  # run id -> what run.json holds, plus "call" while the run is going
EVENTS = []  # what this server did, newest last
CONTAINER_LOG = collections.deque(maxlen=300)  # newest last, from `modal app logs -f`
LOG_STATE = {"following": False}
START_LOCK = threading.Lock()  # so two quick clicks cannot start the same run twice
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
CHECKS = {"modal": None}  # None = not tried yet, True = worked, False = failed


def log(message):
    EVENTS.append(f"{time.strftime('%H:%M:%S')}  {message}")
    del EVENTS[:-200]
    print(EVENTS[-1], flush=True)


def save(run_id):
    keep = {k: v for k, v in JOBS[run_id].items() if k != "call"}
    (RESULTS / run_id / "run.json").write_text(json.dumps(keep, indent=1))


def load_saved():
    for path in sorted(RESULTS.glob("*/run.json")):
        job = json.loads(path.read_text())
        if job["state"] in ("running", "fetching"):
            job.update(state="failed", error="ui.py was stopped while this run was going")
        JOBS[path.parent.name] = job


def follow_logs(app_id):
    """Stream the app's container logs into CONTAINER_LOG. Returns the process so it can be killed on exit."""
    command = [sys.executable, "-m", "modal", "app", "logs", app_id, "-f", "--timestamps"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                               env={**os.environ, "PYTHONUNBUFFERED": "1", "COLUMNS": "250"})

    def read():
        for line in process.stdout:
            line = ANSI.sub("", line).rstrip()
            if line:
                CONTAINER_LOG.append(line[:240])
        LOG_STATE["following"] = False
        log("The container log stream ended")

    LOG_STATE["following"] = True
    threading.Thread(target=read, daemon=True).start()
    return process


def stage_seconds(run_id):
    """How long each fitting stage took, from when upstream wrote its picture (file times in the Volume)."""
    written = {e.path.split("/", 1)[1]: e.mtime for e in outputs.listdir(run_id, recursive=True)}
    previous, took = written.get("sketch.png"), {}
    for name in ("spin", "eft", "dc", "us"):
        now = written.get(f"sketch/{name}.png")
        if previous is None or now is None:
            break
        took[name], previous = now - previous, now
    return took


def fetch(run_id):
    """Copy the run's files from the outputs Volume into results/<run-id>/."""
    for entry in outputs.listdir(run_id, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE or "tfevents" in entry.path:
            continue
        target = RESULTS / entry.path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            for chunk in outputs.read_file(entry.path):
                handle.write(chunk)


def follow(run_id):
    """One thread per run: wait for the GPU call, then download what it wrote (also after a failure)."""
    job = JOBS[run_id]
    try:
        result, error = job["call"].get(), None
    except Exception as failure:
        result, error = {}, f"{type(failure).__name__}: {failure}"
    with LOCK:
        cancelled = job["state"] == "failed"
        if not cancelled:
            job["state"] = "fetching"
    took = {}
    try:
        fetch(run_id)
        took = stage_seconds(run_id)
    except Exception as failure:
        error = error or f"could not download the results: {failure}"
    with LOCK:
        if cancelled:
            return save(run_id)
        job.update(seconds=result.get("seconds"), peak_gpu_mib=result.get("peak_gpu_mib"),
                   total_seconds=round(time.time() - job["started"], 1),
                   state="failed" if error else "done", error=error, stage_seconds=took)
        save(run_id)
    log(f"{job['filename']}: FAILED, {error}" if error else
        f"{job['filename']}: done, {job['seconds']} s on the GPU, peak {job['peak_gpu_mib']} MiB")


def files_of(run_id):
    root = RESULTS / run_id
    return [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size}
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "run.json"]


def status():
    with LOCK:
        jobs = [(run_id, {k: v for k, v in job.items() if k != "call"}) for run_id, job in JOBS.items()]
    try:
        progress.get("_ping")  # a real round trip to Modal
        CHECKS["modal"] = True
    except Exception as error:
        if CHECKS["modal"] is not False:
            log(f"Lost the connection to Modal: {error}")
        CHECKS["modal"] = False
    listed = []
    for run_id, job in sorted(jobs, reverse=True):  # ids start with the date: newest first
        info = {"id": run_id, **job}
        if job["state"] == "running" and CHECKS["modal"]:
            info["live"] = progress.get(run_id)
        if job["state"] in ("done", "failed"):
            info["files"] = files_of(run_id)
        listed.append(info)
    return {"checks": CHECKS, "events": EVENTS[-60:], "jobs": listed}


def start(png, filename, pose_only=False):
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("send a PNG (the page converts other formats)")
    digest = hashlib.sha256(png).hexdigest() + ("-pose" if pose_only else "")
    with START_LOCK:
        with LOCK:
            if any(j.get("sha") == digest and j["state"] in ("running", "fetching") for j in JOBS.values()):
                raise ValueError("this picture is already running")
        return launch(png, filename, digest, pose_only)


def launch(png, filename, digest, pose_only):
    run_id = new_run_id()
    (RESULTS / run_id).mkdir(parents=True)
    (RESULTS / run_id / "sketch.png").write_bytes(png)
    call = infer.spawn(png, run_id, pose_only)
    with LOCK:
        JOBS[run_id] = {"filename": filename, "started": time.time(), "state": "running", "error": None, "call": call,
                        "sha": digest, "pose_only": pose_only}
        save(run_id)
    log(f"{filename}: sent to Modal as {run_id}")
    threading.Thread(target=follow, args=(run_id,), daemon=True).start()
    return {"id": run_id}


def cancel(run_id):
    with LOCK:
        job = JOBS[run_id]
        if job["state"] != "running":
            return {}
        job.update(state="failed", error="stopped by you")
    job["call"].cancel()
    log(f"{job['filename']}: stopped by you")
    return {}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        """Only this page may call the API: other websites cannot set X-UI without a preflight."""
        local = self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
        return local and self.headers.get("X-UI") == "1"

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if not self.allowed():
            return self.reply(403, {"error": "forbidden"})
        if path == "/status":
            return self.reply(200, status())
        if path == "/logs":
            return self.reply(200, {**LOG_STATE, "lines": list(CONTAINER_LOG)})
        match = re.fullmatch(rf"/files/({RUN_ID})/(.+)", path)
        if match:
            root = (RESULTS / match[1]).resolve()
            target = (root / unquote(match[2])).resolve()
            if root in target.parents and target.is_file():
                return self.reply(200, target.read_bytes(),
                                  "image/png" if target.suffix == ".png" else "application/octet-stream")
        match = re.fullmatch(rf"/zip/({RUN_ID})", path)
        if match and match[1] in JOBS:
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                for item in files_of(match[1]):
                    archive.write(RESULTS / match[1] / item["path"], item["path"])
            return self.reply(200, buffer.getvalue(), "application/zip")
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.allowed():
            return self.reply(403, {"error": "forbidden"})
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= MAX_UPLOAD:
            return self.reply(413, {"error": "send between 1 byte and 10 MB"})
        body = self.rfile.read(length)
        try:
            if self.path == "/run":
                return self.reply(200, start(body, self.headers.get("X-Filename", "upload"),
                                              self.headers.get("X-Pose-Only") == "1"))
            if self.path == "/cancel":
                return self.reply(200, cancel(json.loads(body)["id"]))
            self.reply(404, {"error": "not found"})
        except Exception as error:
            traceback.print_exc()
            self.reply(422, {"error": f"{type(error).__name__}: {error}"})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    load_saved()
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # `kill` stops the Modal app too, like Ctrl+C
    with modal.enable_output(), app.run():
        log("Connected to Modal")
        logs = follow_logs(app.app_id)
        print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            logs.terminate()
