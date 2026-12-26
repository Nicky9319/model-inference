"""
Local test page for bizarre-pose-estimator. The page runs on this machine; the model runs on Modal.

  MODAL_ENVIRONMENT=paarth-rabbitlabs python ui.py      then open http://127.0.0.1:8096

Needs the `modal` package. Nothing is deployed: Ctrl+C stops the app. Runs are saved in results/<run-id>/.
"""

import json
import re
import signal
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import modal

from app import CpuModel, GpuModel, app

PORT = 8096
PAGE = Path(__file__).parent / "page.html"
RESULTS = Path(__file__).parent / "results"
MAX_UPLOAD = 10 * 1024 * 1024
RUN_ID = r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}"
MODELS = {"cpu": CpuModel, "gpu": GpuModel}
LOCK = threading.Lock()  # job threads write while the page polls
JOBS = {}  # run id -> what run.json holds
CALLS = {}  # run id -> Modal call, while running


def save(run_id):
    (RESULTS / run_id / "run.json").write_text(json.dumps(JOBS[run_id], indent=1))


def load_saved():
    for path in sorted(RESULTS.glob("*/run.json")):
        job = json.loads(path.read_text())
        if job["state"] == "running":
            job.update(state="failed", error="ui.py was stopped while this run was going")
        JOBS[path.parent.name] = job


def follow(run_id):
    """One thread per run: wait for Modal and save what comes back."""
    result, error = None, None
    try:
        result = CALLS[run_id].get()
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"
    with LOCK:
        CALLS.pop(run_id, None)
        job = JOBS[run_id]
        if job["state"] != "running":  # stopped by the user
            return
        job.update(state="failed" if error else "done", error=error,
                   total_seconds=round(time.time() - job["started"], 1))
        if result:
            (RESULTS / run_id / "result.json").write_text(json.dumps(result))
            job.update({k: result[k] for k in ("infer_seconds", "load_seconds", "hardware", "peak_gpu_mib")})
        save(run_id)
    print(f"{job['filename']} [{job['device']}]: {error or f'done in {job['total_seconds']} s'}", flush=True)


def start(png, filename, device):
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("send a PNG (the page converts other formats)")
    model = MODELS[device]
    run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    (RESULTS / run_id).mkdir(parents=True)
    (RESULTS / run_id / "input.png").write_bytes(png)
    call = model().infer.spawn(png)
    with LOCK:
        CALLS[run_id] = call
        JOBS[run_id] = {"filename": filename, "device": device, "started": time.time(),
                        "state": "running", "error": None}
        save(run_id)
    threading.Thread(target=follow, args=(run_id,), daemon=True).start()
    return {"id": run_id}


def cancel(run_id):
    with LOCK:
        job, call = JOBS[run_id], CALLS.get(run_id)
        if job["state"] != "running":
            return {}
        job.update(state="failed", error="stopped by you")
        save(run_id)
    call.cancel()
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
        if path == "/jobs":
            with LOCK:  # ids start with the date: newest first
                return self.reply(200, [{"id": i, **JOBS[i]} for i in sorted(JOBS, reverse=True)])
        match = re.fullmatch(rf"/files/({RUN_ID})/(input\.png|result\.json)", path)
        if match and (RESULTS / match[1] / match[2]).is_file():
            kind = "image/png" if match[2].endswith(".png") else "application/json"
            return self.reply(200, (RESULTS / match[1] / match[2]).read_bytes(), kind)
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
                name = unquote(self.headers.get("X-Filename", "picture"))
                return self.reply(200, start(body, name, self.headers.get("X-Device", "cpu")))
            if self.path == "/cancel":
                return self.reply(200, cancel(json.loads(body)["id"]))
            self.reply(404, {"error": "not found"})
        except Exception as error:
            self.reply(422, {"error": f"{type(error).__name__}: {error}"})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    load_saved()
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # `kill` stops the Modal app too, like Ctrl+C
    with modal.enable_output(), app.run():
        print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
