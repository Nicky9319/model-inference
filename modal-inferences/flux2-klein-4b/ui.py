"""
Local test page for FLUX.2 klein 4B. The page runs on this machine; the work runs on Modal.

  MODAL_ENVIRONMENT=paarth-rabbitlabs python ui.py      then open http://127.0.0.1:8091

Needs the `modal` package. Nothing is deployed: Ctrl+C stops the app and any run still going.
"""

import collections
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from hashlib import sha1
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import modal

from app import DEFAULT_PROMPT, Model, app, prepare

PORT = 8091
HERE = Path(__file__).parent
PAGE = HERE / "page.html"
MAX_UPLOAD = 10 * 1024 * 1024
UPLOADS = HERE / "results" / "uploads"
SAVED = HERE / "results" / "from-ui"  # one folder per finished run, kept across restarts
SAMPLES = HERE / "results" / "testdata"  # optional: folders holding a.png, b.png, rough.png
TESTS = HERE / "results" / "gpu-test"  # outputs of the scripted tests, shown in the Report tab
VERDICTS = HERE / "results" / "verdicts.json"  # hand-written judgement per output
CONTAINER_LOG = collections.deque(maxlen=300)
LOG_COUNT = 0  # lines ever received, so the page knows when something is new
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
SLOTS = {"a": "frame_a", "b": "frame_b", "rough": "rough"}
LOCK = threading.Lock()  # several tabs poll at once; never show a half-finished job
JOBS = {}  # run id -> dict; "call" is set only while running
EVENTS = []  # what this server did, newest last
CHECKS = {"modal": None, "upload": None, "gpu": None}  # None = not tried yet, True = worked, False = failed


def log(message):
    EVENTS.append(f"{time.strftime('%H:%M:%S')}  {message}")
    del EVENTS[:-200]
    print(EVENTS[-1], flush=True)


def follow_logs(app_id):
    """Stream this app's container logs into CONTAINER_LOG."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "modal", "app", "logs", app_id, "-f"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )

    def read():
        global LOG_COUNT
        for line in proc.stdout:  # progress bars end in \r, which text mode also splits on
            line = ANSI.sub("", line).rstrip()
            if line:
                CONTAINER_LOG.append(line)
                LOG_COUNT += 1
        CONTAINER_LOG.append("(log stream ended)")
        LOG_COUNT += 1

    threading.Thread(target=read, daemon=True).start()
    return proc


def report():
    """Every finished run on disk, for the Report tab."""
    verdicts = json.loads(VERDICTS.read_text()) if VERDICTS.is_file() else {}
    sets = {(p.parent / "a.png").read_bytes() + p.read_bytes(): p.parent.name for p in SAMPLES.glob("*/rough.png")}
    runs = []
    for path in sorted(TESTS.glob("*.json")):
        meta = json.loads(path.read_text())
        name = path.stem
        base, tag = (name[:-3], name[-2:]) if name.endswith(("_p2", "_p3")) else (name, "p1")
        prompt = {"p1": "default", "p2": "keep pose", "p3": "rough first"}[tag]
        runs.append({**meta, "key": name, "set": base, "prompt_label": prompt, "out": f"gpu-test/{name}.png",
                     "source": "script"})
    for path in sorted(SAVED.glob("*/meta.json")):
        meta = json.loads(path.read_text())
        folder = path.parent
        inputs = (folder / "a.png").read_bytes() + (folder / "rough.png").read_bytes()
        prompt = meta.get("prompt", "")
        label = "default" if prompt == DEFAULT_PROMPT else "keep pose" if prompt.startswith("Clean up image 3") else "custom"
        runs.append({**meta, "key": folder.name, "set": sets.get(inputs, "own upload"), "prompt_label": label,
                     "out": f"from-ui/{folder.name}/out.png", "source": "page"})
    for run in runs:
        run.pop("sent", None)
        run["verdict"], run["note"] = verdicts.get(run["key"], ["not reviewed", ""])
    return {"runs": runs, "sets": sorted(sets.values())}


def keep_upload(png):
    UPLOADS.mkdir(parents=True, exist_ok=True)
    name = f"up-{sha1(png).hexdigest()[:10]}"
    (UPLOADS / f"{name}.png").write_bytes(png)
    return name


def load_saved():
    for path in sorted(SAVED.glob("*/meta.json"), key=lambda p: p.stat().st_mtime):
        JOBS[path.parent.name] = {**json.loads(path.read_text()), "call": None}


def finish(run, job):
    """Collect a finished call, if it has finished."""
    try:
        result = job["call"].get(timeout=0)
    except TimeoutError:
        return
    except Exception as error:  # show the failure on the page
        job.update(state="failed", error=f"{type(error).__name__}: {error}", call=None)
        CHECKS["gpu"] = False
        log(f"{run}: FAILED, {job['error']}")
        return
    folder = SAVED / run
    (folder / "out.png").write_bytes(result.pop("png"))
    for key in ("seconds", "load_seconds", "peak_gpu_mib", "gpu", "width", "height"):
        job[key] = result[key]
    job.update(state="done", call=None, wall_seconds=round(time.time() - job["sent"], 1))
    (folder / "meta.json").write_text(json.dumps({k: v for k, v in job.items() if k != "call"}, indent=2))
    CHECKS["gpu"] = True
    log(f"{run}: done, {job['seconds']} s on the GPU, {job['wall_seconds']} s in total, {job['peak_gpu_mib']} MiB")


def status():
    with LOCK:
        for run, job in JOBS.items():
            if job["call"]:
                finish(run, job)
        jobs = [{**{k: v for k, v in job.items() if k != "call"}, "run": run,
                 "elapsed": round(time.time() - job["sent"])} for run, job in JOBS.items()]
    containers = queued = None
    try:
        stats = Model().infer.get_current_stats()  # a real round trip to Modal
        containers, queued = stats.num_total_runners, stats.backlog
        CHECKS["modal"] = True
    except Exception as error:
        if CHECKS["modal"] is not False:
            log(f"Lost the connection to Modal: {error}")
        CHECKS["modal"] = False
    return {"checks": CHECKS, "containers": containers, "queued": queued, "events": EVENTS[-60:], "jobs": jobs}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def allowed(self):
        """Only this page may call the API: other websites cannot set X-UI without a preflight."""
        return self.local() and self.headers.get("X-UI") == "1"

    def do_GET(self):
        if self.path == "/":
            return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        # <img> cannot send X-UI, so pictures only check Host
        match = re.fullmatch(r"/img/(uploads/up-[0-9a-f]{10}|from-ui/[0-9a-z-]+/(?:a|b|rough|out)"
                             r"|gpu-test/[0-9a-z_]+|testdata/[0-9a-z_]+/(?:a|b|rough|truth))\.png", self.path)
        if match and self.local() and (HERE / "results" / f"{match[1]}.png").is_file():
            return self.reply(200, (HERE / "results" / f"{match[1]}.png").read_bytes(), "image/png")
        if self.path == "/status" and self.allowed():
            return self.reply(200, status())
        if self.path == "/logs" and self.allowed():
            return self.reply(200, {"count": LOG_COUNT, "lines": list(CONTAINER_LOG)})
        if self.path == "/report" and self.allowed():
            return self.reply(200, report())
        if self.path == "/config" and self.allowed():
            samples = sorted(p.parent.name for p in SAMPLES.glob("*/rough.png"))
            return self.reply(200, {"prompt": DEFAULT_PROMPT, "samples": samples})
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
                    png = prepare.remote(body, filename)
                except Exception as error:
                    CHECKS["upload"] = False
                    log(f"Could not convert {filename}: {error}")
                    raise
                CHECKS["upload"] = True
                log(f"Converted {filename} to PNG")
                return self.reply(200, {"id": keep_upload(png)})
            if self.path == "/sample":
                name = json.loads(body)["name"]
                if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                    raise ValueError("no such sample")
                ids = {slot: keep_upload((SAMPLES / name / f"{slot}.png").read_bytes()) for slot in SLOTS}
                log(f"Loaded test set {name}")
                return self.reply(200, ids)
            if self.path == "/run":
                return self.reply(200, self.start(json.loads(body)))
            if self.path == "/cancel":
                run = json.loads(body)["run"]
                with LOCK:
                    job = JOBS[run]
                    if job["call"]:
                        job["call"].cancel()
                        job.update(state="failed", error="stopped by you", call=None)
                        log(f"{run}: stopped by you")
                return self.reply(200, {})
            self.reply(404, {"error": "not found"})
        except Exception as error:
            traceback.print_exc()
            self.reply(422, {"error": f"{type(error).__name__}: {error}"})

    def start(self, request):
        ids = {slot: str(request[slot]) for slot in SLOTS}
        if not all(re.fullmatch(r"up-[0-9a-f]{10}", i) for i in ids.values()):
            raise ValueError("choose all three pictures first")
        prompt = str(request.get("prompt", "")).strip() or DEFAULT_PROMPT
        seed, steps = int(request["seed"]), int(request["steps"])
        if not (0 <= seed < 2**32 and 1 <= steps <= 20):
            raise ValueError("use a seed from 0 and 1-20 steps")
        with LOCK:  # held until the job is listed, so two quick presses cannot both get through
            if any(job["call"] for job in JOBS.values()):
                raise ValueError("a run is already going; wait for it or press Stop")
            return self.submit(ids, prompt, seed, steps)

    def submit(self, ids, prompt, seed, steps):
        run = f"{time.strftime('%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        folder = SAVED / run
        folder.mkdir(parents=True)
        for slot, name in ids.items():
            shutil.copy(UPLOADS / f"{name}.png", folder / f"{slot}.png")
        payload = {key: (folder / f"{slot}.png").read_bytes() for slot, key in SLOTS.items()}
        payload.update(prompt=prompt, seed=seed, steps=steps)
        JOBS[run] = {"state": "running", "prompt": prompt, "seed": seed, "steps": steps, "sent": time.time(),
                     "call": Model().infer.spawn(run, payload)}
        log(f"{run}: sent to Modal (seed {seed}, {steps} steps)")
        return {"run": run}

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    load_saved()
    # a plain `kill` should shut down like Ctrl+C, so the app and the log stream do not linger
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with modal.enable_output(), app.run():
        log("Connected to Modal")
        follower = follow_logs(app.app_id)
        print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            follower.terminate()
