"""
Local pose page for AniDiffusion. The page runs on this machine; the model runs on Modal.

  MODAL_ENVIRONMENT=paarth-rabbitlabs python ui.py      then open http://127.0.0.1:8097

Needs the `modal` package. Nothing is deployed: Ctrl+C stops the app. Drawings are saved in results/poses/.
"""

import base64
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import modal

from app import Drawer, app, characters, poses

PORT = 8097
PAGE = Path(__file__).parent / "page.html"
SAVED = Path(__file__).parent / "results" / "poses"
DATA = {}  # character -> its connections and poses
EVENTS = deque(maxlen=200)  # what this server did, newest last
CONTAINER = deque(maxlen=300)  # last lines from `modal app logs`


def log(message):
    EVENTS.append(f"{time.strftime('%H:%M:%S')}  {message}")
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


def draw(body: dict) -> dict:
    character = body["character"]
    names = DATA[character]["frames"][0]["joints"].keys()  # KeyError for an unknown character
    joints = {name: [float(v) for v in body["joints"][name][:2]] for name in names}
    log(f"{character}: pose sent to Modal")
    started = time.time()
    try:
        result = Drawer(character=character).draw.remote(joints)
    except Exception as error:
        log(f"{character}: FAILED, {type(error).__name__}: {error}")
        raise
    log(f"{character}: done in {time.time() - started:.1f} s ({result['seconds']} s drawing on {result['hardware']})")
    stem = SAVED / f"{time.strftime('%Y%m%d-%H%M%S')}-{character}"
    SAVED.mkdir(parents=True, exist_ok=True)
    for key in ("image", "skeleton"):
        stem.with_name(f"{stem.name}-{key}.png").write_bytes(base64.b64decode(result[key]))
    stem.with_name(f"{stem.name}-joints.json").write_text(json.dumps(joints))
    return result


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
        if self.path == "/":
            return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if not self.allowed():
            return self.reply(403, {"error": "forbidden"})
        if self.path == "/characters":
            return self.reply(200, DATA)
        if self.path == "/logs":
            return self.reply(200, {"events": list(EVENTS), "container": list(CONTAINER)})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        if not self.allowed() or self.path != "/draw" or not 0 < length <= 10_000:
            return self.reply(403, {"error": "forbidden"})
        try:
            self.reply(200, draw(json.loads(self.rfile.read(length))))
        except Exception as error:
            self.reply(422, {"error": f"{type(error).__name__}: {error}"})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # `kill` stops the Modal app too, like Ctrl+C
    with modal.enable_output(), app.run():
        log("Connected to Modal")
        logs = follow_logs(app.app_id)
        for name in characters.remote():
            DATA[name] = poses.remote(name)
            log(f"{name}: loaded {len(DATA[name]['frames'])} real poses")
        print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            logs.terminate()
