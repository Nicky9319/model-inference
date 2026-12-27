"""
The one SAM page: CPU runs go to the local sam-cpu service, GPU runs to Modal.

  ../start.sh                                            # starts the CPU side too, then this
  MODAL_ENVIRONMENT=paarth-rabbitlabs python ui.py       # then open http://127.0.0.1:8090

Needs the `modal` package. Nothing is deployed: Ctrl+C stops the app.
"""

import base64
import json
import signal
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import modal

SAM = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(SAM / "gpu"), str(SAM / "core")]

from app import TOKEN, Model, app, download, downloaded, marker  # noqa: E402
from common import read_prompts  # noqa: E402
from models import BY_KEY, MODELS  # noqa: E402

PORT = 8090
CPU_SERVICE = "http://127.0.0.1:8190"
HOSTS = (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
MAX_UPLOAD = 20 * 1024 * 1024
have = set()


def models() -> list:
    have.update(downloaded())
    try:
        urllib.request.urlopen(CPU_SERVICE, timeout=2).close()
        cpu_up = True
    except OSError:
        cpu_up = False
    return [{k: v for k, v in m.items() if k not in ("source", "family")} | {
        "cpu_up": cpu_up,
        "available": marker(m["key"]) in have or not m["gated"] or bool(TOKEN),
        "cached": marker(m["key"]) in have} for m in MODELS]


def run_on_gpu(key: str, body: dict) -> dict:
    if marker(key) not in have:
        have.update(downloaded())
    if marker(key) not in have:
        download.remote(key)
        have.add(marker(key))
    return Model().run.remote(key, base64.b64decode(body["image"]), read_prompts(body))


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
            self.reply(200, (SAM / "web" / "page.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/models":
            self.reply(200, json.dumps(models()).encode())
        else:
            self.fail(404, "not found")

    def do_POST(self):
        origin = self.headers.get("Origin")  # other websites must not be able to start GPU jobs
        if self.headers.get("Host") not in HOSTS or (origin and origin.split("//")[-1] not in HOSTS):
            return self.fail(403, "forbidden")
        url = urlparse(self.path)
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        key = query.get("model", "")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if url.path != "/segment" or key not in BY_KEY or not 0 < length <= MAX_UPLOAD:
                return self.fail(400, "POST up to 20 MB of JSON to /segment?model=KEY&device=cpu|gpu")
            body = self.rfile.read(length)
            if query.get("device") == "gpu":
                return self.reply(200, json.dumps(run_on_gpu(key, json.loads(body))).encode())
            request = urllib.request.Request(f"{CPU_SERVICE}/segment?model={key}", body)
            with urllib.request.urlopen(request, timeout=300) as response:
                self.reply(200, response.read())
        except urllib.error.HTTPError as error:
            self.reply(error.code, error.read())
        except urllib.error.URLError as error:
            self.fail(502, f"the local CPU service did not answer ({error.reason}); start it with docker compose up -d in sam/cpu")
        except Exception as error:
            self.fail(400, f"{type(error).__name__}: {error}")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    web = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # `kill` stops the Modal app too, like Ctrl+C
    with modal.enable_output(), app.run():
        print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
        try:
            web.serve_forever()
        except KeyboardInterrupt:
            pass
