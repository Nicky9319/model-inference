"""Test page for virtual_sketching: send a picture, get it back as drawn strokes. Testing only."""

import base64
import json
import os
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs, urlparse

import engine

HERE = Path(__file__).resolve().parent
SAMPLES = Path(engine.REPO) / "sample_inputs"
MAX_UPLOAD = 20 * 1024 * 1024
KEEP = 20  # finished runs held in memory
JOBS = OrderedDict()  # id -> dict
LOCK = threading.Lock()  # guards JOBS
BUSY = threading.Lock()  # one drawing at a time


def data_url(kind, data):
    return "data:%s;base64,%s" % (kind, base64.b64encode(data).decode())


def work(job, data, options):
    def snapshot(count, image):
        image.thumbnail((640, 640))
        job["frames"].append({"step": count, "png": data_url("image/png", engine.png(image))})

    def on_stroke(count, canvas, difference):
        if job["cancel"]:
            raise engine.Cancelled()
        job["steps"] = count
        if count % (5 if count <= 2000 else 50) == 1:
            value = difference()
            if value is not None:
                job["curve"].append([count - 1, value])
        if count % (20 if count <= 2000 else 200) == 1:  # the canvas holds the strokes before this one
            snapshot(count - 1, engine.to_picture(canvas))

    with BUSY:
        if job["cancel"]:
            job["state"] = "cancelled"
            return
        job.update(state="drawing", started=time.time())
        try:
            result = engine.run(data, on_stroke=on_stroke, **options)
            job["result"] = {
                "input": data_url("image/png", result["input_png"]),
                "output": data_url("image/png", result["output_png"]),
                "svg": result["svg"],
                "svg_cluster": result["svg_cluster"],
                "npz": data_url("application/octet-stream", result["npz"]),
                "info": result["info"],
            }
            steps = result["info"]["steps"]
            snapshot(steps, engine.Image.open(engine.io.BytesIO(result["output_png"])))
            if result["difference"] is not None:
                job["curve"].append([steps, result["difference"]])
            job["state"] = "done"
        except engine.Cancelled:
            job["state"] = "cancelled"
        except Exception as error:
            traceback.print_exc()
            job.update(state="failed", error=str(error) or type(error).__name__)


def start(data, query):
    options = {
        "task": query.get("task", "clean"),
        "max_side": int(query.get("max_side", 1024)),
        "white_point": int(query.get("white_point", 240)),
        "seed": int(query["seed"]) if query.get("seed") else None,
        "starts_max": int(query["starts"]) if query.get("starts") else None,
        "per_start": int(query["per_start"]) if query.get("per_start") else None,
        "pen_up_limit": int(query["pen_up"]) if query.get("pen_up") else None,
    }
    if options["task"] not in engine.TASKS:
        raise ValueError("unknown task")
    if not 128 <= options["max_side"] <= 2048:
        raise ValueError("size must be between 128 and 2048")
    if not 1 <= options["white_point"] <= 255:
        raise ValueError("white point must be between 1 and 255")
    if options["seed"] is not None and not 0 <= options["seed"] < 2 ** 32:
        raise ValueError("seed must be between 0 and 4294967295")
    for key, top in (("starts_max", 100), ("per_start", 2000), ("pen_up_limit", 200)):
        if options[key] is not None and not 1 <= options[key] <= top:
            raise ValueError("start points go up to 100, strokes each up to 2000, pen-up moves up to 200")
    job = {"state": "waiting", "steps": 0, "cancel": False, "started": None, "result": None, "error": None, "frames": [], "curve": []}
    key = uuid.uuid4().hex
    with LOCK:
        JOBS[key] = job
        finished = [k for k, j in JOBS.items() if j["state"] in ("done", "failed", "cancelled")]
        for old in finished[:max(0, len(finished) - KEEP)]:
            del JOBS[old]
    threading.Thread(target=work, args=(job, data, options), daemon=True).start()
    return key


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
        """Refuse other host names, so a web page cannot reach this server by DNS rebinding."""
        return self.headers.get("Host", "").rsplit(":", 1)[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        path = urlparse(self.path).path
        if not self.local():
            return self.reply(403, {"error": "forbidden"})
        if path == "/":
            return self.reply(200, (HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/samples":
            return self.reply(200, sorted(str(p.relative_to(SAMPLES)) for p in SAMPLES.glob("*/*.png")))
        if path.startswith("/sample/"):
            wanted = path[len("/sample/"):]
            for p in SAMPLES.glob("*/*.png"):
                if str(p.relative_to(SAMPLES)) == wanted:
                    return self.reply(200, p.read_bytes(), "image/png")
        if path.startswith("/job/"):
            have = int(parse_qs(urlparse(self.path).query).get("frames", ["0"])[0])
            job = JOBS.get(path[len("/job/"):])
            if job:
                state = job["state"]
                seconds = round(time.time() - job["started"], 1) if job["started"] else 0
                return self.reply(200, {"state": state, "steps": job["steps"], "seconds": seconds,
                                        "error": job["error"], "curve": job["curve"],
                                        "frames": job["frames"][have:],
                                        "result": job["result"] if state == "done" else None})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        url = urlparse(self.path)
        # Other sites cannot set X-UI without a preflight, which this server never answers.
        if not self.local() or self.headers.get("X-UI") != "1":
            return self.reply(403, {"error": "forbidden"})
        if url.path.startswith("/cancel/"):
            job = JOBS.get(url.path[len("/cancel/"):])
            if job:
                job["cancel"] = True
            return self.reply(200, {})
        if url.path != "/run":
            return self.reply(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= MAX_UPLOAD:
            return self.reply(413, {"error": "send a picture of at most 20 MB"})
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            self.reply(200, {"id": start(self.rfile.read(length), query)})
        except ValueError as error:
            self.reply(422, {"error": str(error)})

    def log_message(self, *args):
        pass


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True


if __name__ == "__main__":
    for task in engine.TASKS:
        engine.load(task)
    print("models loaded; listening on 8800", flush=True)
    Server(("0.0.0.0", 8800), Handler).serve_forever()
