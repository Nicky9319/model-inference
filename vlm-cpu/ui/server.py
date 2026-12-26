#!/usr/bin/env python3
"""Chat page for the four CPU models, with token, time, CPU and memory figures.

    python3 server.py        # then open http://127.0.0.1:8098

Standard library only. Runs on the host because it reads Docker's cgroup files
and starts and stops the model containers.
"""
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 8098
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = {
    "qwen": {"name": "Qwen3.5 0.8B", "dir": "qwen3.5-0.8b-cpu", "container": "qwen35-0.8b-cpu", "port": 8081, "think": True},
    "minicpm": {"name": "MiniCPM-V 4.6", "dir": "minicpm-v-4.6-cpu", "container": "minicpm-v-4.6-cpu", "port": 8082, "think": True},
    "gemma": {"name": "Gemma 4 E2B", "dir": "gemma-4-e2b-cpu", "container": "gemma-4-e2b-cpu", "port": 8083, "think": True},
    "lfm": {"name": "LFM2.5-VL 1.6B", "dir": "lfm2.5-vl-1.6b-cpu", "container": "lfm2.5-vl-1.6b-cpu", "port": 8084, "think": False},
}


def cgroup(container):
    """Directory of a running container's cgroup (v2), or None."""
    r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}} {{.Id}}", container],
                       capture_output=True, text=True)
    running, _, cid = r.stdout.strip().partition(" ")
    if running != "true":
        return None
    for p in (Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope"), Path(f"/sys/fs/cgroup/docker/{cid}")):
        if p.exists():
            return p
    return None


def stat(path):
    return dict((k, int(v)) for k, v in (line.split() for line in path.read_text().splitlines()))


def cpu_seconds(cg):
    return stat(cg / "cpu.stat")["usage_usec"] / 1e6


def memory_mb(cg):
    """Memory in use, counted the way `docker stats` does (includes the mapped weights still active)."""
    used = int((cg / "memory.current").read_text()) - stat(cg / "memory.stat").get("inactive_file", 0)
    return used / 1024**2


def resident_mb(cg):
    """Everything the container holds, including model weights read from disk."""
    return int((cg / "memory.current").read_text()) / 1024**2


def status():
    out = {}
    for key, m in MODELS.items():
        cg = cgroup(m["container"])
        state, mem = "stopped", None
        if cg:
            mem = round(resident_mb(cg))
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{m['port']}/health", timeout=2).read()
                state = "ready"
            except (urllib.error.URLError, OSError):
                state = "loading"
        out[key] = {"name": m["name"], "think": m["think"], "state": state, "memory_mb": mem}
    return out


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        # Refuse requests that another website makes to this page's address.
        hosts = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (not origin or origin.split("//")[-1] in hosts)

    def do_GET(self):
        if not self.local():
            return self.send(403, {"error": "local only"})
        if self.path == "/":
            return self.send(200, (HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/status":
            return self.send(200, status())
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if not self.local():
            return self.send(403, {"error": "local only"})
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        m = MODELS.get(req.get("model"))
        if not m:
            return self.send(400, {"error": "unknown model"})
        if self.path in ("/start", "/stop"):
            cmd = ["up", "-d"] if self.path == "/start" else ["stop"]
            r = subprocess.run(["docker", "compose", *cmd], cwd=ROOT / m["dir"], capture_output=True, text=True)
            return self.send(200 if r.returncode == 0 else 500, {"error": r.stderr[-800:] if r.returncode else None})
        if self.path == "/chat":
            return self.chat(m, req)
        self.send(404, {"error": "not found"})

    def chat(self, m, req):
        """Stream the model's reply as server-sent events, then one `metrics` event."""
        cg = cgroup(m["container"])
        if not cg:
            return self.send(409, {"error": "model is not running"})
        payload = {
            "messages": req["messages"],
            "max_tokens": int(req.get("max_tokens", 1024)),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if m["think"]:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(req.get("think"))}
        request = urllib.request.Request(f"http://127.0.0.1:{m['port']}/v1/chat/completions",
                                         data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        peak, done = [memory_mb(cg), resident_mb(cg)], threading.Event()

        def watch():
            while not done.wait(0.25):
                try:
                    peak[0] = max(peak[0], memory_mb(cg))
                    peak[1] = max(peak[1], resident_mb(cg))
                except OSError:
                    return

        cpu0, t0, first = cpu_seconds(cg), time.time(), None
        try:
            upstream = urllib.request.urlopen(request, timeout=1800)
        except urllib.error.HTTPError as e:
            return self.send(502, {"error": e.read().decode(errors="replace")[:800]})
        except OSError as e:
            return self.send(502, {"error": f"model not reachable: {e}"})
        threading.Thread(target=watch, daemon=True).start()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        usage, timings = {}, {}
        try:
            for line in upstream:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                chunk = json.loads(line[6:])
                usage = chunk.get("usage") or usage
                timings = chunk.get("timings") or timings
                if first is None and chunk.get("choices"):
                    delta = chunk["choices"][0].get("delta", {})
                    if delta.get("content") or delta.get("reasoning_content"):
                        first = time.time()
                self.wfile.write(line + b"\n")
                self.wfile.flush()
            wall, cpu = time.time() - t0, cpu_seconds(cg) - cpu0
            metrics = {
                "prompt_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "tokens_per_second": timings.get("predicted_per_second"),
                "first_token_s": first - t0 if first else None,
                "total_s": wall,
                "cpu_seconds": cpu,
                "cores_used": cpu / wall if wall else None,
                "peak_memory_mb": peak[1],
                "peak_active_memory_mb": peak[0],
            }
            self.wfile.write(f"data: {json.dumps({'metrics': metrics})}\n\n".encode())
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            done.set()
            upstream.close()


if __name__ == "__main__":
    print(f"http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
