"""Upload page: send one drawing, get the body part overlay back."""
import base64, tempfile, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
import cv2
import numpy as np
from parts import run, is_svg

PAGE = b"""<!doctype html><meta charset="utf-8"><title>Body part labels</title>
<body style="font-family:sans-serif;max-width:900px;margin:2em auto">
<h2>Body part labels</h2>
<input type="file" id="f" accept="image/png,image/jpeg,image/webp,image/svg+xml,.svg">
<p id="s"></p><div id="r"></div>
<script>
f.onchange = async () => {
  if (!f.files[0]) return;
  s.textContent = 'Working...'; r.innerHTML = '';
  try {
    const res = await fetch('/analyze', {method: 'POST', body: f.files[0]});
    const d = await res.json();
    if (!res.ok) { s.textContent = 'Failed: ' + d.error; return; }
    s.textContent = 'Done in ' + d.seconds + ' s';
    for (const [name, data] of Object.entries(d.images)) {
      r.insertAdjacentHTML('beforeend',
        `<h3>${name}</h3><img style="max-width:100%;border:1px solid #ccc" src="data:image/png;base64,${data}">`);
    }
  } catch (e) { s.textContent = 'Failed: ' + e; }
  f.value = '';
};
</script>"""

LOCK = Lock()  # one image at a time

class Handler(BaseHTTPRequestHandler):
    def send(self, code, kind, body):
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send(200, 'text/html', PAGE)

    def do_POST(self):
        import json
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 20_000_000:
                raise ValueError('file must be under 20 MB')
            data = self.rfile.read(size)
            if not is_svg(data) and cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) is None:
                raise ValueError('not a readable SVG, PNG, JPEG or WebP image')
            with LOCK, tempfile.TemporaryDirectory() as tmp:
                start = time.time()
                src, out = Path(tmp, 'input'), Path(tmp, 'out')
                src.write_bytes(data)
                run(src, out)
                images = {title: base64.b64encode((out / name).read_bytes()).decode()
                          for title, name in (('Body parts', 'parts.png'), ('Input as PNG', 'image.png'), ('Joints', 'joint_overlay.png'),
                                              ('Character cutout', 'mask.png'))}
                body = {'seconds': round(time.time() - start, 1), 'images': images}
            self.send(200, 'application/json', json.dumps(body).encode())
        except (Exception, AssertionError) as e:
            self.send(422, 'application/json', json.dumps({'error': str(e)}).encode())

ThreadingHTTPServer(('0.0.0.0', 8000), Handler).serve_forever()
