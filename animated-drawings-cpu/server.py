"""Upload page: send one drawing, get the body part overlay back."""
import base64, tempfile, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
import cv2
import numpy as np
from urllib.parse import parse_qs, urlparse
from parts import run, is_svg, load, detect, combine, cutouts

PAGE = b"""<!doctype html><meta charset="utf-8"><title>Animated Drawings: body part labels</title>
<body style="font-family:sans-serif;max-width:900px;margin:2em auto">
<h2>Animated Drawings: body part labels</h2>
<style>
#drop{display:block;border:2px dashed #999;border-radius:10px;padding:32px;text-align:center;cursor:pointer}
body.over #drop,#drop:focus-within{border-color:#2563eb;background:#eff6ff}
#f{position:absolute;opacity:0;width:1px;height:1px}
.parts{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px}
.parts figure{margin:0;border:1px solid #ccc;border-radius:8px;padding:8px;text-align:center}
.parts figure div{height:240px;display:flex;align-items:center;justify-content:center;background:repeating-conic-gradient(#eee 0 25%,#fff 0 50%) 0 0/16px 16px}
.parts img{max-width:100%;max-height:100%}
</style>
<label id="drop"><b>Drag and drop a drawing here</b>, paste it with Ctrl+V, or click to upload.
<input type="file" id="f" accept="image/png,image/jpeg,image/webp,image/svg+xml,.svg"></label>
<p><label>Minimum score <input id="m" type="number" min="0" max="1" step="0.05" value="0.8" style="width:5em"></label> Lower it if a character is missed.</p>
<p id="s"></p><div id="r"></div>
<script>
let busy = false, last = null;
async function analyse(file) {
  if (busy) { s.textContent = 'Still working on the last drawing. Try again when it finishes.'; return; }
  if (!file) { s.textContent = 'No image file there. To use a picture from a web page, copy the image and paste it.'; return; }
  busy = true; last = file;
  s.textContent = 'Working...'; r.innerHTML = '';
  try {
    const res = await fetch('/analyze?min=' + m.value, {method: 'POST', body: file});
    const d = await res.json();
    if (!res.ok) { s.textContent = 'Failed: ' + d.error; return; }
    s.textContent = 'Done in ' + d.seconds + ' s. ' + d.summary;
    for (const [name, data] of d.images) {
      const src = b => 'data:image/png;base64,' + b;
      // a list is a set of separate parts; anything else is one picture
      const body = Array.isArray(data)
        ? '<div class="parts">' + data.map(([part, b]) =>
            `<figure><div><img src="${src(b)}" alt="${part}"></div><figcaption>${part.replace('_', ' ')} <a download="${part}.png" href="${src(b)}">download</a></figcaption></figure>`).join('') + '</div>'
        : `<img style="max-width:100%;border:1px solid #ccc" src="${src(data)}">`;
      r.insertAdjacentHTML('beforeend', `<h3>${name}</h3>${body}`);
    }
  } catch (e) { s.textContent = 'Failed: ' + e; }
  finally { busy = false; }
}
f.onchange = () => { if (f.files[0]) analyse(f.files[0]); f.value = ''; };
m.onchange = () => { if (last) analyse(last); };
document.ondragover = e => { e.preventDefault(); document.body.classList.add('over'); };
document.ondragleave = e => { if (!e.relatedTarget) document.body.classList.remove('over'); };
document.ondrop = e => { e.preventDefault(); document.body.classList.remove('over'); analyse(e.dataTransfer.files[0]); };
document.onpaste = e => {
  const file = e.clipboardData.files[0];
  const text = e.clipboardData.getData('text/plain').trim();
  if (!file && /^(<[?]xml|<!DOCTYPE svg|<svg)/i.test(text)) analyse(new Blob([text], {type: 'image/svg+xml'}));
  else analyse(file);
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
                minimum = float(parse_qs(urlparse(self.path).query).get('min', ['0.8'])[0])
                picture = load(data)
                found = detect(picture)
                chosen = [f for f in found if f[0] >= minimum]
                views = (('Body parts', 'parts.png'), ('Joints', 'joint_overlay.png'), ('Character cutout', 'mask.png'))
                png = lambda path: base64.b64encode(path.read_bytes()).decode()
                separate = lambda folder: [(name, base64.b64encode(data).decode()) for name, data in cutouts(folder)]
                if len(chosen) < 2:  # one character: the same processing as before
                    run(src, out)
                    images = [(title, png(out / name)) for title, name in views]
                    images.insert(1, ('Input as PNG', png(out / 'image.png')))
                    images.insert(1, ('Separate parts', separate(out)))
                    summary = 'Showing the best match only.'
                else:
                    images, done, failed = [], [], 0
                    for score, box in sorted(chosen, key=lambda f: f[1][0]):  # left to right
                        folder = Path(tmp, str(len(done) + failed))
                        try:
                            run(src, folder, keep=box)
                        except (Exception, AssertionError):
                            failed += 1
                            continue
                        done.append(folder)
                        images += [(f'Character {len(done)} (score {score:.2f}): {title}', png(folder / name)) for title, name in views]
                        images.append((f'Character {len(done)}: Separate parts', separate(folder)))
                    if not done:
                        raise ValueError('found characters, but could not read a skeleton for any')
                    cv2.imwrite(str(Path(tmp, 'all.png')), combine(picture, done))
                    images.insert(0, ('All characters', png(Path(tmp, 'all.png'))))
                    summary = f'Showing {len(done)} characters.' + (f' {failed} could not be read.' if failed else '')
                skipped = len(found) - max(len(chosen), 1 if found else 0)
                if skipped:
                    summary += f' Skipped {skipped} below the minimum score ({", ".join(f"{f[0]:.2f}" for f in found[-skipped:])}).'
                body = {'seconds': round(time.time() - start, 1), 'summary': summary, 'images': images}
            self.send(200, 'application/json', json.dumps(body).encode())
        except (Exception, AssertionError) as e:
            self.send(422, 'application/json', json.dumps({'error': str(e)}).encode())

ThreadingHTTPServer(('0.0.0.0', 8000), Handler).serve_forever()
