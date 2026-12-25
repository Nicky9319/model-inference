"""Label head, torso, arms and legs on a drawn character.

The models give a character box and joints. The mask comes from upstream's
thresholding, and each mask pixel is assigned to the nearest bone by plain geometry.
"""
import sys, time, tempfile
from pathlib import Path
import cv2
import numpy as np
import yaml
from image_to_annotations import image_to_annotations, segment

# SVG sizes (long side, px), chosen by comparing renders from 384 to 2000:
PNG_SIDE = 1000   # crisp lines; upstream shrinks anything larger to this anyway
MASK_SIDE = 384   # for the cutout only: small gaps between strokes close up at this size

def is_svg(data: bytes) -> bool:
    return data.lstrip()[:1] == b'<' and b'<svg' in data[:5000]

def render_svg(data: bytes, side: int) -> np.ndarray:
    import cairosvg
    from cairosvg.parser import Tree
    from cairosvg.surface import PNGSurface
    # measure the drawing first, so that width or height can be scaled to `side`
    probe = PNGSurface(Tree(bytestring=data), None, 96)
    w, h = probe.width, probe.height
    k = side / max(w, h)
    png = cairosvg.svg2png(bytestring=data, output_width=max(1, round(w * k)),
                           output_height=max(1, round(h * k)), background_color='white')
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)

COLORS = {  # BGR
    'head': (60, 76, 231), 'torso': (80, 175, 76), 'left_arm': (219, 152, 52),
    'right_arm': (15, 196, 241), 'left_leg': (182, 89, 155), 'right_leg': (156, 188, 26),
}

def seg_dist(xx, yy, a, b):
    d = b - a
    t = np.clip(((xx - a[0]) * d[0] + (yy - a[1]) * d[1]) / max(d @ d, 1e-6), 0, 1)
    return np.hypot(xx - a[0] - t * d[0], yy - a[1] - t * d[1])

def label(mask, j):
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    torso_len = np.linalg.norm(j['torso'] - j['hip'])
    # upstream calls keypoint 0 "neck"; it is the nose, so it marks the head centre.
    head_r = max(np.linalg.norm(j['neck'] - j['torso']), 0.3 * torso_len)

    # distance to each part divided by its expected half-width
    score = {'head': np.hypot(xx - j['neck'][0], yy - j['neck'][1]) / head_r}
    quad = np.array([j['left_shoulder'], j['right_shoulder'], j['right_hip'], j['left_hip']], np.int32)
    inside = np.zeros_like(mask)
    cv2.fillConvexPoly(inside, cv2.convexHull(quad), 1)
    score['torso'] = np.where(inside > 0, 0.6,
                              seg_dist(xx, yy, j['torso'], j['hip']) / (0.45 * torso_len))
    for side in ('left', 'right'):
        s, e, hd = (j[f'{side}_{n}'] for n in ('shoulder', 'elbow', 'hand'))
        hip, k, f = (j[f'{side}_{n}'] for n in ('hip', 'knee', 'foot'))
        tip = hd + 0.3 * (hd - e)  # reach past the wrist to cover the hand
        score[f'{side}_arm'] = np.minimum(seg_dist(xx, yy, s, e), seg_dist(xx, yy, e, tip)) / (0.18 * torso_len)
        score[f'{side}_leg'] = np.minimum(seg_dist(xx, yy, hip, k), seg_dist(xx, yy, k, f)) / (0.25 * torso_len)

    names = list(score)
    best = np.argmin(np.stack([score[n] for n in names]), axis=0)
    return names, np.where(mask > 0, best + 1, 0)

def run(src: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    svg = is_svg(data)
    img = render_svg(data, PNG_SIDE) if svg else cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:  # put transparent drawings on white, not black
        a = img[:, :, 3:] / 255.0
        img = (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    with tempfile.NamedTemporaryFile(suffix='.png') as t:
        cv2.imwrite(t.name, img)
        image_to_annotations(t.name, str(out))

    tex = cv2.imread(str(out / 'texture.png'))
    mask = cv2.imread(str(out / 'mask.png'), cv2.IMREAD_GRAYSCALE)
    if svg:  # redo the cutout from the small render, inside the same character box
        small = render_svg(data, MASK_SIDE)
        box = yaml.safe_load((out / 'bounding_box.yaml').read_text())
        kx, ky = small.shape[1] / img.shape[1], small.shape[0] / img.shape[0]
        crop = small[round(box['top'] * ky):round(box['bottom'] * ky),
                     round(box['left'] * kx):round(box['right'] * kx)]
        mask = cv2.resize(segment(crop), (tex.shape[1], tex.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out / 'mask.png'), mask)
    cfg = yaml.safe_load((out / 'char_cfg.yaml').read_text())
    joints = {s['name']: np.array(s['loc'], np.float32) for s in cfg['skeleton']}
    names, lab = label(mask, joints)

    overlay = tex.copy()
    for i, n in enumerate(names, 1):
        overlay[lab == i] = (0.45 * tex[lab == i] + 0.55 * np.array(COLORS[n])).astype(np.uint8)
    for s in cfg['skeleton']:
        p = tuple(int(v) for v in s['loc'])
        if s['parent']:
            cv2.line(overlay, p, tuple(int(v) for v in joints[s['parent']]), (40, 40, 40), 2)
        cv2.circle(overlay, p, 4, (0, 0, 0), -1)
    legend = np.full((tex.shape[0], 130, 3), 255, np.uint8)
    for i, n in enumerate(names):
        cv2.rectangle(legend, (8, 12 + 26 * i), (24, 28 + 26 * i), COLORS[n], -1)
        cv2.putText(legend, n, (30, 25 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / 'parts.png'), np.hstack([overlay, legend]))
    cv2.imwrite(str(out / 'labels.png'), lab.astype(np.uint8))

if __name__ == '__main__':
    for src in sorted(p for p in Path(sys.argv[1]).iterdir() if p.suffix.lower() in ('.png', '.svg')):
        start = time.time()
        try:
            run(src, Path(sys.argv[2]) / src.stem)
            print(f'{src.name}: ok in {time.time() - start:.1f}s', flush=True)
        except (Exception, AssertionError) as e:
            print(f'{src.name}: FAILED: {e}', flush=True)
