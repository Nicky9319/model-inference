"""Label head, torso, arms and legs on a drawn character.

The models give a character box and joints. The mask comes from upstream's
thresholding, and each mask pixel is assigned to the nearest bone by plain geometry.
"""
import sys, time, tempfile
from pathlib import Path
import cv2
import numpy as np
import requests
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

def load(data: bytes) -> np.ndarray:
    """Decode a drawing to BGR on white, no larger than the models take."""
    img = render_svg(data, PNG_SIDE) if is_svg(data) else cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:  # put transparent drawings on white, not black
        a = img[:, :, 3:] / 255.0
        img = (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    k = PNG_SIDE / max(img.shape[:2])
    if k < 1:
        img = cv2.resize(img, (round(k * img.shape[1]), round(k * img.shape[0])))
    return img

def detect(img):
    """Every character the detector finds, as (score, [left, top, right, bottom]), best first."""
    png = cv2.imencode('.png', img)[1].tobytes()
    reply = requests.post('http://localhost:8080/predictions/drawn_humanoid_detector', files={'data': png})
    reply.raise_for_status()
    found = []
    for d in sorted(reply.json(), key=lambda d: d['score'], reverse=True):
        l, t, r, b = box = [round(v) for v in d['bbox']]
        # drop a box that mostly repeats a better one
        if all(max(0, min(r, R) - max(l, L)) * max(0, min(b, B) - max(t, T))
               < 0.8 * min((r - l) * (b - t), (R - L) * (B - T)) for _, (L, T, R, B) in found):
            found.append((d['score'], box))
    return found

def draw_skeleton(picture, skeleton):
    at = {s['name']: tuple(int(v) for v in s['loc']) for s in skeleton}
    for s in skeleton:
        if s['parent']:
            cv2.line(picture, at[s['name']], at[s['parent']], (40, 40, 40), 2)
        cv2.circle(picture, at[s['name']], 4, (0, 0, 0), -1)

def run(src: Path, out: Path, keep=None):
    """Label one character: the best one found, or the one inside the box `keep`."""
    out.mkdir(parents=True, exist_ok=True)
    data = src.read_bytes()
    svg = is_svg(data)
    img = load(data)
    if keep:  # blank everything else, so the pipeline can only pick this character
        l, t, r, b = keep
        pad = round(0.03 * max(r - l, b - t))
        area = np.s_[max(0, t - pad):b + pad, max(0, l - pad):r + pad]
        canvas = np.full_like(img, 255)
        canvas[area] = img[area]
        img = canvas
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
    draw_skeleton(overlay, cfg['skeleton'])
    legend = np.full((tex.shape[0], 130, 3), 255, np.uint8)
    for i, n in enumerate(names):
        cv2.rectangle(legend, (8, 12 + 26 * i), (24, 28 + 26 * i), COLORS[n], -1)
        cv2.putText(legend, n, (30, 25 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / 'parts.png'), np.hstack([overlay, legend]))
    cv2.imwrite(str(out / 'labels.png'), lab.astype(np.uint8))

def cutouts(out: Path):
    """Each labelled part of one character on its own, as (name, transparent PNG bytes)."""
    texture = cv2.imread(str(out / 'texture.png'))
    lab = cv2.imread(str(out / 'labels.png'), cv2.IMREAD_GRAYSCALE)
    # the order of the numbers in labels.png, as label() assigns them
    for number, name in enumerate(('head', 'torso', 'left_arm', 'left_leg', 'right_arm', 'right_leg'), 1):
        ys, xs = np.nonzero(lab == number)
        if len(ys) == 0:
            continue
        area = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        part = cv2.cvtColor(texture[area], cv2.COLOR_BGR2BGRA)
        part[:, :, 3] = np.where(lab[area] == number, 255, 0)
        yield name, cv2.imencode('.png', part)[1].tobytes()

def combine(img, folders):
    """Put every character's parts and skeleton back onto the whole picture."""
    whole = img.copy()
    for number, out in enumerate(folders, 1):
        box = yaml.safe_load((out / 'bounding_box.yaml').read_text())
        region = whole[box['top']:box['bottom'], box['left']:box['right']]
        lab = cv2.imread(str(out / 'labels.png'), cv2.IMREAD_GRAYSCALE)
        overlay = cv2.imread(str(out / 'parts.png'))[:, :lab.shape[1]]
        region[lab > 0] = overlay[lab > 0]
        draw_skeleton(region, yaml.safe_load((out / 'char_cfg.yaml').read_text())['skeleton'])
        cv2.putText(whole, str(number), (box['left'] + 4, box['top'] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    return whole

if __name__ == '__main__':
    for src in sorted(p for p in Path(sys.argv[1]).iterdir() if p.suffix.lower() in ('.png', '.svg')):
        start = time.time()
        try:
            run(src, Path(sys.argv[2]) / src.stem)
            print(f'{src.name}: ok in {time.time() - start:.1f}s', flush=True)
        except (Exception, AssertionError) as e:
            print(f'{src.name}: FAILED: {e}', flush=True)
