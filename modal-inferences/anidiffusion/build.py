"""Turn YOLO keypoints (detect.py) into AniDiffusion datasets, one per viewing angle, at 512 px.

  python3 build.py <Blender-assets/colour/luffy>     -> dataset/luffy_<angle>/ and dataset/overlay-<angle>.png

Train: the 8 wave frames. Test: those 8 plus 4 walk frames the model never sees.
"""

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent / "dataset"
SIZE = 512
source = Path(sys.argv[1])

# id -> name. head is YOLO's nose; neck and pelvis are the midpoints of the shoulders and hips.
NAMES = ["head", "neck", "left_shoulder", "left_elbow", "left_wrist", "right_shoulder", "right_elbow", "right_wrist",
         "pelvis", "left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle"]
ID = {name: str(i + 1) for i, name in enumerate(NAMES)}
BONES = {"pelvis": ["neck", "left_hip", "right_hip"], "neck": ["head", "left_shoulder", "right_shoulder"],
         "left_shoulder": ["left_elbow"], "left_elbow": ["left_wrist"],
         "right_shoulder": ["right_elbow"], "right_elbow": ["right_wrist"],
         "left_hip": ["left_knee"], "left_knee": ["left_ankle"],
         "right_hip": ["right_knee"], "right_knee": ["right_ankle"]}
ARM = {s: [f"{s}_shoulder", f"{s}_elbow", f"{s}_wrist"] for s in ("left", "right")}
LEG = {s: [f"{s}_hip", f"{s}_knee", f"{s}_ankle"] for s in ("left", "right")}
# Drawn back to front. In three-quarter and side, Luffy faces screen-left, so their right side is the far one.
TURNED = ARM["right"] + LEG["right"] + ["pelvis", "neck", "head"] + LEG["left"] + ARM["left"]
ORDER = {"front": ["pelvis"] + LEG["left"] + LEG["right"] + ["neck", "head"] + ARM["left"] + ARM["right"],
         "three_quarter": TURNED, "side": TURNED}
COLOURS = {"left": "#2f9e44", "right": "#c026d3"}
UNSEEN = {"front": [1, 3, 5, 6], "three_quarter": [0, 2, 5, 6], "side": [1, 4, 5, 6]}  # walk frames checked by eye
SPREAD = 6  # side view only: half the gap kept between the two shoulders, and between the two hips


def midpoint(a, b):
    return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]


def joints_of(person, angle, action):
    scale = SIZE / 1024
    p = {k["name"]: [k["x"] * scale, k["y"] * scale] for k in person["keypoints"]}
    p["head"] = p["nose"]
    if angle == "side":
        for part, limbs in (("shoulder", ("elbow", "wrist")), ("hip", ("knee", "ankle"))):
            middle = midpoint(p[f"left_{part}"], p[f"right_{part}"])
            for side, sign in (("left", -1), ("right", 1)):
                new = [middle[0] + sign * SPREAD, middle[1]]
                shift = [new[0] - p[f"{side}_{part}"][0], new[1] - p[f"{side}_{part}"][1]]
                p[f"{side}_{part}"] = new
                for limb in limbs:
                    p[f"{side}_{limb}"] = [p[f"{side}_{limb}"][0] + shift[0], p[f"{side}_{limb}"][1] + shift[1]]
        if action == "wave":  # the far arm is hidden and both arms move together: copy the near one
            for limb in ("elbow", "wrist"):
                p[f"right_{limb}"] = [p[f"left_{limb}"][0] + 2 * SPREAD, p[f"left_{limb}"][1]]
    p["neck"] = midpoint(p["left_shoulder"], p["right_shoulder"])
    p["pelvis"] = midpoint(p["left_hip"], p["right_hip"])
    return {name: p[name] for name in NAMES}


def anchor(joints):
    """Where the figure stands and how tall it is, to bring the walk camera to the wave camera's scale."""
    feet = midpoint(joints["left_ankle"], joints["right_ankle"])
    return [joints["pelvis"][0], feet[1]], feet[1] - joints["head"][1]


for angle in ("front", "three_quarter", "side"):
    found = json.loads((HERE / "yolo" / f"{angle}.json").read_text())
    out = HERE / f"luffy_{angle}"
    (out / "512Frame").mkdir(parents=True, exist_ok=True)
    keys = {action: sorted(k for k in found if k.startswith(action + "/")) for action in ("wave", "walk")}
    wave_at, wave_height = anchor(joints_of(found[keys["wave"][0]], angle, "wave"))
    walk_at, walk_height = anchor(joints_of(found[keys["walk"][0]], angle, "walk"))
    zoom = wave_height / walk_height

    frames = [("train", "wave", i, k) for i, k in enumerate(keys["wave"])]
    frames += [("unseen", "walk", i, keys["walk"][i]) for i in UNSEEN[angle]]
    splits = {"train": {}, "test": {}}
    sheet = Image.new("RGB", (SIZE * 4, SIZE * 3), "white")
    for index, (split, action, number, key) in enumerate(frames):
        name = f"{split}_{action}_{number + 1}.png"
        joints = joints_of(found[key], angle, action)
        rendered = Image.open(source / action / angle / key.split("/")[1]).convert("RGB")
        if action == "walk":
            joints = {n: [wave_at[j] + zoom * (v[j] - walk_at[j]) for j in (0, 1)] for n, v in joints.items()}
            side = round(SIZE * zoom)
            picture = Image.new("RGB", (SIZE, SIZE), "white")
            picture.paste(rendered.resize((side, side), Image.LANCZOS),
                          (round(wave_at[0] - zoom * walk_at[0]), round(wave_at[1] - zoom * walk_at[1])))
        else:
            picture = rendered.resize((SIZE, SIZE), Image.LANCZOS)
        picture.save(out / "512Frame" / name)
        entry = {ID[n]: [round(v[0], 2), round(v[1], 2)] for n, v in joints.items()}
        path = f"./dataset/luffy_{angle}/512Frame/{name}"
        splits["test"][path] = entry
        if split == "train":
            splits["train"][path] = entry
        draw = ImageDraw.Draw(picture)
        for start, ends in BONES.items():
            for end in ends:
                draw.line([tuple(joints[start]), tuple(joints[end])], fill=COLOURS.get(end.split("_")[0], "#111"), width=3)
        for n, (x, y) in joints.items():
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=COLOURS.get(n.split("_")[0], "#2f6fed"))
        draw.text((6, 6), name, fill="black")
        sheet.paste(picture, (index % 4 * SIZE, index // 4 * SIZE))
    sheet.save(HERE / f"overlay-{angle}.png")

    connection = {ID[n]: [ID[c] for c in BONES.get(n, [])] for n in NAMES}
    for split, anno in splits.items():
        (out / f"{split}.json").write_text(json.dumps({"connection": connection, "anno": anno}, indent=1))
    info = {"order": [ID[n] for n in ORDER[angle]], "names": {ID[n]: n for n in NAMES},
            "colours": {ID[n]: COLOURS.get(n.split("_")[0], "#2f6fed") for n in NAMES}}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    reference = next(iter(splits["test"].values()))
    shortest = min(math.dist(reference[a], reference[b]) for a, bs in connection.items() for b in bs)
    print(f"{angle}: {len(splits['train'])} train, {len(splits['test'])} test, walk zoom {zoom:.2f}, "
          f"shortest reference bone {shortest:.1f} px")
