"""Time one DINO model on a pair of images and save the matches it finds.

    python benchmark.py MODEL_ID IMAGE_A IMAGE_B [--size 448] [--runs 5]
"""

import argparse
import json
import os
import resource
import statistics
from pathlib import Path

import torch

from PIL import Image, ImageDraw

from matcher import Matcher

parser = argparse.ArgumentParser()
parser.add_argument("model")
parser.add_argument("image_a", type=Path)
parser.add_argument("image_b", type=Path)
parser.add_argument("--size", type=int, default=448)
parser.add_argument("--runs", type=int, default=5)
parser.add_argument("--out", type=Path, default=Path("results"))
args = parser.parse_args()

torch.set_num_threads(int(os.environ.get("THREADS", "6")))
matcher = Matcher(args.model)
data = args.image_a.read_bytes(), args.image_b.read_bytes()
matcher.match(*data, size=args.size)  # warm-up, not timed
runs = [matcher.match(*data, size=args.size) for _ in range(args.runs)]
result = runs[-1]

images = result.pop("images")
side = images[0].width
sheet = Image.new("RGB", (2 * side, side), "white")
sheet.paste(images[0], (0, 0))
sheet.paste(images[1], (side, 0))
draw = ImageDraw.Draw(sheet)
for match in result["matches"][:40]:
    a = (match["a"][0] * side, match["a"][1] * side)
    b = (match["b"][0] * side + side, match["b"][1] * side)
    draw.line([a, b], fill=(37, 99, 235), width=1)

summary = {
    "model": args.model,
    "parameters_millions": round(sum(p.numel() for p in matcher.model.parameters()) / 1e6, 1),
    "size": args.size,
    "seconds_per_pair_median": statistics.median(r["inference_seconds"] for r in runs),
    "peak_memory_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
    "mutual_matches": result["mutual_matches"],
    "image_similarity": result["image_similarity"],
}
args.out.mkdir(exist_ok=True)
name = f"{args.model.split('/')[-1]}-{args.size}"
sheet.save(args.out / f"{name}.png")
(args.out / f"{name}.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
