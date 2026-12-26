"""
Runs inside the upstream Python 3.8 venv. Loads the models once, then answers requests.

Protocol: one image path per stdin line -> one "@@<json>" line on stdout. Anything else printed is log.
The model code is upstream's: _scripts/pose_estimator.py is executed up to its "MODEL FORWARD" section.
"""

import base64
import io
import json
import sys
import time
import traceback

SRC = "/app/src"
CHECKPOINT = "./_train/character_pose_estim/runs/feat_concat+data.ckpt"  # the one in upstream's README
device = sys.argv[1]

sys.path.insert(0, SRC)
start = time.time()
source = open(f"{SRC}/_scripts/pose_estimator.py").read().split("######################## MODEL FORWARD")[0]
sys.argv = ["pose_estimator.py", f"{SRC}/_samples/megumin.png", CHECKPOINT]
upstream = {"__name__": "upstream"}
exec(compile(source, "pose_estimator.py", "exec"), upstream)

import torch

if device == "cuda":
    assert torch.cuda.is_available(), "no CUDA"
for name in ("model_segmenter", "model_pose"):
    upstream[name].to(device).eval()


def reply(data):
    print("@@" + json.dumps(data), flush=True)


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


reply({"ready": True, "load_seconds": round(time.time() - start, 1)})

for line in sys.stdin:
    try:
        start = time.time()
        image = upstream["I"](line.strip())
        ans = upstream["infer_pose"](upstream["model_pose"], upstream["model_segmenter"], [image])[0]
        if device == "cuda":
            torch.cuda.synchronize()
        seconds = time.time() - start
        (top, left), (height, width) = ans["bbox"]  # upstream's points are (row, column)
        names = upstream["ukey"].coco_keypoints
        reply({
            "infer_seconds": round(seconds, 2),
            "width": image.size[1], "height": image.size[0],
            "bbox": {"x": int(left), "y": int(top), "width": int(width), "height": int(height)},
            "keypoints": [{"name": n, "x": round(float(c), 1), "y": round(float(r), 1)}
                          for n, (r, c) in zip(names, ans["keypoints"])],
            "mask_png": png(ans["segmentation_output"]["segmentation"].pil()),
            "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None,
        })
    except Exception as error:
        traceback.print_exc()
        reply({"error": f"{type(error).__name__}: {error}"})
