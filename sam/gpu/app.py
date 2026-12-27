"""
SAM-family models on Modal GPUs.

Run from this folder, with MODAL_ENVIRONMENT=paarth-rabbitlabs:
  modal run app.py::smoke --image picture.png --point 500,340      # every model, on one point
SAM 3 is gated: set HF_TOKEN to a token whose account has been granted facebook/sam3.
"""

import base64
import io
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock

import modal

CORE = Path(__file__).resolve().parent.parent / "core"  # in the container these files sit next to this one
FILES = ["models.py", "common.py", "fastsam.py"]
sys.path.insert(0, str(CORE))

from models import BY_KEY, EDGE_SAM, MOBILE_SAM, MODELS  # noqa: E402

WEIGHTS = "/weights"
PATTERNS = ["*.json", "*.txt", "model*.safetensors"]  # what is fetched, so also all that is expected later
GPU = "T4"  # 16 GB; every model here fits
TOKEN = os.environ.get("HF_TOKEN", "")

app = modal.App("sam")
weights = modal.Volume.from_name("sam-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0", "libxcb1")
    .pip_install("torch==2.9.1", "torchvision==0.24.1", "transformers==5.27.1", "ultralytics==8.4.257",
                 "timm==1.0.20", "yacs==0.1.8", "numpy==2.3.5", "pillow==12.0.0", "ftfy", "regex")
    # For FastSAM's text prompts: the CLIP tokenizer, and the text model, found in the working folder.
    .pip_install("git+https://github.com/ultralytics/CLIP.git@88ade288431a46233f1556d1e141901b3ef0a36b", extra_options="--no-deps")
    .run_commands("python -c \"import urllib.request as u; u.urlretrieve('https://github.com/ultralytics/assets/releases/download/v8.4.0/clip_b32_datacomp.ts', '/root/clip_b32_datacomp.ts')\"")
    .pip_install(f"git+https://github.com/chongzhou96/EdgeSAM@{EDGE_SAM}",
                 f"git+https://github.com/ChaoningZhang/MobileSAM@{MOBILE_SAM}", extra_options="--no-deps")
    .env({"HF_HOME": f"{WEIGHTS}/hf", "PYTHONUNBUFFERED": "1", "YOLO_CONFIG_DIR": "/tmp/ultralytics"})
)
if modal.is_local():
    for name in FILES:
        image = image.add_local_file(CORE / name, f"/root/{name}")


def marker(key: str) -> str:
    """A file in the Volume that says this model is fully downloaded."""
    return f"done/{key}"


def url_file(key: str) -> str:
    return f"{WEIGHTS}/files/{BY_KEY[key]['source'].rsplit('/', 1)[1]}"


@app.function(image=image, volumes={WEIGHTS: weights}, timeout=60 * 60,
              secrets=[modal.Secret.from_dict({"HF_TOKEN": TOKEN})])
def download(key: str) -> None:
    """Weights go straight from the source into the Volume, on a CPU container."""
    source = BY_KEY[key]["source"]
    if source.startswith("https://"):
        target = Path(url_file(key))
        target.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(source, target)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(source, allow_patterns=PATTERNS)
    done = Path(WEIGHTS, marker(key))
    done.parent.mkdir(exist_ok=True)
    done.touch()
    weights.commit()


@app.cls(image=image, gpu=GPU, cpu=4, memory=16384, volumes={WEIGHTS: weights},
         timeout=20 * 60, scaledown_window=120, max_containers=1)
class Model:
    @modal.enter()
    def start(self):
        self.loaded = {}  # (key, "text" or "prompt") -> (predict function, its figures)

    def load(self, key: str, by_text: bool):
        import gc

        import torch

        slot = key, by_text
        if slot in self.loaded:
            return self.loaded[slot], False
        self.loaded.clear()  # one model at a time, so the memory figure is its own
        gc.collect()
        torch.cuda.empty_cache()
        weights.reload()
        started = time.perf_counter()
        predict, network = build(key, by_text)
        torch.cuda.synchronize()
        info = {"load_seconds": round(time.perf_counter() - started, 2),
                "parameters_millions": round(sum(p.numel() for p in network.parameters()) / 1e6, 1),
                "memory_mb": round(torch.cuda.memory_allocated() / 1e6)}
        warm = {"points": [] if by_text else [[112, 112, 1]], "box": None, "text": "thing" if by_text else ""}
        from PIL import Image

        predict(Image.new("RGB", (224, 224), "white"), warm)  # so the first timing is not inflated
        self.loaded[slot] = predict, info
        return self.loaded[slot], True

    @modal.method()
    def run(self, key: str, data: bytes, prompts: dict) -> dict:
        import torch

        from common import mask_url, read_image

        by_text = bool(prompts["text"]) and BY_KEY[key]["text"]
        if not by_text and not prompts["points"] and not prompts["box"]:
            raise ValueError("add a point or a box")
        (predict, info), loaded_now = self.load(key, by_text)
        picture = read_image(data)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        cpu, started = time.process_time(), time.perf_counter()
        masks, scores = predict(picture, prompts)
        torch.cuda.synchronize()
        seconds, cpu = time.perf_counter() - started, time.process_time() - cpu
        return {"masks": [mask_url(mask) for mask in masks], "scores": [round(float(s), 3) for s in scores],
                "stats": info | {"loaded_now": loaded_now, "total_seconds": round(seconds, 3),
                                 "cpu_seconds": round(cpu, 2), "gpu": torch.cuda.get_device_name(),
                                 "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 1e6)}}


def build(key: str, by_text: bool):
    """(predict(image, prompts) -> (masks, scores), the network) for one model."""
    import numpy as np
    import torch

    family, source = BY_KEY[key]["family"], BY_KEY[key]["source"]

    if family in ("edgesam", "mobilesam"):
        if family == "edgesam":
            # edge_sam imports these training libraries at load time but never uses them to predict.
            for name in ("mmdet", "mmdet.models", "mmdet.models.dense_heads", "mmdet.models.necks",
                         "mmengine", "projects", "projects.EfficientDet", "loralib", "kornia"):
                sys.modules.setdefault(name, MagicMock())
            from edge_sam import SamPredictor, sam_model_registry

            network = sam_model_registry["edge_sam"](checkpoint=url_file(key))
            extra = {"num_multimask_outputs": 4, "use_stability_score": True}
        else:
            from mobile_sam import SamPredictor, sam_model_registry

            network = sam_model_registry["vit_t"](checkpoint=url_file(key))
            extra = {"multimask_output": True}
        predictor = SamPredictor(network.cuda().eval())

        def predict(picture, prompts):
            points = prompts["points"]
            with torch.inference_mode():
                predictor.set_image(np.asarray(picture))
                masks, scores, _ = predictor.predict(
                    point_coords=np.array([p[:2] for p in points]) if points else None,
                    point_labels=np.array([p[2] for p in points]) if points else None,
                    box=np.array(prompts["box"]) if prompts["box"] else None, **extra)
            best = int(np.argmax(scores))
            return [masks[best]], [scores[best]]

        return predict, network

    if family == "fastsam":
        from ultralytics import FastSAM

        import fastsam

        fast = FastSAM(url_file(key))

        def predict(picture, prompts):
            return fastsam.predict(fast, picture, prompts, "cuda")

        return predict, fast.model

    import transformers
    from huggingface_hub import snapshot_download

    path = snapshot_download(source, local_files_only=True, allow_patterns=PATTERNS)

    if family == "sam3" and by_text:
        network = transformers.Sam3Model.from_pretrained(path).cuda().eval()
        processor = transformers.Sam3Processor.from_pretrained(path)

        def predict(picture, prompts):
            inputs = processor(images=picture, text=prompts["text"], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                outputs = network(**inputs)
            found = processor.post_process_instance_segmentation(
                outputs, threshold=0.5, mask_threshold=0.5, target_sizes=[picture.size[::-1]])[0]
            return list(found["masks"].bool().cpu().numpy()[:20]), found["scores"].tolist()[:20]

        return predict, network

    name = {"sam": "Sam", "sam2": "Sam2", "edgetam": "EdgeTam", "sam3": "Sam3Tracker"}[family]
    network = getattr(transformers, f"{name}Model").from_pretrained(path).cuda().eval()
    # EdgeTAM is prompted like SAM 2 and shares its processor.
    processor = getattr(transformers, f"{'Sam2' if family == 'edgetam' else name}Processor").from_pretrained(path)

    def predict(picture, prompts):
        points, box = prompts["points"], prompts["box"]
        args = {}
        if points:  # nested as image, object, point
            args |= {"input_points": [[[p[:2] for p in points]]], "input_labels": [[[p[2] for p in points]]]}
        if box:
            args["input_boxes"] = [[box]]
        inputs = processor(images=picture, return_tensors="pt", **args).to("cuda")
        several = len(points) == 1 and not box  # one point is ambiguous: take the best of three
        with torch.inference_mode():
            outputs = network(**inputs, multimask_output=several)
        extra = [inputs["reshaped_input_sizes"].cpu()] if family == "sam" else []
        masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(), *extra)[0]
        scores = outputs.iou_scores[0, 0]
        best = int(scores.argmax())
        return [masks[0, best].numpy().astype(bool)], [float(scores[best])]

    return predict, network


def downloaded() -> set:
    try:
        return {entry.path for entry in weights.listdir("done")}
    except (FileNotFoundError, modal.exception.NotFoundError):
        return set()


@app.local_entrypoint()
def smoke(image: str, point: str, only: str = "", out: str = "results/smoke"):
    """Every model on one include point, given as "x,y" in pixels."""
    data = Path(image).read_bytes()
    x, y = (float(v) for v in point.split(","))
    prompts = {"points": [[x, y, 1]], "box": None, "text": ""}
    Path(out).mkdir(parents=True, exist_ok=True)
    runner, have, report = Model(), downloaded(), {}
    for spec in MODELS:
        key = spec["key"]
        if only and key not in only.split(","):
            continue
        if spec["gated"] and not TOKEN:
            print(f"{key}: skipped, gated and HF_TOKEN is not set")
            continue
        try:
            if marker(key) not in have:
                download.remote(key)
            result = runner.run.remote(key, data, prompts)
        except Exception as error:
            print(f"{key}: FAILED {type(error).__name__}: {error}")
            continue
        report[key] = result["stats"] | {"scores": result["scores"]}
        for index, url in enumerate(result["masks"][:1]):
            Path(out, f"{key}.png").write_bytes(base64.b64decode(url.split(",")[1]))
        print(f"{key}: {report[key]}")
    Path(out, "report.json").write_text(json.dumps(report, indent=1))
