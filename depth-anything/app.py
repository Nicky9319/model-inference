"""
Depth models on Modal GPUs. The page and engine are next to this file.

Run from this folder, with MODAL_ENVIRONMENT=paarth-rabbitlabs:
  modal run app.py::smoke --a front.png --b side.png     # every model on a GPU, maps saved to results/
  docker compose up -d                                   # the test page
"""

import base64
import sys
import time
from pathlib import Path

import modal

APP_NAME = "depth-anything"
WEIGHTS = "/weights"
DINOV3_VOLUME = "dinov3-weights"  # filled by ../dino/gpu (app.py::fetch_meta)
DA3_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
CODE = Path(__file__).resolve().parent
DINO = CODE.parent / "dino" / "core"

sys.path[:0] = [str(CODE), str(DINO)]  # in the container the files sit next to this one instead

from models import BY_KEY, MODELS  # noqa: E402

app = modal.App(APP_NAME)
weights = modal.Volume.from_name(f"{APP_NAME}-weights", create_if_missing=True)
dinov3_weights = modal.Volume.from_name(DINOV3_VOLUME, create_if_missing=True)


def with_code(image, dino_files):
    image = image.env({"HF_HOME": WEIGHTS, "PYTHONUNBUFFERED": "1"})
    if modal.is_local():
        for folder, names in ((CODE, ["models.py", "engine.py"]), (DINO, dino_files)):
            for name in names:
                image = image.add_local_file(folder / name, f"/root/{name}")
    return image


COMMON = ["transformers==5.27.1", "cairosvg==2.9.1", "pillow==13.0.0"]
hf_image = with_code(
    modal.Image.debian_slim(python_version="3.12").apt_install("libcairo2")
    .pip_install("torch==2.9.1", "numpy==2.5.5", *COMMON),
    ["matcher.py"])

# Depth Anything 3 is its own package (not in transformers) and needs numpy < 2.
da3_image = with_code(
    modal.Image.debian_slim(python_version="3.11").apt_install("libcairo2", "git", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.9.1", "torchvision==0.24.1", "xformers==0.0.33.post2", "numpy<2", "addict", *COMMON)
    .pip_install(f"git+https://github.com/ByteDance-Seed/Depth-Anything-3@{DA3_COMMIT}"),
    ["matcher.py"])

# Meta's DINOv3 code, as in ../dino/gpu.
META_CODE, META_COMMIT = "/opt/dinov3", "6876159a11b4df116f30f667f8c9888617df0751"
dinov3_image = with_code(
    modal.Image.debian_slim(python_version="3.12").apt_install("libcairo2", "git")
    .pip_install("torch==2.9.1", "torchvision==0.24.1", "numpy==2.5.5", "ftfy", "omegaconf", "regex",
                 "scikit-learn", "submitit", "termcolor", "torchmetrics", *COMMON)
    .run_commands(f"git clone https://github.com/facebookresearch/dinov3 {META_CODE} && git -C {META_CODE} checkout -q {META_COMMIT}"),
    ["matcher.py", "depth.py", "meta.py"])


def patterns(repo: str) -> list:
    """The files fetched, and so the only ones expected later. The DPT heads have no safetensors file."""
    return ["*.json", "*.bin" if "/dpt-" in repo else "*.safetensors"]


@app.function(image=hf_image, volumes={WEIGHTS: weights}, timeout=60 * 60)
def download(repo: str) -> None:
    """Weights go straight from Hugging Face into the Volume, on a CPU container."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo, allow_patterns=patterns(repo))
    done = Path(WEIGHTS, "done", repo.replace("/", "--"))
    done.parent.mkdir(exist_ok=True)
    done.touch()
    weights.commit()


class Runner:
    @modal.enter()
    def start(self):
        self.key = self.runner = self.info = None

    def load(self, key: str):
        """One model at a time, so the memory figure is its own."""
        import torch

        import engine

        if key == self.key:
            return False
        self.key = self.runner = None
        torch.cuda.empty_cache()
        started = time.perf_counter()
        self.runner = self.build(key)
        self.info = {"load_seconds": round(time.perf_counter() - started, 2)} | engine.information(self.runner)
        from PIL import Image

        self.runner.predict(Image.new("RGB", (224, 224), "white"))  # warm-up
        self.key = key
        return True

    def path(self, key: str) -> str:
        from huggingface_hub import snapshot_download

        weights.reload()
        repo = BY_KEY[key]["repo"]
        return snapshot_download(repo, local_files_only=True, allow_patterns=patterns(repo))

    @modal.method()
    def run(self, key: str, images: list, options: dict) -> dict:
        import torch

        import engine

        loaded_now = self.load(key)
        torch.cuda.reset_peak_memory_stats()
        wall, cpu = time.perf_counter(), time.process_time()
        result = engine.run(self.runner, BY_KEY[key]["kind"], images, **options)
        result["stats"] = self.info | {
            "loaded_now": loaded_now,
            "inference_seconds": result.pop("inference_seconds"),
            "total_seconds": round(time.perf_counter() - wall, 3),
            "cpu_seconds": round(time.process_time() - cpu, 2),
            "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 1e6),
        }
        return result


SETTINGS = dict(cpu=4, timeout=30 * 60, scaledown_window=60, max_containers=1)


@app.cls(image=hf_image, gpu="T4", memory=16384, volumes={WEIGHTS: weights}, **SETTINGS)
class Transformers(Runner):
    def build(self, key):
        import engine

        return engine.HFDepth(self.path(key), "cuda")


@app.cls(image=da3_image, gpu="L4", memory=24576, volumes={WEIGHTS: weights}, **SETTINGS)
class DA3(Runner):
    def build(self, key):
        import numpy as np
        import torch
        from depth_anything_3.api import DepthAnything3
        from PIL import Image

        model = DepthAnything3.from_pretrained(self.path(key)).to("cuda").eval()

        class Wrapped:
            patch = 14

            def __init__(self):
                self.model = model

            def predict(self, image):
                depth = model.inference([np.asarray(image)], process_res=image.width).depth[0].astype(np.float32)
                return np.asarray(Image.fromarray(depth).resize(image.size, Image.BILINEAR))

        return Wrapped()


# The 7B weights are 27 GB: a 48 GB GPU holds them, and loading needs room for two copies in memory.
@app.cls(image=dinov3_image, gpu="L40S", memory=72 * 1024, volumes={WEIGHTS: dinov3_weights}, **SETTINGS)
class DINOv3(Runner):
    def build(self, key):
        import meta

        dinov3_weights.reload()
        depther = meta.load_depther()
        depther.predict = depther.features
        return depther


def runner_for(key: str):
    return {"da3": DA3, "dinov3": DINOv3}.get(BY_KEY[key]["kind"], Transformers)()


def listed(volume, folder: str) -> set:
    try:
        return {entry.path for entry in volume.listdir(folder)}
    except (FileNotFoundError, modal.exception.NotFoundError):
        return set()


def downloaded() -> set:
    """Keys of the models ready in a Volume."""
    done, meta_files = listed(weights, "done"), listed(dinov3_weights, "meta")
    ready = {m["key"] for m in MODELS if "done/" + m["repo"].replace("/", "--") in done}
    if {"meta/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth", "meta/dinov3_vit7b16_synthmix_dpt_head-02040be1.pth"} <= meta_files:
        ready.add("dinov3-7b")
    return ready


def run_on_gpu(key: str, images: list, options: dict, ready: set) -> dict:
    if key not in ready:
        if BY_KEY[key]["kind"] == "dinov3":
            raise RuntimeError("DINOv3 weights are not in the Volume, see ../dino/gpu (app.py::fetch_meta)")
        download.remote(BY_KEY[key]["repo"])
        ready.add(key)
    return runner_for(key).run.remote(key, images, options)


@app.local_entrypoint()
def smoke(a: str, b: str, keys: str = "", out: str = "results/smoke"):
    """Each model (or the comma-separated keys) twice on one pair; the second time is the warm one."""
    images = [Path(a).read_bytes(), Path(b).read_bytes()]
    Path(out).mkdir(parents=True, exist_ok=True)
    ready = downloaded()
    for key in keys.split(",") if keys else [m["key"] for m in MODELS]:
        try:
            first = run_on_gpu(key, images, {"size": 518}, ready)
            result = run_on_gpu(key, images, {"size": 518}, ready)
        except Exception as error:
            print(f"{key}: FAILED {type(error).__name__}: {error}", flush=True)
            continue
        stats = result["stats"]
        metres = [r.get("metres") for r in result["results"]]
        print(f"RESULT {key}: {stats['inference_seconds']} s, {stats['peak_memory_mb']} MB GPU, "
              f"load {first['stats']['load_seconds']} s, {stats['parameters_millions']}M, metres {metres}", flush=True)
        for index, r in enumerate(result["results"]):
            Path(out, f"{key}-{index}.png").write_bytes(base64.b64decode(r["colour"].split(",")[1]))
