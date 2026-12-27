"""
DINOv3 / DINOv2 features and depth on Modal. The code that runs the models is ../core.

Run from this folder, with MODAL_ENVIRONMENT=paarth-rabbitlabs:
  modal run app.py::smoke --a front.png --b side.png      # every downloadable model on a T4
  python ui.py                                            # the test page

DINOv3 comes from Meta's own download links (the email after access is granted), not from Hugging Face:
  modal run app.py::fetch_meta --links links.json        # {"file name": "signed URL"}, once, CPU
  modal run app.py::smoke_v3 --a front.png --b side.png  # DINOv3 on a T4, and its depth on an L40S
"""

import base64
import gc
import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

APP_NAME = "dinov3"
GPU = "T4"
CPU_CORES = 4
WEIGHTS = "/weights"
DINO = Path(__file__).resolve().parent.parent
CODE = DINO / "core"  # in the container these files sit next to this one instead
FILES = ["models.py", "meta.py", "matcher.py", "depth.py"]


def patterns(repo: str) -> list:
    """The files fetched, and so the only ones expected later. The DPT heads have no safetensors file."""
    return ["*.json", "*.bin" if "/dpt-" in repo else "*.safetensors"]

sys.path.insert(0, str(CODE))  # in the container the files sit next to this one instead

import meta  # noqa: E402
from models import MODELS  # noqa: E402


def token() -> str:
    """HF_TOKEN from the environment, else from dino/.env. Empty when there is none."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env = DINO / ".env"
    for line in env.read_text().splitlines() if env.is_file() else []:
        name, _, value = line.partition("=")
        if name.strip() == "HF_TOKEN":
            return value.strip().strip("\"'")
    return ""


app = modal.App(APP_NAME)
weights = modal.Volume.from_name(f"{APP_NAME}-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libcairo2")
    .pip_install("torch==2.9.1", "transformers==5.27.1", "cairosvg==2.9.1", "numpy==2.5.5", "pillow==13.0.0")
    # What Meta's DINOv3 code imports.
    .apt_install("git")
    .pip_install("torchvision==0.24.1", "ftfy", "omegaconf", "regex", "scikit-learn", "submitit", "termcolor", "torchmetrics")
    .run_commands(f"git clone https://github.com/facebookresearch/dinov3 {meta.CODE} && git -C {meta.CODE} checkout -q {meta.COMMIT}")
    .env({"HF_HOME": WEIGHTS, "PYTHONUNBUFFERED": "1"})
)
if modal.is_local():
    for name in FILES:
        image = image.add_local_file(CODE / name, f"/root/{name}")


@app.function(image=image, volumes={WEIGHTS: weights}, cpu=4, memory=4096, timeout=3 * 60 * 60)
def download_meta(links: dict) -> None:
    Path(meta.FOLDER).mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        for done in pool.map(lambda item: meta.fetch_file(*item), sorted(links.items(), key=lambda item: "vit7b" in item[0])):
            print(done, flush=True)
            weights.commit()


@app.local_entrypoint()
def fetch_meta(links: str):
    """Only the files the page uses. The links are signed and expire, so they are never stored here."""
    given = json.loads(Path(links).read_text())
    download_meta.remote({name: given[name] for name in meta.FILES})


def marker(repo: str) -> str:
    """A file in the Volume that says this model is fully downloaded."""
    return "done/" + repo.replace("/", "--")


@app.function(image=image, volumes={WEIGHTS: weights}, secrets=[modal.Secret.from_dict({"HF_TOKEN": token() if modal.is_local() else ""})], timeout=60 * 60)
def download(repo: str) -> None:
    """Weights go straight from Hugging Face into the Volume, on a CPU container."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo, allow_patterns=patterns(repo))
    done = Path(WEIGHTS, marker(repo))
    done.parent.mkdir(exist_ok=True)
    done.touch()
    weights.commit()


def data_url(picture) -> str:
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class Runner:
    @modal.enter()
    def start(self):
        self.loaded = {}  # repository -> (model, its figures)

    def load(self, key: str, repo: str, depth: bool):
        import torch
        from huggingface_hub import snapshot_download

        from depth import Depther
        from matcher import Matcher

        if repo in self.loaded:
            return self.loaded[repo], False
        self.loaded.clear()  # one model at a time, so the memory figure is its own
        gc.collect()  # the 7B models do not fit next to each other
        torch.cuda.empty_cache()
        weights.reload()
        started = time.perf_counter()
        if key == meta.DEPTH_KEY:
            runner = meta.load_depther()
        elif key in meta.FEATURES:
            runner = meta.load_matcher(key, "cuda")
        else:
            runner = (Depther if depth else Matcher)(snapshot_download(repo, local_files_only=True, allow_patterns=patterns(repo)), device="cuda")
        parameters = list(runner.model.parameters())
        info = {
            "load_seconds": round(time.perf_counter() - started, 2),
            "parameters_millions": round(sum(p.numel() for p in parameters) / 1e6, 1),
            "weights_mb": round(sum(p.numel() * p.element_size() for p in parameters) / 1e6),
            "threads": torch.get_num_threads(),
        }
        from PIL import Image

        runner.features(Image.new("RGB", (224, 224), "white"))  # warm-up, so the first timing is not inflated
        self.loaded[repo] = runner, info
        return self.loaded[repo], True

    @modal.method()
    def run(self, key: str, job: str, repo: str, images: list, options: dict) -> dict:
        import torch

        (runner, info), loaded_now = self.load(key, repo, job == "depth")
        torch.cuda.reset_peak_memory_stats()
        wall, cpu = time.perf_counter(), time.process_time()
        if job in ("match", "hybrid"):
            result = runner.match(*images, **options)
        elif job == "segment":
            result = runner.segment(images, **options)
        else:
            result = runner.depth(images, **options)
        wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
        for name in ("images", "inputs", "regions"):
            if name in result:
                result[name] = [data_url(picture) for picture in result[name]]
        result["stats"] = info | {
            "loaded_now": loaded_now,
            "inference_seconds": result.pop("inference_seconds"),
            "total_seconds": round(wall, 3),
            "cpu_seconds": round(cpu, 2),
            "cores_busy": round(cpu / wall, 1),
            "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 1e6),
        }
        result["model"] = repo
        return result


@app.cls(image=image, gpu=GPU, cpu=CPU_CORES, memory=16384, volumes={WEIGHTS: weights},
         timeout=20 * 60, scaledown_window=120, max_containers=1)
class Model(Runner):
    pass


# The 7B weights are 27 GB: a 48 GB GPU holds them, and loading needs room for two copies in memory.
@app.cls(image=image, gpu="L40S", cpu=CPU_CORES, memory=72 * 1024, volumes={WEIGHTS: weights},
         timeout=30 * 60, scaledown_window=120, max_containers=1)
class BigModel(Runner):
    pass


def runner_for(key: str):
    return BigModel() if key in (meta.DEPTH_KEY, meta.BIG_KEY) else Model()


def present(key: str, repo: str, have: set) -> bool:
    if key == meta.DEPTH_KEY or key in meta.FEATURES:
        return all(f"meta/{name}" in have for name in meta.needed(key))
    return marker(repo) in have


def downloaded() -> set:
    """Markers of the models already in the Volume."""
    found = set()
    for folder in ("done", "meta"):
        try:
            found |= {entry.path for entry in weights.listdir(folder)}
        except (FileNotFoundError, modal.exception.NotFoundError):
            pass
    return found


@app.local_entrypoint()
def smoke(a: str, b: str, out: str = "results/smoke"):
    """Every model that can be downloaded, on one pair: matching for feature models, depth for the others."""
    images = [Path(a).read_bytes(), Path(b).read_bytes()]
    Path(out).mkdir(parents=True, exist_ok=True)
    have, model = downloaded(), Model()
    for key, label, repo, gated in MODELS:
        if key.startswith(("v3-", "d-v3")):
            continue  # see smoke_v3
        if marker(repo) not in have:
            if gated and not token():
                print(f"{label}: skipped, needs HF_TOKEN")
                continue
            try:
                download.remote(repo)
            except Exception as error:
                print(f"{label}: download failed: {type(error).__name__}: {error}")
                continue
        job = "depth" if key.startswith("d-") else "match"
        result = model.run.remote(key, job, repo, images, {"size": 448})
        stats = result["stats"]
        print(f"{label}: {stats['inference_seconds']} s, {stats['peak_memory_mb']} MB GPU, {stats['parameters_millions']}M")
        if job == "depth":
            for index, url in enumerate(result["images"]):
                Path(out, f"{key}-{index}.png").write_bytes(base64.b64decode(url.split(",")[1]))


@app.local_entrypoint()
def smoke_v3(a: str, b: str, out: str = "results/smoke-v3"):
    """Every DINOv3 model in the Volume on one pair. Saves depth maps and part colourings."""
    images = [Path(a).read_bytes(), Path(b).read_bytes()]
    Path(out).mkdir(parents=True, exist_ok=True)
    have = downloaded()
    for key, label, repo, _ in MODELS:
        if not key.startswith(("v3-", "d-v3")):
            continue
        if not present(key, repo, have):
            print(f"{label}: not downloaded, see fetch_meta")
            continue
        job = "depth" if key == meta.DEPTH_KEY else "hybrid"
        options = {"size": 448} if job == "depth" else {"size": 448, "parts": 6}
        result = runner_for(key).run.remote(key, job, repo, images, options)
        stats = result["stats"]
        extra = "" if job == "depth" else f", {result['mutual_matches']} matches, similarity {result['image_similarity']}"
        print(f"{label}: {stats['inference_seconds']} s, {stats['peak_memory_mb']} MB GPU, "
              f"load {stats['load_seconds']} s, {stats['parameters_millions']}M{extra}")
        for index, url in enumerate(result["images" if job == "depth" else "regions"]):
            Path(out, f"{key}-{index}.png").write_bytes(base64.b64decode(url.split(",")[1]))
