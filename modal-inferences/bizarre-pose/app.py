"""
bizarre-pose-estimator on Modal: one illustrated character -> 17 body keypoints, bounding box and mask.

Run from this folder, with MODAL_ENVIRONMENT=paarth-rabbitlabs:
  modal run app.py::setup                          # once, CPU: all weights -> Volume
  modal run app.py::smoke --image drawing.png      # CPU container
  modal run app.py::smoke --image drawing.png --gpu   # T4
"""

import io
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import modal

APP_NAME = "bizarre-pose"
GPU = "T4"
CPU_CORES = 4
SRC = "/app/src"
PYTHON = "/app/venv/bin/python"  # the upstream Python 3.8 venv, not the Python running this file
WEIGHTS = "/weights"
# The authors' original Drive folder now only holds a redirect.txt pointing to the folder with this file.
MODELS_ZIP_ID = "17N5PutpYJTlKuNB6bdDaiQsPSIkYtiPm"  # bizarre_pose_models.zip
ENV = {"TORCH_HOME": f"{WEIGHTS}/cache/torch", "FVCORE_CACHE": f"{WEIGHTS}/cache/fvcore"}

app = modal.App(APP_NAME)
weights = modal.Volume.from_name(f"{APP_NAME}-weights", create_if_missing=True)
HERE = Path(__file__).parent
image = modal.Image.from_dockerfile(HERE / "Dockerfile", context_dir=HERE).env(ENV)


class Worker:
    """The long-lived worker.py process that holds the loaded models."""

    def __init__(self, device):
        weights.reload()
        root = Path(f"{WEIGHTS}/root")
        if not root.is_dir():
            raise RuntimeError("no weights yet: run `modal run app.py::setup` first")
        # The zip mirrors the repo layout: link its files into the checkout.
        for item in root.rglob("*"):
            target = Path(SRC) / item.relative_to(root)
            if item.is_file() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(item)
        self.process = subprocess.Popen([PYTHON, "/app/worker.py", device], cwd=SRC, text=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.load_seconds = self.read()["load_seconds"]

    def read(self):
        for line in self.process.stdout:
            if line.startswith("@@"):
                return json.loads(line[2:])
            print(line, end="", flush=True)
        raise RuntimeError(f"the model process exited with code {self.process.wait()}, see the container log")

    def run(self, data: bytes) -> dict:
        from_start = time.time()
        with tempfile.NamedTemporaryFile(suffix=".png") as handle:
            handle.write(data)
            handle.flush()
            self.process.stdin.write(handle.name + "\n")
            self.process.stdin.flush()
            result = self.read()
        if "error" in result:
            raise RuntimeError(result["error"])
        return {**result, "load_seconds": self.load_seconds, "call_seconds": round(time.time() - from_start, 2)}


common = dict(image=image, volumes={WEIGHTS: weights}, timeout=20 * 60, scaledown_window=120, max_containers=1)


@app.cls(cpu=CPU_CORES, memory=8192, **common)
class CpuModel:
    @modal.enter()
    def load(self):
        self.worker = Worker("cpu")

    @modal.method()
    def infer(self, data: bytes) -> dict:
        return {**self.worker.run(data), "device": "cpu", "hardware": f"{CPU_CORES} CPU cores"}


@app.cls(gpu=GPU, **common)
class GpuModel:
    @modal.enter()
    def load(self):
        self.worker = Worker("cuda")

    @modal.method()
    def infer(self, data: bytes) -> dict:
        return {**self.worker.run(data), "device": "gpu", "hardware": GPU}


@app.function(image=image, volumes={WEIGHTS: weights}, cpu=4, memory=8192, timeout=60 * 60)
def setup() -> None:
    """One-time, CPU only: unpack the authors' weights, then fill the pretrained-backbone caches."""
    done = Path(f"{WEIGHTS}/.done-models")
    if not done.exists():
        archive = "/tmp/models.zip"
        subprocess.run(["gdown", MODELS_ZIP_ID, "-O", archive], check=True)
        print("zip size:", os.path.getsize(archive), "bytes", flush=True)
        subprocess.run(["unzip", "-q", "-o", archive, "-d", "/tmp/unzipped"], check=True)
        # Keep repo-relative paths, dropping any wrapper folder above _train/.
        train = next(p for p in Path("/tmp/unzipped").rglob("_train") if p.is_dir())
        subprocess.run(["cp", "-r", f"{train.parent}/.", f"{WEIGHTS}/root"] if Path(f"{WEIGHTS}/root").exists()
                       else ["cp", "-r", str(train.parent), f"{WEIGHTS}/root"], check=True)
        done.touch()
        weights.commit()
    for path in sorted(Path(f"{WEIGHTS}/root").rglob("*")):
        if path.is_file():
            print(path.relative_to(f"{WEIGHTS}/root"), path.stat().st_size)
    Worker("cpu")  # building the models downloads the torchvision and detectron2 backbones into the Volume
    weights.commit()


@app.local_entrypoint()
def smoke(image: str, gpu: bool = False):
    """Run one local picture (PNG/JPEG/WebP) and print the keypoints."""
    from_start = time.time()
    model = GpuModel() if gpu else CpuModel()
    result = model.infer.remote(Path(image).read_bytes())
    result.pop("mask_png")
    print(json.dumps(result, indent=1))
    print(f"wall time: {time.time() - from_start:.1f} s")
