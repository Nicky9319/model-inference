"""
Sketch2Pose on Modal: one character sketch -> a fitted 3D body (SMPL-X).

Run from this folder, with MODAL_ENVIRONMENT=paarth-rabbitlabs:
  modal volume put sketch2pose-weights <models_smplx_v1_1.zip> /smplx/models_smplx_v1_1.zip   # once
  modal run app.py::setup                        # once, CPU: all weights -> Volume
  modal run app.py::check                        # CPU: imports and model loading, no inference
  modal run app.py::smoke --image sketch.png     # GPU (L4): one full run, results downloadable
  modal volume get sketch2pose-outputs <run-id> ./results/
"""

import collections
import io
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

import modal

APP_NAME = "sketch2pose"
GPU = "L4"
SRC = "/app/src"
PYTHON = f"{SRC}/venv/bin/python"  # the upstream Python 3.10 venv, not the Python running this file
WEIGHTS = "/weights"
OUT = "/outputs"
SMPLX_ZIP = f"{WEIGHTS}/smplx/models_smplx_v1_1.zip"  # gated, non-commercial: stays in this private Volume
POSE_ARGS = ["--device", "cuda", "--use-contacts", "--use-natural", "--use-cos", "--use-angle-transf"]

# The public assets of upstream scripts/download.sh (its test images are not needed).
PUBLIC = {
    "data.tar.gz": "https://visiondata.cis.upenn.edu/spin/data.tar.gz",
    "smplify-xmc-essentials.zip": "https://download.is.tue.mpg.de/tuch/smplify-xmc-essentials.zip",
    "models.zip": "http://www-labs.iro.umontreal.ca/~bmpix/sketch2pose/models.zip",
}

app = modal.App(APP_NAME)
weights = modal.Volume.from_name(f"{APP_NAME}-weights", create_if_missing=True)
outputs = modal.Volume.from_name(f"{APP_NAME}-outputs", create_if_missing=True)
progress = modal.Dict.from_name(f"{APP_NAME}-progress", create_if_missing=True)  # run id -> live state, for ui.py
STAGES = ("spin", "eft", "dc", "us")  # upstream writes <stage>.png when that fitting stage is over
HERE = Path(__file__).parent
image = modal.Image.from_dockerfile(HERE / "Dockerfile", context_dir=HERE)


@app.function(image=image, volumes={WEIGHTS: weights}, cpu=4, memory=8192, timeout=60 * 60)
def setup() -> list[str]:
    """One-time, CPU only: fetch the public assets and unpack them and the SMPL-X zip into the Volume."""
    models = Path(f"{WEIGHTS}/models")
    models.mkdir(exist_ok=True)
    if not Path(SMPLX_ZIP).is_file():
        raise RuntimeError("upload the SMPL-X zip first, see the top of app.py")

    for name, url in PUBLIC.items():
        done = Path(f"{WEIGHTS}/.done-{name}")
        if done.exists():
            continue
        archive = f"/tmp/{name}"
        print("downloading", url, flush=True)
        subprocess.run(["wget", "-q", "-O", archive, url], check=True)
        if name.endswith(".zip"):
            subprocess.run(["unzip", "-q", "-o", archive, "-d", str(models)], check=True)
        else:
            subprocess.run(["tar", "-xf", archive, "-C", str(models), "data/smpl_mean_params.npz"], check=True)
        Path(archive).unlink()
        done.touch()
        weights.commit()

    done = Path(f"{WEIGHTS}/.done-smplx")
    if not done.exists():
        subprocess.run(["unzip", "-q", "-o", SMPLX_ZIP, "-d", str(models)], check=True)
        done.touch()
        weights.commit()
    return sorted(p.relative_to(models).as_posix() for p in models.glob("*"))


# Run by check() inside the upstream venv: import everything pose.py imports and load every model on the CPU.
CHECK = """
import sys; sys.path.insert(0, "src")
import torch, torchvision, pose, selfcontact, spin, cv2
args = None
sys.argv = ["pose.py", "--save-path", "/tmp/x", "--img-path", "/tmp/x.png"]
args = pose.parse_args()
cv2.dnn.readNetFromONNX(args.pose_estimation_model_path)
cv2.dnn.readNetFromONNX(args.contact_model_path)
model = spin.hmr(args.smpl_mean_params_path, pretrained=False)
model.load_state_dict(torch.load(args.spin_model_path, map_location="cpu")["model"], strict=True)
spin.SMPLX(args.smpl_model_dir, batch_size=1, create_transl=False, use_pca=False)
selfcontact.SelfContact(essentials_folder=args.essentials_dir, geothres=0.3, euclthres=0.02,
                        test_segments=True, compute_hd=True, model_type=args.smpl_type, device="cpu")
for path in (args.bone_parametrization_path, args.foot_inds_path):
    open(path, "rb").close()
import pyrender; pyrender.OffscreenRenderer(64, 64).delete()
print("OK: torch", torch.__version__, "torchvision", torchvision.__version__, "built for CUDA", torch.version.cuda)
"""


@app.function(image=image, volumes={WEIGHTS: weights}, cpu=4, memory=16384, timeout=20 * 60)
def check() -> None:
    """CPU only: the venv imports, the weights load, the offscreen renderer starts. No inference."""
    subprocess.run([PYTHON, "-c", CHECK], cwd=SRC, check=True)


def gpu_mib() -> int:
    """GPU memory in use on the whole card, as nvidia-smi reports it."""
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()[0])


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


@app.function(
    image=image,
    gpu=GPU,
    volumes={WEIGHTS: weights, OUT: outputs},
    timeout=60 * 60,
    scaledown_window=60,
    max_containers=1,
)
def infer(data: bytes, run_id: str = "", pose_only: bool = False) -> dict:
    """One sketch in; upstream's result files go to the outputs Volume under <run-id>/."""
    from PIL import Image

    weights.reload()
    picture = Image.open(io.BytesIO(data)).convert("RGBA")
    flat = Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB")
    run_id = run_id or new_run_id()
    run_dir = Path(f"{OUT}/{run_id}")
    run_dir.mkdir(parents=True)
    sketch = run_dir / "sketch.png"
    flat.save(sketch)

    # pose.py silently falls back to the CPU if CUDA is missing; fail instead.
    subprocess.run([PYTHON, "-c", "import torch; assert torch.cuda.is_available(), 'no CUDA'"], check=True)
    command = [PYTHON, "src/pose.py", "--save-path", str(run_dir), "--img-path", str(sketch)]
    command += ["--device", "cuda"] if pose_only else POSE_ARGS  # the other flags only affect the fitting
    env = {**os.environ, "POSE_ONLY": "1"} if pose_only else None
    start = time.time()
    lines = collections.deque(maxlen=30)
    state = {"peak_gpu_mib": 0}
    finished = threading.Event()

    def report():
        while not finished.is_set():
            state["peak_gpu_mib"] = max(state["peak_gpu_mib"], gpu_mib())
            done = [name for name in STAGES if (run_dir / "sketch" / f"{name}.png").is_file()]
            progress[run_id] = {"done": done, "seconds": round(time.time() - start), "log": list(lines), **state}
            finished.wait(2)

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        process = subprocess.Popen(command, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, errors="replace", env=env)
        for line in process.stdout:  # text mode also splits progress bars at "\r"
            print(line, end="", flush=True)  # into the container log as it happens
            if line.strip():
                lines.append(line.strip()[:200])
        if process.wait():
            raise RuntimeError(f"pose.py exited with code {process.returncode}:\n" + "\n".join(list(lines)[-8:]))
    finally:
        finished.set()
        reporter.join()
        outputs.commit()  # keep partial results of a failed run too
    return {
        "run_id": run_id,
        "seconds": round(time.time() - start, 1),
        "peak_gpu_mib": state["peak_gpu_mib"],
        "files": sorted(p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*") if p.is_file()),
    }


@app.local_entrypoint()
def smoke(image: str, pose_only: bool = False):
    """Run one local sketch (PNG/JPEG/WebP) on the GPU."""
    result = infer.remote(Path(image).read_bytes(), pose_only=pose_only)
    print(f"run {result['run_id']} took {result['seconds']} s, peak GPU {result['peak_gpu_mib']} MiB")
    print("\n".join(result["files"]))
    print(f"fetch: modal volume get {APP_NAME}-outputs {result['run_id']} ./results/")
