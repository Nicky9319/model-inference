"""
See-through on Modal: one anime illustration -> layered PSD.
Upstream: https://github.com/shitagaki-lab/see-through (pinned below).

Run from this folder, always with MODAL_ENVIRONMENT=paarth-rabbitlabs:
  modal run --detach app.py::download            # CPU: build image, weights -> Volume
  modal run app.py::check                        # CPU: imports + offline model load
  modal run app.py::smoke --image path/to.png    # GPU (costs money): image -> PSD
"""

import os
import subprocess
import sys

import modal

APP_NAME = "see-through"
GPU = "L4"

REPO_URL = "https://github.com/shitagaki-lab/see-through"
REPO_COMMIT = "fc4440db7c076518e313f378e28b1504e9886a95"
REPO_DIR = "/opt/see-through"
SCRIPT = "inference/scripts/inference_psd.py"

# Keys are the script's default repo ids, so its own from_pretrained calls hit the cache.
MODELS = {
    "layerdifforg/seethroughv0.0.2_layerdiff3d": "4477e6ce529bc6a141732e1a55a4932176db3b89",
    "24yearsold/seethroughv0.0.1_marigold": "4f4ffc46050b6feb764b628859968a26e76e6b6a",
}
# Only used with --tblr-split; upstream fetches it through torch.hub.
LAMA_URL = "https://huggingface.co/dreMaz/AnimeMangaInpainting/resolve/main/lama_large_512px.ckpt"

MODELS_DIR = "/models"
LAMA_PATH = f"{MODELS_DIR}/torch/hub/checkpoints/lama_large_512px.ckpt"
OUT_DIR = "/outputs"

app = modal.App(APP_NAME)
weights = modal.Volume.from_name(f"{APP_NAME}-weights", create_if_missing=True)
outputs = modal.Volume.from_name(f"{APP_NAME}-outputs", create_if_missing=True)
progress = modal.Dict.from_name(f"{APP_NAME}-progress", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.8.0+cu128",
        "torchvision==0.23.0+cu128",
        "torchaudio==2.8.0+cu128",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .run_commands(
        f"git clone {REPO_URL} {REPO_DIR} && cd {REPO_DIR} && git checkout {REPO_COMMIT}",
        f"cd {REPO_DIR} && pip install -r requirements.txt",
    )
    .env({"HF_HOME": f"{MODELS_DIR}/hf", "TORCH_HOME": f"{MODELS_DIR}/torch"})
)
# Small CPU image for turning uploads (SVG or raster) into the PNG that See-through reads.
prep_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libcairo2")
    .pip_install("cairosvg==2.7.1", "pillow==11.0.0")
)


@app.function(image=prep_image, timeout=5 * 60)
def prepare(data: bytes, filename: str) -> dict:
    """Upload -> PNG on white. SVG is rendered first. Transparent backgrounds made whole garments vanish."""
    import io

    from PIL import Image, ImageOps

    is_svg = filename.lower().endswith(".svg") or b"<svg" in data[:4096].lower()
    if is_svg:
        import cairosvg

        # unsafe=False (the default) keeps the SVG from reading files or URLs
        data = cairosvg.svg2png(bytestring=data, output_width=1280, parent_width=1280, parent_height=1280)

    picture = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGBA")
    picture = Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB")
    picture.thumbnail((2048, 2048))
    if all(low > 250 for low, _ in picture.getextrema()):
        raise ValueError("the picture is blank on a white background (white or invisible artwork?)")
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    print(f"converted {filename} to a {picture.width} x {picture.height} PNG", flush=True)
    return {"png": buffer.getvalue(), "converted_from_svg": is_svg, "size": picture.size}


@app.function(image=image, volumes={MODELS_DIR: weights}, timeout=60 * 60, cpu=4, memory=8192)
def download():
    """CPU only. Puts every model the script can load into the weights Volume."""
    from huggingface_hub import snapshot_download
    from torch.hub import download_url_to_file

    for repo_id, revision in MODELS.items():
        path = snapshot_download(repo_id, revision=revision)
        # Offline loads ask for "main"; a download by commit does not record that ref.
        refs = os.path.join(os.path.dirname(os.path.dirname(path)), "refs")
        os.makedirs(refs, exist_ok=True)
        with open(os.path.join(refs, "main"), "w") as f:
            f.write(revision)
        weights.commit()
        print(f"ok {repo_id} -> {path}")

    if not os.path.exists(LAMA_PATH):
        os.makedirs(os.path.dirname(LAMA_PATH), exist_ok=True)
        download_url_to_file(LAMA_URL, LAMA_PATH)
        weights.commit()
    print(f"ok {LAMA_PATH}")


@app.function(image=image, volumes={MODELS_DIR: weights}, timeout=30 * 60, cpu=4, memory=32768)
def check():
    """CPU only. Imports the upstream script and loads every model with the network switched off."""
    code = """
import runpy, sys, torch
runpy.run_path("inference/scripts/inference_psd.py", run_name="import_check")
from utils import inference_utils as iu
import annotators.lama_inpainter
print("imports ok; torch", torch.__version__)

layerdiff, marigold = sys.argv[1], sys.argv[2]
vae = iu.TransparentVAE.from_pretrained(layerdiff, subfolder="trans_vae")
unet = iu.UNetFrameConditionModel.from_pretrained(layerdiff, subfolder="unet")
pipe = iu.KDiffusionStableDiffusionXLPipeline.from_pretrained(layerdiff, trans_vae=vae, unet=unet, scheduler=None)
print("layerdiff loads offline; tag version", unet.get_tag_version())
del pipe, unet, vae
unet = iu.UNetFrameConditionModel.from_pretrained(marigold, subfolder="unet")
iu.MarigoldDepthPipeline.from_pretrained(marigold, unet=unet)
print("marigold loads offline")
torch.load(sys.argv[3], map_location="cpu", weights_only=False)
print("lama checkpoint loads")
"""
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    subprocess.run([sys.executable, "-c", code, *MODELS, LAMA_PATH], cwd=REPO_DIR, env=env, check=True)


def export_layers(psd_path: str, out_dir: str) -> list:
    """Each PSD layer as a full-canvas PNG, bottom layer first, plus preview.png stacked from them."""
    from PIL import Image
    from psd_tools import PSDImage

    psd = PSDImage.open(psd_path)
    preview = Image.new("RGBA", psd.size)
    layers = []
    os.makedirs(f"{out_dir}/layers", exist_ok=True)
    for i, layer in enumerate(psd):
        canvas = Image.new("RGBA", psd.size)
        canvas.paste(layer.topil().convert("RGBA"), (layer.left, layer.top))
        preview.alpha_composite(canvas)
        file = f"layers/{i:02d}_{layer.name.replace(' ', '_')}.png"
        canvas.save(f"{out_dir}/{file}")
        coverage = sum(canvas.getchannel("A").histogram()[11:]) / (psd.width * psd.height)
        layers.append({"name": layer.name, "file": file, "coverage": coverage})
    preview.save(f"{out_dir}/preview.png")
    return layers


@app.function(
    image=image,
    gpu=GPU,
    volumes={MODELS_DIR: weights, OUT_DIR: outputs},
    timeout=15 * 60,
    max_containers=1,  # one GPU at a time, so a queue of uploads cannot multiply the cost
    scaledown_window=60,
)
def infer(data: bytes, name: str, tblr_split: bool = False) -> dict:
    """Runs upstream inference_psd.py on one image and copies its results to the outputs Volume."""
    import shutil
    import tempfile
    import threading
    import time
    from pathlib import Path

    stem, suffix = Path(name).stem, Path(name).suffix
    started = time.time()
    print(f"see-through: starting {name}{' with left/right split' if tblr_split else ''}", flush=True)
    state = {"stage": "loading", "gpu_mib": 0, "peak_gpu_mib": 0, "log": []}
    stop = threading.Event()

    def watch():
        """Track GPU memory and publish stage and log tail for the UI."""
        while not stop.is_set():
            used = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
            )
            state["gpu_mib"] = int(used.split()[0])
            state["peak_gpu_mib"] = max(state["peak_gpu_mib"], state["gpu_mib"])
            progress[stem] = {**state, "seconds": time.time() - started, "log": state["log"][-15:]}
            stop.wait(2)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / f"{stem}{suffix}"
            src.write_bytes(data)
            save_dir = Path(tmp) / "out"
            cmd = [sys.executable, "-u", SCRIPT, "--srcp", str(src), "--save_dir", str(save_dir), "--save_to_psd"]
            if tblr_split:
                cmd.append("--tblr_split")
            env = {**os.environ, "HF_HUB_OFFLINE": "1"}
            # text mode also splits on "\r", which is how tqdm redraws its bar
            run = subprocess.Popen(
                cmd, cwd=REPO_DIR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
            )
            shown = 0.0  # when a progress bar line was last printed
            for line in run.stdout:
                line = line.replace("\x1b[A", "").strip()  # tqdm's cursor-up code
                if not line:
                    continue
                if "%|" in line and ("Materializing" in line or "100%" not in line):  # tqdm redraws hundreds of times a second
                    if time.time() - shown < 2:
                        continue
                    shown = time.time()
                print(line, flush=True)
                state["log"].append(line)
                del state["log"][:-40]
                if "running layerdiff" in line:
                    state["stage"] = "layers"
                elif "running marigold" in line:
                    state["stage"] = "depth"
            if run.wait():
                raise RuntimeError("inference_psd.py failed:\n" + "\n".join(state["log"][-15:]))
            seconds = time.time() - started
            state["stage"] = "saving"
            shutil.copytree(save_dir, f"{OUT_DIR}/{stem}", dirs_exist_ok=True)
        layers = export_layers(f"{OUT_DIR}/{stem}/{stem}.psd", f"{OUT_DIR}/{stem}")
    finally:
        stop.set()
        watcher.join()
    outputs.commit()
    return {
        "psd": f"{stem}/{stem}.psd",
        "layers": layers,
        "seconds": seconds,  # the upstream script only: model loading and inference
        "total_seconds": time.time() - started,
        "peak_gpu_mib": state["peak_gpu_mib"],
    }


@app.local_entrypoint()
def smoke(image: str, tblr_split: bool = False):
    """One or more images (comma separated local paths) on a GPU, one after another."""
    for path in image.split(","):
        with open(path, "rb") as f:
            data = f.read()
        result = infer.remote(data, os.path.basename(path), tblr_split)
        names = ", ".join(layer["name"] for layer in result["layers"])
        print(f"{result['seconds']:.0f} s, peak {result['peak_gpu_mib']} MiB, {len(result['layers'])} layers: {names}")
        print(f"fetch: modal volume get {APP_NAME}-outputs /{os.path.dirname(result['psd'])} .")
