"""
CLIPasso on Modal: how do loss and sketch quality change with the number of strokes?

Run from this folder:
  modal run app.py::download                 # once: weights -> Volume
  modal run app.py::smoke                    # one short run (100 iterations, 16 strokes)
  modal run app.py::smoke --num-iter 2001    # one full run, to time it before the sweep
  modal run --detach app.py::sweep           # 4 images x 6 stroke counts, auto stop (N=100)
  modal volume get clipasso-outputs / ./results
"""

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

APP_NAME = "clipasso"
GPU = "T4"
REPO = "/opt/CLIPasso"
WEIGHTS = "/weights"
OUT = "/outputs"

IMAGES = ["camel.png", "flamingo.png", "horse.png", "rose.jpeg"]  # shipped in the CLIPasso repo
STROKES = [4, 8, 16, 32, 64, 128]
NUM_ITER = 2001  # default of the upstream run_object_sketching.py
SEED = 0

app = modal.App(APP_NAME)
weights = modal.Volume.from_name(f"{APP_NAME}-weights", create_if_missing=True)
outputs = modal.Volume.from_name(f"{APP_NAME}-outputs", create_if_missing=True)
progress = modal.Dict.from_name(f"{APP_NAME}-progress", create_if_missing=True)
image = modal.Image.from_dockerfile(Path(__file__).parent / "Dockerfile")
# Small CPU image for turning uploads (SVG or raster) into the PNG that CLIPasso reads.
prep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libcairo2")
    .pip_install("cairosvg==2.7.1", "pillow==11.0.0")
)


def link_weights():
    """Point the places CLIPasso looks for weights at the Volume."""
    os.makedirs(f"{WEIGHTS}/clip", exist_ok=True)
    os.makedirs(os.path.expanduser("~/.cache"), exist_ok=True)
    if not os.path.lexists(os.path.expanduser("~/.cache/clip")):
        os.symlink(f"{WEIGHTS}/clip", os.path.expanduser("~/.cache/clip"))


@app.function(image=image, volumes={WEIGHTS: weights}, timeout=60 * 60)
def download():
    link_weights()
    subprocess.run(
        ["python", "-c",
         "import CLIP_.clip as c; [c.load(m, 'cpu', jit=False) for m in ('RN101', 'ViT-B/32')]"],
        cwd=REPO, check=True,
    )
    weights.commit()


@app.function(image=prep_image, volumes={OUT: outputs}, timeout=5 * 60)
def prepare(data: bytes, filename: str) -> dict:
    """Upload -> square PNG on white, saved as inputs/<id>.png. SVG is rendered first."""
    import hashlib
    import io

    from PIL import Image, ImageOps

    is_svg = filename.lower().endswith(".svg") or b"<svg" in data[:4096].lower()
    if is_svg:
        import cairosvg

        # unsafe=False (the default) keeps the SVG from reading files or URLs
        data = cairosvg.svg2png(bytestring=data, output_width=1024, parent_width=1024, parent_height=1024)

    picture = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGBA")
    flat = Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB")
    if all(low > 250 for low, _ in flat.getextrema()):
        raise ValueError("the picture is blank on a white background (white or invisible artwork?)")

    # pad to a square so CLIPasso does not stretch it
    flat.thumbnail((1024, 1024))
    side = max(flat.size)
    square = Image.new("RGB", (side, side), "white")
    square.paste(flat, ((side - flat.width) // 2, (side - flat.height) // 2))
    square = square.resize((512, 512), Image.LANCZOS)

    buffer = io.BytesIO()
    square.save(buffer, "PNG")
    png = buffer.getvalue()
    input_id = "up-" + hashlib.sha1(png).hexdigest()[:10]
    os.makedirs(f"{OUT}/inputs", exist_ok=True)
    Path(f"{OUT}/inputs/{input_id}.png").write_bytes(png)
    outputs.commit()
    return {"id": input_id, "png": png, "converted_from_svg": is_svg}


def log_tail(path, lines=15):
    """Last lines of the training log. tqdm redraws with \r, so split on that too."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - 6000))
        text = f.read().decode(errors="replace")
    return [line for line in text.replace("\r", "\n").split("\n") if line.strip()][-lines:]


def watch_run(stop, peak, name, num_iter, log_path):
    """While a run is going: track GPU memory and publish stage, log and newest sketch for the UI."""
    shown, state = -1, {"stage": "loading", "of": num_iter}
    while not stop.is_set():
        used = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        )
        peak[0] = max(peak[0], int(used.split()[0]))
        logs = Path(f"{OUT}/{name}/svg_logs")
        done = [int(p.stem.removeprefix("svg_iter")) for p in logs.glob("svg_iter*.svg")]
        if done:
            state["stage"] = "drawing"
            if shown < 0 or max(done) - shown >= 50:
                shown = max(done)
                state.update(iter=shown, svg=(logs / f"svg_iter{shown}.svg").read_text())
        losses = Path(f"{OUT}/{name}/loss.txt")
        if losses.exists():
            state["curve"] = [float(x) for x in losses.read_text().split()]  # one value per 10 iterations
        progress[name] = {**state, "gpu_mib": int(used.split()[0]), "log": log_tail(log_path)}
        stop.wait(3)


@app.function(
    image=image,
    gpu=GPU,
    volumes={WEIGHTS: weights, OUT: outputs},
    timeout=3 * 60 * 60,
    max_containers=4,  # caps how many GPUs the sweep can use at once
    scaledown_window=60,  # an idle GPU container closes after this many seconds
)
def sketch(target: str, strokes: int, num_iter: int, patience: int = 0) -> dict:
    """One optimisation run. Writes the SVGs, the loss curve and summary.json to the outputs Volume."""
    import shutil

    import numpy as np

    weights.reload()
    outputs.reload()
    link_weights()
    name = run_name(target, strokes, num_iter, patience)
    source = f"{OUT}/inputs/{target}" if target.startswith("up-") else f"{REPO}/target_images/{target}"
    shutil.rmtree(f"{OUT}/{name}", ignore_errors=True)  # no stale files from an earlier identical run

    log_path = f"/tmp/{name}.log"
    Path(log_path).unlink(missing_ok=True)
    progress[name] = {"stage": "gpu", "of": num_iter, "log": ["GPU container started"]}

    stop, peak = threading.Event(), [0]
    watcher = threading.Thread(target=watch_run, args=(stop, peak, name, num_iter, log_path), daemon=True)
    watcher.start()
    print(f"[{strokes} strokes] GPU container started: {target}, up to {num_iter} iterations", flush=True)
    start = time.time()
    try:
        with open(log_path, "wb") as log:
            run = subprocess.Popen(
                ["python", "-u", "painterly_rendering.py", source,
                 "--num_paths", str(strokes), "--output_dir", OUT, "--wandb_name", name,
                 "--num_iter", str(num_iter), "--save_interval", "10", "--seed", str(SEED),
                 "--use_gpu", "1"],
                cwd=REPO, env={**os.environ, "MPLBACKEND": "Agg", "PATIENCE": str(patience)},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            printed = 0.0
            for chunk in iter(lambda: run.stdout.read1(4096), b""):
                log.write(chunk)
                log.flush()
                if time.time() - printed > 3:  # tqdm redraws constantly; one progress line every 3 s is enough
                    lines = [t for t in chunk.decode(errors="replace").replace("\r", "\n").split("\n") if t.strip()]
                    if lines:
                        print(f"[{strokes} strokes] {lines[-1]}", flush=True)
                        printed = time.time()
            code = run.wait()
    finally:
        stop.set()
        watcher.join()
        print("\n".join(log_tail(log_path, 8)), flush=True)
        outputs.commit()  # keep partial results from a failed run too
    if code:
        raise RuntimeError("CLIPasso failed:\n" + "\n".join(log_tail(log_path)))

    config = np.load(f"{OUT}/{name}/config.npy", allow_pickle=True)[()]
    # loss_eval: recorded every 10 iterations, without augmentations.
    curve = [float(x) for x in config["loss_eval"]]
    summary = {
        "image": target, "strokes": strokes, "seed": SEED,
        "num_iter": num_iter,
        "patience": patience,  # 0 = fixed length
        # upstream stops early when the loss stops changing
        "iterations_run": num_iter if len(curve) == (num_iter + 9) // 10 else (len(curve) - 1) * 10 + 1,
        "seconds": round(time.time() - start, 1),
        "peak_gpu_mib": peak[0],
        "final_loss": curve[-1], "best_loss": min(curve),
        "loss_curve": curve,
    }
    with open(f"{OUT}/{name}/summary.json", "w") as f:
        json.dump(summary, f)
    outputs.commit()
    return summary


def run_name(target: str, strokes: int, num_iter: int, patience: int = 0) -> str:
    auto = f"_auto{patience}" if patience else ""
    return f"{os.path.splitext(target)[0]}_{strokes:03d}strokes_{num_iter}iter{auto}_seed{SEED}"


@app.local_entrypoint()
def smoke(target: str = "camel.png", strokes: int = 16, num_iter: int = 100):
    result = sketch.remote(target, strokes, num_iter)
    print({k: v for k, v in result.items() if k != "loss_curve"})


@app.local_entrypoint()
def sweep(num_iter: int = NUM_ITER, patience: int = 100):
    """Every image at every stroke count; each run stops after `patience` iterations without a better loss."""
    jobs = [(img, n, num_iter, patience) for img in IMAGES for n in STROKES]
    for r in sketch.starmap(jobs, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("FAILED", r)
        else:
            print(r["image"], r["strokes"], "best", round(r["best_loss"], 4), "stopped at", r["iterations_run"], flush=True)
