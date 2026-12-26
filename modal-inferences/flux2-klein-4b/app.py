"""
FLUX.2 klein 4B on Modal: frame A + frame B + rough frame + prompt -> PNG.

Run from this folder, always with MODAL_ENVIRONMENT=paarth-rabbitlabs:
  modal run app.py::download                      # one time, CPU only: weights -> Volume
  modal run app.py::smoke                         # one GPU job (test drawings if no frames given)
  modal run app.py::smoke --frame-a a.png --frame-b b.png --rough r.png
  modal run --detach app.py::batch --jobs jobs.json
"""

import io
import json
from pathlib import Path

import modal

APP_NAME = "flux2-klein-4b"
MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
GPU = "L40S"
PIP_DEPS = [
    "torch==2.8.0",
    "diffusers==0.43.0",          # has Flux2KleinPipeline
    "transformers==5.27.1",       # Qwen3 text encoder
    "accelerate==1.16.0",
    "huggingface_hub==2.8.0",
    "hf_xet==1.8.2",
    "safetensors==0.8.0",
    "pillow==13.0.0",
]
SECRETS = []                      # public model (Apache 2.0)

# The repo root also holds a single-file copy of the transformer; diffusers does not use it.
SKIP_FILES = ["flux-2-klein-4b.safetensors", "*.jpg"]

DEFAULT_PROMPT = (
    "Images 1 and 2 are two key frames of an animation. Image 3 is a rough drawing of the frame "
    "between them. Redraw image 3 as a clean frame in exactly the style, line work and character "
    "design of images 1 and 2, keeping the pose of image 3."
)

WEIGHTS_VOLUME = f"{APP_NAME}-weights"
OUTPUT_VOLUME = f"{APP_NAME}-outputs"
MODELS_DIR = "/models"
LOCAL_MODEL_PATH = f"{MODELS_DIR}/model"
OUT_DIR = "/outputs"

app = modal.App(APP_NAME)
weights = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True)
outputs = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
# One image for download and inference, so download() also builds the GPU image.
# The last step fails the build if the pipeline class cannot be imported.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*PIP_DEPS)
    .run_commands("python -c 'from diffusers import Flux2KleinPipeline; print(\"pipeline import ok\")'")
)


@app.function(
    image=image,
    volumes={MODELS_DIR: weights},
    secrets=SECRETS,
    timeout=60 * 60,
)
def download():
    """One-time, CPU only: pulls weights into the Volume and checks them against the repo."""
    from fnmatch import fnmatch
    from pathlib import Path

    from diffusers import Flux2KleinPipeline
    from huggingface_hub import HfApi, snapshot_download

    snapshot_download(MODEL_ID, revision=REVISION, local_dir=LOCAL_MODEL_PATH, ignore_patterns=SKIP_FILES)
    weights.commit()

    info = HfApi().model_info(MODEL_ID, revision=REVISION, files_metadata=True)
    total, bad = 0, []
    for f in info.siblings:
        if any(fnmatch(f.rfilename, p) for p in SKIP_FILES):
            continue
        local = Path(LOCAL_MODEL_PATH) / f.rfilename
        if not local.is_file() or local.stat().st_size != f.size:
            bad.append(f.rfilename)
        total += f.size
    if bad:
        raise RuntimeError(f"missing or wrong size: {bad}")
    print(f"{Flux2KleinPipeline.__name__} imports; all files match the repo, {total / 1e9:.2f} GB")
    return f"weights saved to {WEIGHTS_VOLUME}:/model"


prep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libcairo2")
    .pip_install("pillow==13.0.0", "cairosvg==2.8.2")
)


@app.function(image=prep_image, timeout=5 * 60)
def prepare(data: bytes, filename: str) -> bytes:
    """Upload (PNG, JPG, WEBP or SVG) -> RGB PNG on white, the form infer() reads."""
    is_svg = filename.lower().endswith(".svg") or b"<svg" in data[:4096].lower()
    if is_svg:
        import cairosvg

        # unsafe=False (the default) keeps the SVG from reading files or URLs
        data = cairosvg.svg2png(bytestring=data, output_width=1024, parent_width=1024, parent_height=1024)
    print(f"Converting {filename} ({len(data) // 1024} KB, svg={is_svg})", flush=True)
    picture = _open_rgb(data)
    if all(low > 250 for low, _ in picture.getextrema()):
        raise ValueError("the picture is blank on a white background (white or invisible artwork?)")
    picture.thumbnail((1024, 1024))
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    return buffer.getvalue()


def _open_rgb(data: bytes):
    """Decode an image onto white, so transparent line art does not turn black."""
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")


def _demo_frames():
    """Three simple drawings (a ball moving right) for a smoke test without real frames."""
    from PIL import Image, ImageDraw

    frames = []
    for x, width in ((140, 8), (620, 8), (380, 3)):
        img = Image.new("RGB", (1024, 1024), "white")
        d = ImageDraw.Draw(img)
        d.line([(0, 750), (1024, 750)], fill="black", width=6)
        d.ellipse([x, 480, x + 260, 740], outline="black", width=width)
        frames.append(img)
    return frames


@app.cls(
    image=image,
    gpu=GPU,
    volumes={MODELS_DIR: weights, OUT_DIR: outputs},
    secrets=SECRETS,
    timeout=60 * 20,
    scaledown_window=60,
    max_containers=1,
)
class Model:
    @modal.enter()
    def load(self):
        import time

        import torch
        from diffusers import Flux2KleinPipeline

        start = time.time()
        print(f"Container up on {torch.cuda.get_device_name(0)}. Loading the model...", flush=True)
        weights.reload()
        self.pipe = Flux2KleinPipeline.from_pretrained(
            LOCAL_MODEL_PATH, torch_dtype=torch.bfloat16, local_files_only=True
        ).to("cuda")
        self.load_seconds = round(time.time() - start, 1)
        print(f"Model loaded in {self.load_seconds} s", flush=True)

    @modal.method()
    def infer(self, job_id: str, payload: dict) -> dict:
        """
        payload: frame_a, frame_b, rough (image file bytes; omit all three for test drawings),
        and optionally prompt, steps (4), seed (0), width, height.
        Writes <job_id>.png and <job_id>.json to the outputs Volume.
        Returns the metadata plus "path" and "png" (the file bytes).
        """
        import time

        import torch

        keys = ("frame_a", "frame_b", "rough")
        if any(k in payload for k in keys):
            images = [_open_rgb(payload[k]) for k in keys]
        else:
            images = _demo_frames()

        # Output size follows frame A (capped at ~1 megapixel, multiples of 16).
        w, h = images[0].size
        scale = min(1.0, (1024 * 1024 / (w * h)) ** 0.5)
        width = payload.get("width") or int(w * scale) // 16 * 16
        height = payload.get("height") or int(h * scale) // 16 * 16

        prompt = payload.get("prompt") or DEFAULT_PROMPT
        steps = payload.get("steps", 4)        # distilled model: 4 steps, guidance is ignored
        seed = payload.get("seed", 0)

        print(f"Job {job_id}: {width}x{height}, {steps} steps, seed {seed}", flush=True)

        def report_step(pipe, step, timestep, kwargs):
            print(f"Job {job_id}: step {step + 1}/{steps} done at {time.time() - start:.1f} s", flush=True)
            return kwargs

        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        # A list of images = several references, numbered in this order.
        result = self.pipe(
            image=images,
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=1.0,
            generator=torch.Generator("cuda").manual_seed(seed),
            callback_on_step_end=report_step,
        ).images[0]
        seconds = round(time.time() - start, 2)

        path = f"{OUT_DIR}/{job_id}.png"
        result.save(path)
        meta = {"job_id": job_id, "prompt": prompt, "steps": steps, "seed": seed,
                "width": width, "height": height, "seconds": seconds, "load_seconds": self.load_seconds,
                "gpu": torch.cuda.get_device_name(0),
                "peak_gpu_mib": torch.cuda.max_memory_allocated() // 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20}
        with open(f"{OUT_DIR}/{job_id}.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
        outputs.commit()
        print(f"Job {job_id}: saved after {seconds} s, peak {meta['peak_gpu_mib']} MiB", flush=True)
        with open(path, "rb") as f:
            return {**meta, "path": path, "png": f.read()}


def _read_frames(payload: dict, base: Path) -> dict:
    """Replace local file paths in a payload with the file contents."""
    keys = ("frame_a", "frame_b", "rough")
    given = [k for k in keys if payload.get(k)]
    if given and len(given) != 3:
        raise ValueError(f"give all of {keys} or none, got {given}")
    return {**payload, **{k: (base / payload[k]).read_bytes() for k in given}}


@app.local_entrypoint()
def smoke(frame_a: str = "", frame_b: str = "", rough: str = "", prompt: str = ""):
    """One job. Without frames it uses three test drawings."""
    payload = {k: v for k, v in
               {"frame_a": frame_a, "frame_b": frame_b, "rough": rough, "prompt": prompt}.items() if v}
    path = Model().infer.remote("smoke-test", _read_frames(payload, Path.cwd()))["path"]
    print(f"{path}\nfetch: modal volume get {OUTPUT_VOLUME} /smoke-test.png .")


@app.local_entrypoint()
def batch(jobs: str):
    """
    jobs.json: [{"id": "...", "payload": {"frame_a": "a.png", "frame_b": "b.png",
    "rough": "r.png", "prompt": "..."}}]. Paths are relative to jobs.json.
    """
    items = json.loads(Path(jobs).read_text(encoding="utf-8"))
    base = Path(jobs).resolve().parent
    ids = [item["id"] for item in items]
    payloads = [_read_frames(item["payload"], base) for item in items]
    Model().infer.spawn_map(ids, payloads)
    print(f"submitted {len(ids)} jobs to {APP_NAME}")
