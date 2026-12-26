"""
Qwen-Image-Edit-2511 on Modal: frame A + frame B + rough frame + prompt -> PNG.
Layout follows ../template/app.py; procedure in ../SOP.md.

Run from this folder, with MODAL_ENVIRONMENT=paarth-rabbitlabs:
  modal run --detach app.py::download                      # one time, CPU only
  modal run app.py::smoke                                  # starts a GPU
  modal run --detach app.py::batch --jobs jobs.json        # starts a GPU
"""

import io
import json
import os
import time

import modal

# ---------------------------------------------------------------------------
# Model settings
# ---------------------------------------------------------------------------
APP_NAME = "qwen-image-edit-2511"
MODEL_ID = "Qwen/Qwen-Image-Edit-2511"
REVISION = "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9"
GPU = "A100-80GB"
PIP_DEPS = [
    "torch==2.9.1",
    "torchvision==0.24.1",       # needed by the Qwen2-VL processor
    "diffusers==0.37.1",         # >= 0.37.0: older versions ignore the model's zero_cond_t
    "transformers==4.57.3",
    "accelerate==1.12.0",
    "huggingface_hub==0.36.0",
    "hf_xet==1.2.0",
    "safetensors==0.7.0",
    "pillow==12.0.0",
]
SECRETS = []                     # public model
# Sampling settings from the official model card
SAMPLING = {
    "num_inference_steps": 40,
    "true_cfg_scale": 4.0,
    "guidance_scale": 1.0,
    "negative_prompt": " ",
    "num_images_per_prompt": 1,
}
SEED = 0
IMAGE_KEYS = ("frame_a", "frame_b", "rough")   # order = "Picture 1/2/3" in the prompt
# ---------------------------------------------------------------------------

WEIGHTS_VOLUME = f"{APP_NAME}-weights"
OUTPUT_VOLUME = f"{APP_NAME}-outputs"
MODELS_DIR = "/models"
LOCAL_MODEL_PATH = f"{MODELS_DIR}/model"
OUT_DIR = "/outputs"

app = modal.App(APP_NAME)
weights = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True)
outputs = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
progress = modal.Dict.from_name(f"{APP_NAME}-progress", create_if_missing=True)  # read by ui.py
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*PIP_DEPS)
    # fail the build (not a paid GPU run) if the pipeline cannot be imported
    .run_commands("python -c 'from diffusers import QwenImageEditPlusPipeline; print(\"pipeline import OK\")'")
)


@app.function(
    image=image,                 # same image as inference, so this run also builds it
    volumes={MODELS_DIR: weights},
    secrets=SECRETS,
    cpu=4,
    memory=8192,
    timeout=4 * 60 * 60,
)
def download():
    """One-time, CPU only: pulls the weights into the Volume and checks them."""
    from accelerate import init_empty_weights
    from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor

    snapshot_download(MODEL_ID, revision=REVISION, local_dir=LOCAL_MODEL_PATH)
    weights.commit()

    # CPU checks: every shard named by an index exists, processor and config load
    for folder, index in (
        ("transformer", "diffusion_pytorch_model.safetensors.index.json"),
        ("text_encoder", "model.safetensors.index.json"),
    ):
        with open(f"{LOCAL_MODEL_PATH}/{folder}/{index}") as f:
            for shard in set(json.load(f)["weight_map"].values()):
                assert os.path.exists(f"{LOCAL_MODEL_PATH}/{folder}/{shard}"), f"missing {folder}/{shard}"
    AutoProcessor.from_pretrained(f"{LOCAL_MODEL_PATH}/processor")
    with init_empty_weights():
        config = QwenImageTransformer2DModel.load_config(f"{LOCAL_MODEL_PATH}/transformer")
        transformer = QwenImageTransformer2DModel.from_config(config)
    assert transformer.config.zero_cond_t, "zero_cond_t not picked up; diffusers too old"
    print(f"{QwenImageEditPlusPipeline.__name__} imports; files and config OK")
    return f"weights saved to {WEIGHTS_VOLUME}:/model"


def _synthetic_inputs():
    """Three simple drawings (a moving circle) so smoke works without any files."""
    from PIL import Image, ImageDraw

    images = []
    for x, width in ((200, 8), (800, 8), (500, 2)):
        img = Image.new("RGB", (1024, 1024), "white")
        ImageDraw.Draw(img).ellipse((x - 120, 392, x + 120, 632), outline="black", width=width)
        images.append(img)
    return images


def _open_rgb(data: bytes):
    """PNG/JPEG bytes -> RGB, with transparency flattened onto white."""
    from PIL import Image

    img = Image.open(io.BytesIO(data)).convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")


@app.cls(
    image=image,
    gpu=GPU,
    memory=32768,
    volumes={MODELS_DIR: weights, OUT_DIR: outputs},
    secrets=SECRETS,
    timeout=30 * 60,             # max seconds for one job
    startup_timeout=20 * 60,     # loading ~58 GB from the Volume
    scaledown_window=60,
    max_containers=1,            # one GPU at a time
)
class Model:
    @modal.enter()
    def load(self):
        import torch
        from diffusers import QwenImageEditPlusPipeline

        started = time.time()
        print(f"container started on {torch.cuda.get_device_name()}; loading the model", flush=True)
        progress["_gpu"] = {"state": "loading", "since": started}
        weights.reload()
        self.pipeline = QwenImageEditPlusPipeline.from_pretrained(
            LOCAL_MODEL_PATH, torch_dtype=torch.bfloat16
        ).to("cuda")
        self.pipeline.set_progress_bar_config(disable=None)
        self.load_seconds = time.time() - started
        progress["_gpu"] = {"state": "ready", "load_seconds": self.load_seconds}
        print(f"model loaded in {self.load_seconds:.0f} s", flush=True)

    @modal.method()
    def infer(self, job_id: str, payload: dict) -> dict:
        """
        payload: {"prompt": str, "frame_a": bytes, "frame_b": bytes, "rough": bytes,
                  "seed": int?, "steps": int?}. All three images omitted = synthetic test.
        The output is about 1 megapixel with the aspect ratio of the rough frame.
        Returns {"path", "png", "seconds", "load_seconds", "peak_gpu_mib", "size"}.
        """
        import torch

        if any(payload.get(k) for k in IMAGE_KEYS):
            images = [_open_rgb(payload[k]) for k in IMAGE_KEYS]
        else:
            images = _synthetic_inputs()

        settings = dict(SAMPLING)
        if "steps" in payload:
            settings["num_inference_steps"] = payload["steps"]
        steps = settings["num_inference_steps"]

        def on_step(pipeline, step, timestep, tensors):
            progress[job_id] = {"step": step + 1, "of": steps}
            print(f"{job_id}: step {step + 1}/{steps}, {time.time() - started:.0f} s, "
                  f"GPU {torch.cuda.max_memory_reserved() / 2**30:.1f} GB", flush=True)
            return tensors

        progress[job_id] = {"step": 0, "of": steps}
        print(f"{job_id}: started, {steps} steps", flush=True)
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        with torch.inference_mode():
            result = self.pipeline(
                image=images,
                prompt=payload["prompt"],
                generator=torch.manual_seed(payload.get("seed", SEED)),
                callback_on_step_end=on_step,
                **settings,
            ).images[0]

        path = f"{OUT_DIR}/{job_id}.png"
        result.save(path)
        outputs.commit()
        png = io.BytesIO()
        result.save(png, format="PNG")
        stats = {
            "seconds": round(time.time() - started, 1),
            "load_seconds": round(self.load_seconds, 1),
            "peak_gpu_mib": torch.cuda.max_memory_reserved() // 2**20,
            "size": list(result.size),
        }
        print(f"{job_id}: {stats}", flush=True)
        return {"path": path, "png": png.getvalue(), **stats}


SMOKE_PROMPT = (
    "Picture 1 is the previous animation frame, Picture 2 is the next animation frame, Picture 3 is a rough "
    "sketch of the in-between pose. Redraw Picture 3 as a clean in-between frame: thin black outlines on a "
    "pure white background, exactly the line style of Pictures 1 and 2. No color, no shading. Keep the pose "
    "of Picture 3 and the character details of Pictures 1 and 2."
)


def _read_images(payload: dict, base_dir: str) -> dict:
    """Replace local image paths in a payload with the file contents."""
    out = dict(payload)
    for key in IMAGE_KEYS:
        with open(os.path.join(base_dir, payload[key]), "rb") as f:
            out[key] = f.read()
    return out


@app.local_entrypoint()
def smoke(frame_a: str = "", frame_b: str = "", rough: str = "", prompt: str = SMOKE_PROMPT):
    """One job. With no image paths, uses three synthetic drawings."""
    payload = {"prompt": prompt}
    if frame_a or frame_b or rough:
        if not (frame_a and frame_b and rough):
            raise SystemExit("give all of --frame-a, --frame-b and --rough, or none")
        payload = _read_images({**payload, "frame_a": frame_a, "frame_b": frame_b, "rough": rough}, ".")
    result = Model().infer.remote("smoke-test", payload)
    path = result["path"]
    name = os.path.basename(path)
    print(f"{result['seconds']} s, {result['peak_gpu_mib']} MiB")
    print(f"saved {OUTPUT_VOLUME}:/{name}  ->  modal volume get {OUTPUT_VOLUME} /{name} ./results/{name}")


@app.local_entrypoint()
def batch(jobs: str):
    """
    jobs.json: [{"id": "...", "payload": {"frame_a": "a.png", "frame_b": "b.png",
                 "rough": "r.png", "prompt": "..."}}]. Image paths are relative to jobs.json.
    Results land in the output Volume as <id>.png.
    """
    with open(jobs, encoding="utf-8") as f:
        items = json.load(f)
    base_dir = os.path.dirname(os.path.abspath(jobs))
    ids = [item["id"] for item in items]
    payloads = [_read_images(item["payload"], base_dir) for item in items]  # fails before any GPU starts
    Model().infer.spawn_map(ids, payloads)
    print(f"submitted {len(ids)} jobs to {APP_NAME}")
