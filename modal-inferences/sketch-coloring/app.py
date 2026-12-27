"""
Sketch colouring test on Modal: FLUX.2 klein 4B against anime SD 1.5 + lineart-anime ControlNet.

  export MODAL_ENVIRONMENT=paarth-rabbitlabs
  python3 prep.py                      # sketches -> inputs/
  modal run app.py::download           # one time, CPU: anime weights -> Volume
  modal run app.py                     # every sketch x prompt on both models -> results/
  modal run app.py --only anime        # or --only flux
"""

import io
import json
import time
from pathlib import Path

import modal

APP_NAME = "sketch-coloring"
HERE = Path(__file__).parent

# FLUX weights are the ones ../flux2-klein-4b already downloaded.
FLUX_PATH = "/flux/model"
ANIME_ID, ANIME_REV = "gsdf/Counterfeit-V2.5", "93c5412baf37cbfa23a3278f7b33b0328db581fb"  # CreativeML OpenRAIL-M
NET_ID = "lllyasviel/control_v11p_sd15s2_lineart_anime"                                   # OpenRAIL
NET_REV = "9c03a1c4f055643faa78f5b6869189642b5b8f66"

app = modal.App(APP_NAME)
flux_weights = modal.Volume.from_name("flux2-klein-4b-weights")
anime_weights = modal.Volume.from_name(f"{APP_NAME}-weights", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.8.0", "diffusers==0.43.0", "transformers==5.27.1", "accelerate==1.16.0",
    "huggingface_hub==2.8.0", "hf_xet==1.8.2", "safetensors==0.8.0", "pillow==13.0.0",
)

# name: (what is in it, colours to ask for)
SKETCHES = {
    "front": ("a young man with spiky hair, open jacket, sash, shorts and sandals, a straw hat on his back",
              "black hair, red jacket, yellow sash, blue shorts with white cuffs, straw hat with a red band, "
              "light skin, plain white background"),
    "side": ("a young man seen from the side, spiky hair, jacket, sash, shorts and sandals, a straw hat on his back",
             "black hair, red jacket, yellow sash, blue shorts with white cuffs, straw hat with a red band, "
             "light skin, plain white background"),
    "boy": ("an angry boy pointing a finger, t-shirt, trousers and sneakers",
            "brown hair, green t-shirt, blue jeans, red and white sneakers, light skin, plain white background"),
    "manga": ("a laughing young man in a straw hat holding up meat on a bone, open shirt, rolled trousers, sandals",
              "black hair, red shirt, yellow sash, blue jeans with white cuffs, straw hat with a red band, "
              "light skin, plain white background"),
}


def jobs():
    """(sketch, variant, seed)"""
    return [(n, v, s) for n in SKETCHES for v, s in (("plain", 0), ("plain", 1), ("named", 0))]


def _png(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


@app.function(image=image, volumes={"/weights": anime_weights}, timeout=60 * 60)
def download():
    from huggingface_hub import snapshot_download

    snapshot_download(ANIME_ID, revision=ANIME_REV, local_dir="/weights/anime", allow_patterns=[
        "model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/config.json",
        "text_encoder/model.safetensors", "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors"])
    snapshot_download(NET_ID, revision=NET_REV, local_dir="/weights/controlnet",
                      allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"])
    anime_weights.commit()


@app.function(image=image, gpu="L40S", volumes={"/flux": flux_weights}, timeout=60 * 30)
def flux(sketches: dict) -> list:
    import torch
    from diffusers import Flux2KleinPipeline
    from PIL import Image

    pipe = Flux2KleinPipeline.from_pretrained(FLUX_PATH, torch_dtype=torch.bfloat16, local_files_only=True).to("cuda")
    out = []
    for name, variant, seed in jobs():
        img = Image.open(io.BytesIO(sketches[name])).convert("RGB")
        prompt = ("Color this line drawing in anime style with flat colors and simple cel shading. "
                  "Keep every line, the pose and the framing exactly as they are. Keep the background white.")
        if variant == "named":
            prompt += f" Colors: {SKETCHES[name][1]}."
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        result = pipe(image=[img], prompt=prompt, width=img.width, height=img.height, num_inference_steps=4,
                      guidance_scale=1.0, generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        out.append({"model": "flux", "name": name, "variant": variant, "seed": seed, "prompt": prompt,
                    "seconds": round(time.time() - start, 2),
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20, "png": _png(result)})
        print(name, variant, seed, out[-1]["seconds"], flush=True)
    return out


@app.function(image=image, gpu="L4", volumes={"/weights": anime_weights}, timeout=60 * 30)
def anime(sketches: dict) -> list:
    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler
    from PIL import Image, ImageOps

    net = ControlNetModel.from_pretrained("/weights/controlnet", torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "/weights/anime", controlnet=net, torch_dtype=torch.float16, safety_checker=None,
        requires_safety_checker=False).to("cuda")
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    out = []
    for name, variant, seed in jobs():
        img = Image.open(io.BytesIO(sketches[name])).convert("RGB")
        scale = 768 / max(img.size)
        width, height = (round(side * scale) // 8 * 8 for side in img.size)
        control = ImageOps.invert(img.resize((width, height), Image.LANCZOS))   # this ControlNet reads white lines on black
        prompt = f"masterpiece, best quality, anime, flat color, cel shading, {SKETCHES[name][0]}, white background"
        if variant == "named":
            prompt += f", {SKETCHES[name][1]}"
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        result = pipe(prompt, image=control, width=width, height=height, num_inference_steps=25,
                      guidance_scale=7.0, controlnet_conditioning_scale=1.0,
                      negative_prompt="lowres, bad anatomy, worst quality, low quality, monochrome, greyscale, "
                                      "detailed background",
                      generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        out.append({"model": "anime", "name": name, "variant": variant, "seed": seed, "prompt": prompt,
                    "seconds": round(time.time() - start, 2),
                    "peak_mib": torch.cuda.max_memory_allocated() // 2**20, "png": _png(result)})
        print(name, variant, seed, out[-1]["seconds"], flush=True)
    return out


@app.local_entrypoint()
def main(only: str = ""):
    sketches = {n: (HERE / "inputs" / f"{n}.png").read_bytes() for n in SKETCHES}
    models = {"flux": flux, "anime": anime}
    calls = {k: f.spawn(sketches) for k, f in models.items() if only in ("", k)}
    for model, call in calls.items():
        results = call.get()
        for r in results:
            (HERE / "results" / f"{model}_{r['name']}_{r['variant']}_{r['seed']}.png").write_bytes(r.pop("png"))
        (HERE / "results" / f"{model}.json").write_text(json.dumps(results, indent=1))
        print(f"{model}: {len(results)} images in results/")
