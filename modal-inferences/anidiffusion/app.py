"""
AniDiffusion on Modal: a few joint-annotated frames of one character -> that character in new poses.
Upstream: https://github.com/jaclyngu/AniDiffusion (pinned below, no licence file). Their script runs unchanged.

Run from this folder, always with MODAL_ENVIRONMENT=paarth-rabbitlabs:
  modal run --detach app.py::download                  # CPU: build image, weights -> Volume
  modal run app.py::check                              # CPU: imports, weights and dataset are in place
  modal run app.py::finetune --steps 20                # GPU (costs money): short smoke test
  modal run --detach app.py::finetune                  # GPU: the full 2000 steps, then render
  modal run app.py::render                             # GPU: render again from the last fine-tune
  modal volume get anidiffusion-outputs /edina ./results
"""

import glob
import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "anidiffusion"
GPU = "L40S"  # 48 GB: the 512 px fine-tune ran out of memory on a 24 GB A10G
DRAW_GPU = "A10G"  # drawing alone peaks near 14 GB

REPO_URL = "https://github.com/jaclyngu/AniDiffusion"
REPO_COMMIT = "1d82274e1204687fd65c5f09036b65fa8f423172"
REPO_DIR = "/opt/anidiffusion"
# The authors' pretrained checkpoint (8.6 GB zip), linked from their README.
CHECKPOINT_DRIVE_ID = "1_QhnyOlQbhNF6W3Q8D4LmVK5klsHZZFg"
BASE_STEP = 30000  # the step their checkpoint was saved at
FULL_STEPS = 2000  # their per-character fine-tune

WEIGHTS_DIR = "/weights"
OUT_DIR = "/outputs"
PYTHON = "/opt/venv/bin/python"  # their environment
RESULTS = f"{REPO_DIR}/results/rndLayerOrder_512"  # where their script reads and writes

app = modal.App(APP_NAME)
weights = modal.Volume.from_name(f"{APP_NAME}-weights", create_if_missing=True)
outputs = modal.Volume.from_name(f"{APP_NAME}-outputs", create_if_missing=True)

# Modal needs Python 3.11+, their pins need 3.10, so their code gets its own venv.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "unzip", "libgl1", "libglib2.0-0")
    .pip_install("uv==0.9.*", "gdown==5.2.0", "huggingface_hub==0.34.4", "omegaconf==2.3.0")
    .run_commands(
        f"git clone {REPO_URL} {REPO_DIR} && cd {REPO_DIR} && git checkout -q {REPO_COMMIT}",
        f"UV_PYTHON_INSTALL_DIR=/opt/python uv venv --seed --python 3.10 /opt/venv",
        # Old packages (CLIP, mlflow) need pkg_resources, which new setuptools no longer ships.
        # av 11.0.0 has no Python 3.10 wheel and would need ffmpeg headers to compile.
        f"sed -i 's/^av==11.0.0/av==12.0.0/' {REPO_DIR}/requirements.txt",
        "echo 'setuptools<70' > /opt/build-constraints.txt",
        "/opt/venv/bin/pip install 'setuptools<70'",
        f"/opt/venv/bin/pip install --build-constraint /opt/build-constraints.txt -r {REPO_DIR}/requirements.txt",
        # Imported by their script but missing from requirements.txt. Never enabled here.
        "/opt/venv/bin/pip install wandb==0.16.6",
    )
    .add_local_file(Path(__file__).parent / "worker.py", "/root/worker.py")
)
# Our own characters (build.py). Inside a container this folder does not exist, so the loop is empty there.
for folder in sorted((Path(__file__).parent / "dataset").glob("*/info.json")):
    image = image.add_local_dir(folder.parent, f"{REPO_DIR}/dataset/{folder.parent.name}")


@app.function(image=image, volumes={WEIGHTS_DIR: weights}, cpu=4, memory=8192, timeout=60 * 60)
def download() -> None:
    """One-time, CPU only: base models from Hugging Face and the authors' checkpoint from Drive."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        "lambda/sd-image-variations-diffusers",  # their README says lambdalabs/, renamed since
        local_dir=f"{WEIGHTS_DIR}/pretrained/sd-image-variations-diffusers",
        allow_patterns=["unet/config.json", "unet/diffusion_pytorch_model.bin",
                        "image_encoder/config.json", "image_encoder/pytorch_model.bin"],
    )
    snapshot_download(
        "stabilityai/sd-vae-ft-mse",
        local_dir=f"{WEIGHTS_DIR}/pretrained/sd-vae-ft-mse",
        allow_patterns=["config.json", "diffusion_pytorch_model.bin"],
    )
    if not glob.glob(f"{WEIGHTS_DIR}/**/checkpoint-{BASE_STEP}", recursive=True):
        archive = "/tmp/checkpoint.zip"
        subprocess.run(["gdown", CHECKPOINT_DRIVE_ID, "-O", archive], check=True)
        print("zip size:", os.path.getsize(archive), "bytes", flush=True)
        subprocess.run(["unzip", "-q", "-o", archive, "-d", f"{WEIGHTS_DIR}/checkpoint"], check=True)
    for path in sorted(glob.glob(f"{WEIGHTS_DIR}/**/*", recursive=True)):
        if os.path.isfile(path):
            print(path, os.path.getsize(path))
    weights.commit()


def link(character: str) -> None:
    """Point the relative paths their script expects at the two Volumes."""
    found = glob.glob(f"{WEIGHTS_DIR}/**/checkpoint-{BASE_STEP}", recursive=True)
    if not found:
        raise RuntimeError("no weights yet: run `modal run app.py::download` first")
    os.makedirs(f"{RESULTS}/stage1", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/{character}", exist_ok=True)
    for source, target in [
        (f"{WEIGHTS_DIR}/pretrained", f"{REPO_DIR}/pretrained_weights"),
        (found[0], f"{RESULTS}/stage1/checkpoint-{BASE_STEP}"),
        (f"{OUT_DIR}/{character}", f"{RESULTS}/finetune_{character}"),
    ]:
        if not os.path.islink(target):
            os.symlink(source, target)
    write_config(character)


def write_config(character: str) -> None:
    """Our characters get a copy of their edina config, pointed at our dataset and joints."""
    import json

    from omegaconf import OmegaConf

    info = f"{REPO_DIR}/dataset/{character}/info.json"
    if not os.path.exists(info):  # their own characters ship a config
        return
    with open(info) as handle:
        order = json.load(handle)["order"]
    with open(f"{REPO_DIR}/dataset/{character}/train.json") as handle:
        count = len(json.load(handle)["anno"])
    config = OmegaConf.load(f"{REPO_DIR}/{config_path('edina')}")
    for split, data in (("train", config.train_data), ("test", config.validation_data)):
        data.params.json_path = f"./dataset/{character}/{split}.json"
        data.params.target_joints = order
    config.train_data.params.mod = count  # how many training frames the sampler cycles through
    config.save_name = f"finetune_{character}"
    OmegaConf.save(config, f"{REPO_DIR}/{config_path(character)}")


def config_path(character: str) -> str:
    return f"configs/sample_finetune/stage1_diverseTopo_rndLayerOrder_json_{character}.yaml"


def run_script(config: str, mode: str) -> dict:
    """Runs their train_stage_1_diverseTopo.py at 512 px and tracks GPU memory."""
    cmd = [PYTHON, "-u", "train_stage_1_diverseTopo.py", "--config", config, "--mode", mode, "--res_512"]
    started, peak_mib, polled, tail = time.time(), 0, 0.0, []
    run = subprocess.Popen(cmd, cwd=REPO_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace")
    for line in run.stdout:  # text mode also splits on "\r", which is how tqdm redraws its bar
        if time.time() - polled > 5:
            polled = time.time()
            used = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
            peak_mib = max(peak_mib, int(used.split()[0]))
        line = line.strip()
        if not line or line.startswith("max mem after first"):  # printed on every step
            continue
        if "%|" in line and not line.startswith("Steps"):
            continue
        if line.startswith("Steps") and int(time.time()) % 20:
            continue
        print(line, flush=True)
        tail = (tail + [line])[-20:]
    if run.wait():
        raise RuntimeError("train_stage_1_diverseTopo.py failed:\n" + "\n".join(tail))
    return {"seconds": round(time.time() - started), "peak_gpu_mib": peak_mib}


SKELETONS = """
import contextlib, io, os, sys
sys.path.insert(0, os.getcwd())
from omegaconf import OmegaConf
from train_stage_1_diverseTopo import instantiate_from_config

config = OmegaConf.load(sys.argv[1])
for data in (config.train_data, config.validation_data):
    params = OmegaConf.to_container(data.params)
    params.update(sample_size=512, rotate_translate_prob=0.0)
    with contextlib.redirect_stdout(io.StringIO()):  # their class prints every joint
        dataset = instantiate_from_config({"target": data.target, "params": params})
        count = len(dataset.data)
        lit = [int((dataset[i]["tgt_pose"].sum(0) > 0).sum()) for i in range(count)]
    print(f"skeletons drawn: {count}, lit pixels {min(lit)} to {max(lit)}")
"""


@app.function(image=image, volumes={WEIGHTS_DIR: weights}, cpu=2, timeout=10 * 60)
def check(character: str = "edina") -> None:
    """CPU: imports work, weights are present, and every frame named in the dataset exists."""
    import json

    link(character)
    subprocess.run([PYTHON, "train_stage_1_diverseTopo.py", "--help"], cwd=REPO_DIR, check=True)
    subprocess.run([PYTHON, "-c", "import bitsandbytes, xformers"], check=True)

    for split in ("train", "test"):
        with open(f"{REPO_DIR}/dataset/{character}/{split}.json") as handle:
            frames = json.load(handle)["anno"]
        paths = [p.replace("/Users/zeqi_school/Downloads/", "./dataset/") for p in frames]
        missing = [p for p in paths if not os.path.exists(f"{REPO_DIR}/{p}")]
        print(f"{split}: {len(paths)} frames, {len(missing)} missing {missing[:3]}")

    # Draw every skeleton with their dataset class, so a pose it cannot handle fails here and not on a GPU.
    subprocess.run([PYTHON, "-c", SKELETONS, config_path(character)], cwd=REPO_DIR, check=True)


@app.function(image=image, gpu=GPU, volumes={WEIGHTS_DIR: weights, OUT_DIR: outputs},
              timeout=4 * 60 * 60, max_containers=1)
def train(character: str, steps: int, then_render: bool) -> dict:
    from omegaconf import OmegaConf

    link(character)
    config = OmegaConf.load(f"{REPO_DIR}/{config_path(character)}")
    config.solver.max_train_steps = BASE_STEP + steps
    config.checkpointing_steps = steps  # save once, at the end
    config.save_name = f"finetune_{character}"
    if steps < FULL_STEPS:
        config.val.validation_steps = FULL_STEPS * 100  # no validation images in a smoke run
    # Their script switches behaviour on the word "train" in the config path, so keep it out of this one.
    patched = f"/tmp/{character}.yaml"
    OmegaConf.save(config, patched)
    result = {"finetune": run_script(patched, "train"), "steps": steps}
    outputs.commit()
    print(result["finetune"], flush=True)
    if then_render:
        result["render"] = run_script(patched, "val")
        outputs.commit()
    return result


@app.function(image=image, gpu=GPU, volumes={WEIGHTS_DIR: weights, OUT_DIR: outputs},
              timeout=60 * 60, max_containers=1, scaledown_window=60)
def infer(character: str) -> dict:
    link(character)
    result = run_script(config_path(character), "val")
    outputs.commit()
    return result


@app.function(image=image, volumes={WEIGHTS_DIR: weights}, cpu=2, timeout=10 * 60)
def poses(character: str = "edina") -> dict:
    """For the page: the skeleton's connections and every real pose with its frame, to start dragging from."""
    import base64
    import json

    with open(f"{REPO_DIR}/dataset/{character}/test.json") as handle:
        data = json.load(handle)
    frames = []
    for path, joints in data["anno"].items():
        local = path.replace("/Users/zeqi_school/Downloads/", f"{REPO_DIR}/dataset/")
        with open(os.path.join(REPO_DIR, local), "rb") as picture:  # our paths are relative
            frames.append({
                "name": os.path.basename(path).split("_delay")[0],
                "joints": {k: v for k, v in joints.items() if k.isdigit()},
                "image": base64.b64encode(picture.read()).decode(),
            })
    info = f"{REPO_DIR}/dataset/{character}/info.json"
    extra = {}
    if os.path.exists(info):
        with open(info) as handle:
            extra = json.load(handle)
    return {"connection": data["connection"], "frames": sorted(frames, key=lambda f: f["name"]),
            "colours": extra.get("colours"), "size": extra.get("size", 512 if extra else 640)}


@app.function(image=image, volumes={OUT_DIR: outputs}, cpu=1, timeout=5 * 60)
def characters() -> list:
    """Every character that has a fine-tuned checkpoint and a dataset: what the page can offer."""
    return sorted(
        name for name in os.listdir(OUT_DIR)
        if glob.glob(f"{OUT_DIR}/{name}/checkpoint-*") and os.path.isdir(f"{REPO_DIR}/dataset/{name}")
    )


@app.cls(image=image, gpu=DRAW_GPU, volumes={WEIGHTS_DIR: weights, OUT_DIR: outputs},
         timeout=20 * 60, max_containers=1, scaledown_window=180)
class Drawer:
    """Keeps one character's model loaded and draws the poses the page sends."""

    character: str = modal.parameter(default="edina")

    @modal.enter()
    def load(self):
        outputs.reload()
        link(self.character)
        print(f"loading the models for {self.character}", flush=True)
        self.process = subprocess.Popen([PYTHON, "-u", "/root/worker.py", self.character], cwd=REPO_DIR,
                                        text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.ready = self.read()
        print(f"loaded step {self.ready['step']} in {self.ready['load_seconds']} s", flush=True)

    def read(self) -> dict:
        import json

        for line in self.process.stdout:
            if line.startswith("@@"):
                return json.loads(line[2:])
            if "__getitem__" in line or "Error" in line:  # their code prints every joint
                print(line, end="", flush=True)
        raise RuntimeError(f"the model process exited with code {self.process.wait()}, see the container log")

    @modal.method()
    def draw(self, joints: dict) -> dict:
        import json

        print(f"drawing {self.character}", flush=True)
        self.process.stdin.write(json.dumps({"joints": joints}) + "\n")
        self.process.stdin.flush()
        result = self.read()
        if "error" in result:
            print(f"failed: {result['error']}", flush=True)
            raise RuntimeError(result["error"])
        print(f"drew the pose in {result['seconds']} s", flush=True)
        return {**result, **self.ready, "hardware": DRAW_GPU}


@app.local_entrypoint()
def draw(frame: int = 4, character: str = "edina"):
    """Draw one real pose through the page's route and save it, to compare with the full render."""
    import base64

    data = poses.remote(character)
    result = Drawer(character=character).draw.remote(data["frames"][frame]["joints"])
    os.makedirs("results", exist_ok=True)
    for key in ("image", "skeleton"):
        Path(f"results/draw-{key}.png").write_bytes(base64.b64decode(result.pop(key)))
    print(result)


@app.local_entrypoint()
def finetune(character: str = "edina", steps: int = FULL_STEPS, render_after: bool = True):
    print(train.remote(character, steps, render_after))


@app.local_entrypoint()
def render(character: str = "edina"):
    print(infer.remote(character))
