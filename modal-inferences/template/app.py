"""
Modal inference template. Copy this folder to modal-inferences/<model-name>/app.py,
fill in every TODO, then follow ../SOP.md.

Run all commands from the folder that contains app.py:
  modal run app.py::download                      # one time: weights -> Volume (runs in Modal's cloud)
  modal run app.py::smoke                         # one job, to check the model loads and answers
  modal run --detach app.py::batch --jobs jobs.json   # many jobs; safe to close laptop
"""

import json

import modal

# ---------------------------------------------------------------------------
# TODO 1: the only block that changes per model
# ---------------------------------------------------------------------------
APP_NAME = "TODO-model-name-inference"       # unique per model, e.g. "qwen3-vl-8b-inference"
MODEL_ID = "TODO/org-model-id"               # Hugging Face repo id
GPU = "A100"                                 # "L4"/"T4" for small models, "A100"/"H100" for big ones
PIP_DEPS = [                                 # TODO: the packages this model's code needs
    "torch",
    "transformers",
    "accelerate",
    "huggingface_hub",
]
SECRETS = []                                 # gated model? e.g. [modal.Secret.from_name("hf-token")]
# ---------------------------------------------------------------------------

WEIGHTS_VOLUME = f"{APP_NAME}-weights"       # one volume per model, so models never mix
OUTPUT_VOLUME = f"{APP_NAME}-outputs"
MODELS_DIR = "/models"
LOCAL_MODEL_PATH = f"{MODELS_DIR}/model"
OUT_DIR = "/outputs"

app = modal.App(APP_NAME)
weights = modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True)
outputs = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install(*PIP_DEPS)


@app.function(
    image=image,
    volumes={MODELS_DIR: weights},
    secrets=SECRETS,
    timeout=60 * 60,
)
def download():
    """One-time: runs in Modal's cloud, pulls weights from Hugging Face into the Volume."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_ID, local_dir=LOCAL_MODEL_PATH)
    weights.commit()  # persist the files so later containers can see them
    return f"weights saved to {WEIGHTS_VOLUME}:{LOCAL_MODEL_PATH}"


@app.cls(
    image=image,
    gpu=GPU,
    volumes={MODELS_DIR: weights, OUT_DIR: outputs},
    secrets=SECRETS,
    timeout=60 * 60,          # max seconds for one call
    scaledown_window=60,      # idle seconds before the container stops (stops billing)
)
class Model:
    @modal.enter()
    def load(self):
        """Runs once per container start, not once per job."""
        weights.reload()  # make sure files committed by download() are visible
        # TODO 2: load the model from LOCAL_MODEL_PATH onto the GPU, e.g.
        # from transformers import AutoModelForCausalLM, AutoTokenizer
        # self.tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
        # self.model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL_PATH, device_map="cuda")
        self.model = None

    @modal.method()
    def infer(self, job_id: str, payload: dict) -> str:
        """Runs one job and writes its result to the output Volume."""
        # TODO 3: your inference code. payload is whatever dict is in jobs.json.
        output = {"echo": payload}  # placeholder

        path = f"{OUT_DIR}/{job_id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"job_id": job_id, "output": output}, f, ensure_ascii=False)
        outputs.commit()  # make the result visible outside this container
        return path


@app.local_entrypoint()
def smoke():
    """One job, printed to the terminal. Use this to check the setup before a batch."""
    print(Model().infer.remote("smoke-test", {"prompt": "hello"}))


@app.local_entrypoint()
def batch(jobs: str):
    """
    jobs.json format: a list of {"id": "...", "payload": {...}}.
    Results land in the output Volume as <id>.json; fetch them with `modal volume get`.
    """
    with open(jobs, encoding="utf-8") as f:
        items = json.load(f)
    ids = [item["id"] for item in items]
    payloads = [item["payload"] for item in items]
    Model().infer.spawn_map(ids, payloads)
    print(f"submitted {len(ids)} jobs to {APP_NAME}")
