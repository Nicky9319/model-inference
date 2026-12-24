"""Load the MotifForge GGUF model with llama-cpp-python and generate SVG text.

No Ollama is involved. The prompt template, system prompt and sampling settings
are the ones from the model repo's Modelfile (maaz-319/motifforge-qwen3-1.7b):
Qwen3 chat format with the thinking block left empty, temperature 0 by default,
repeat penalty 1.1 over the last 64 tokens.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = os.getenv("MODEL_REPO", "maaz-319/motifforge-qwen3-1.7b")
FILENAME = os.getenv("MODEL_FILE", "motifforge-q4_k_m.gguf")
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
N_CTX = int(os.getenv("N_CTX", "4096"))
N_THREADS = int(os.getenv("N_THREADS", str(os.cpu_count() or 4)))
# 0 = CPU only (the model was tested on CPU). Raise it only if llama-cpp was built with GPU support.
N_GPU_LAYERS = int(os.getenv("N_GPU_LAYERS", "0"))

SYSTEM_PROMPT = (
    "You are MotifForge, a vector graphic designer for apparel prints, logos and simple icons. "
    "Given a short description, reply with one complete SVG document and nothing else. "
    "Start with <svg and end with </svg>, include a viewBox, and use only self-contained shapes, "
    "paths, colors and simple gradients. Never use markdown fences, scripts, external images, "
    "web fonts, text elements or links. Keep the drawing centered, clean and editable, with as "
    "few elements as needed."
)
STOP = ["<|im_end|>", "<|im_start|>"]
REPEAT_PENALTY = 1.1

_llm = None
_lock = threading.Lock()  # llama.cpp contexts are not safe for concurrent calls


def build_prompt(brief: str) -> str:
    """Qwen3 non-thinking chat format, exactly as in the model's Modelfile TEMPLATE."""
    return (
        "<|im_start|>system\n"
        f"{SYSTEM_PROMPT}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{brief}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n"
    )


def ensure_model_file() -> Path:
    """Download the GGUF from Hugging Face on first start; reuse it afterwards."""
    path = MODEL_DIR / FILENAME
    if path.exists():
        return path
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO_ID}/{FILENAME} into {MODEL_DIR} ...", flush=True)
    return Path(hf_hub_download(repo_id=REPO_ID, filename=FILENAME, local_dir=MODEL_DIR))


def load():
    """Load the model once per process and return it."""
    global _llm
    if _llm is None:
        from llama_cpp import Llama

        path = ensure_model_file()
        print(f"Loading {path} (threads={N_THREADS}, ctx={N_CTX}) ...", flush=True)
        _llm = Llama(
            model_path=str(path),
            n_ctx=N_CTX,
            n_threads=N_THREADS,
            n_gpu_layers=N_GPU_LAYERS,
            verbose=False,
        )
        print("Model ready.", flush=True)
    return _llm


def generate(brief: str, max_tokens: int = 1800, temperature: float = 0.0) -> tuple[str, str]:
    """Return (raw model text, finish_reason) for one text-to-SVG brief."""
    llm = load()
    with _lock:
        out = llm.create_completion(
            prompt=build_prompt(brief),
            max_tokens=max_tokens,
            temperature=temperature,
            repeat_penalty=REPEAT_PENALTY,
            stop=STOP,
        )
    choice = out["choices"][0]
    return choice["text"], choice.get("finish_reason") or ""
