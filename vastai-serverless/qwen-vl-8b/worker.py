"""Self-contained Qwen3-VL Vast.ai PyWorker.

This file owns model loading and inference. Vast.ai PyWorker supplies the
serverless HTTP endpoint, authentication, queueing, and workload metrics.
There is no separate vLLM HTTP server in this mode.
"""

import asyncio
import base64
import io
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

from vastai import BenchmarkConfig, HandlerConfig, LogActionConfig, Worker, WorkerConfig

LOGGER = logging.getLogger("qwen-worker")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen3-VL-8B-Instruct")
MODEL_LOG = Path(os.getenv("MODEL_LOG", "/tmp/qwen-vllm.log"))
MODEL_LOG.parent.mkdir(parents=True, exist_ok=True)

_model = None
_inference_lock = asyncio.Lock()


def _load_model() -> None:
    """Load Qwen once per GPU worker process."""
    global _model
    from vllm import LLM

    LOGGER.info("Loading %s", MODEL_NAME)
    _model = LLM(
        model=MODEL_NAME,
        dtype=os.getenv("VLLM_DTYPE", "bfloat16"),
        tensor_parallel_size=int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", "1")),
        max_model_len=int(os.getenv("VLLM_MAX_MODEL_LEN", "4096")),
        max_num_seqs=int(os.getenv("VLLM_MAX_NUM_SEQS", "4")),
        gpu_memory_utilization=float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.90")),
        limit_mm_per_prompt={"image": 1, "video": 0},
    )
    with MODEL_LOG.open("a", encoding="utf-8") as log_file:
        log_file.write("Application startup complete.\n")
    LOGGER.info("Model loaded: %s", MODEL_NAME)


def _data_url_to_image(data_url: str):
    from PIL import Image

    if "," not in data_url:
        raise ValueError("image_url must be a data URL")
    encoded = data_url.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")


def _normalize_messages(messages: list[dict]) -> list[dict]:
    """Convert OpenAI image URLs into vLLM's PIL-image chat format."""
    normalized: list[dict] = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            normalized.append({"role": message.get("role", "user"), "content": content})
            continue

        parts: list[dict] = []
        for item in content:
            if item.get("type") == "text":
                parts.append({"type": "text", "text": item.get("text", "")})
            elif item.get("type") == "image_url":
                url = item.get("image_url", {}).get("url", "")
                parts.append({"type": "image_pil", "image_pil": _data_url_to_image(url)})
            else:
                raise ValueError(f"Unsupported content item: {item.get('type')}")
        normalized.append({"role": message.get("role", "user"), "content": parts})

    return normalized


def _infer_sync(request: dict) -> dict:
    from vllm import SamplingParams

    if not isinstance(request, dict):
        raise ValueError("Request must be a JSON object")
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")

    normalized_messages = _normalize_messages(messages)
    params = SamplingParams(
        max_tokens=int(request.get("max_tokens", 256)),
        temperature=float(request.get("temperature", 0.7)),
        top_p=float(request.get("top_p", 0.9)),
    )
    result = _model.chat(normalized_messages, params, use_tqdm=False)[0]
    generated = result.outputs[0]
    prompt_tokens = len(result.prompt_token_ids or [])
    completion_tokens = len(generated.token_ids or [])
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": generated.text},
            "finish_reason": generated.finish_reason or "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


async def infer(**request: Any) -> dict:
    """PyWorker remote function invoked for each queued request."""
    async with _inference_lock:
        return await asyncio.to_thread(_infer_sync, request)


def request_parser(message: dict) -> dict:
    request = message.get("input", message)
    if not isinstance(request, dict):
        raise ValueError("input must be a JSON object")
    return request


def workload(request: dict) -> float:
    return max(1.0, float(request.get("max_tokens", 256)))


def benchmark_request() -> dict:
    return {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
        "max_tokens": 16,
        "temperature": 0.0,
    }


def main() -> None:
    _load_model()
    config = WorkerConfig(
        # Required by the PyWorker backend; remote_function performs inference
        # in this process, so no model HTTP server is contacted.
        model_server_url="http://127.0.0.1",
        model_server_port=18000,
        model_log_file=str(MODEL_LOG),
        handlers=[
            HandlerConfig(
                route="/v1/chat/completions",
                request_parser=request_parser,
                remote_function=infer,
                allow_parallel_requests=False,
                max_queue_time=60.0,
                workload_calculator=workload,
                benchmark_config=BenchmarkConfig(
                    generator=benchmark_request,
                    runs=2,
                    concurrency=1,
                    do_warmup=True,
                ),
            )
        ],
        log_action_config=LogActionConfig(
            on_load=["Application startup complete."],
            on_error=["Traceback (most recent call last):", "RuntimeError:", "CUDA out of memory"],
            on_info=["Loading", "Model loaded"],
        ),
        max_sessions=10,
    )
    Worker(config).run()


if __name__ == "__main__":
    main()
