"""Local text and image client for a Vast.ai OpenAI-compatible endpoint."""

import argparse
import asyncio
import base64
import json
import logging
import mimetypes
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from vastai import Serverless

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env")

API_KEY = os.getenv("VAST_API_KEY")
ENDPOINT_NAME = os.getenv("VAST_ENDPOINT_NAME", "qwen-vl-8b")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen3-VL-8B-Instruct")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def image_data_url(path: Path) -> str:
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def build_payload(prompt: str, image: Path | None, max_tokens: int) -> dict:
    content: list[dict] = []
    if image:
        content.append({"type": "image_url", "image_url": {"url": image_data_url(image)}})
    content.append({"type": "text", "text": prompt})
    return {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
    }


async def request(payload: dict, timeout: float) -> dict:
    if not API_KEY:
        raise RuntimeError("VAST_API_KEY is missing. Add it to the repository .env file.")
    client = Serverless(api_key=API_KEY, default_request_timeout=timeout)
    try:
        endpoint = await client.get_endpoint(ENDPOINT_NAME)
        pending = endpoint.request(
            "/v1/chat/completions",
            {"input": payload},
            cost=payload.get("max_tokens", 256),
            timeout=timeout,
        )
        response = await asyncio.wait_for(pending, timeout=timeout)
        response = response.get("response", response)
        return response.get("result", response)
    finally:
        await client.close()


def parse_response(response: dict, latency: float) -> dict:
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    output = message.get("content", choice.get("text", ""))
    return {
        "model": response.get("model", MODEL_NAME),
        "output": output,
        "usage": response.get("usage", {}),
        "latency_seconds": round(latency, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen3-VL through Vast.ai Serverless.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    if args.image and not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")

    payload = build_payload(args.prompt, args.image, args.max_tokens)
    started = time.perf_counter()
    try:
        response = asyncio.run(request(payload, args.timeout))
    except Exception as exc:
        logger.error("Inference request failed: %s", exc)
        raise SystemExit(1) from exc
    print(json.dumps(parse_response(response, time.perf_counter() - started), indent=2))


if __name__ == "__main__":
    main()
