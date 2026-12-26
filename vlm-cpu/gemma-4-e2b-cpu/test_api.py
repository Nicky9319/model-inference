#!/usr/bin/env python3
"""Smoke test for a llama-server (OpenAI-compatible) endpoint.

Checks: health, plain chat, image input, and tool calling.
Standard library only, so it runs on the host without installing anything.

Usage:
    python3 test_api.py                      # uses BASE_URL or http://localhost:8081
    python3 test_api.py --image photo.jpg    # use your own image instead of the generated one
"""

import argparse
import base64
import json
import os
import struct
import sys
import urllib.error
import urllib.request
import zlib

DEFAULT_BASE_URL = os.environ.get("BASE_URL", "http://localhost:8083")


def make_png(width: int, height: int, rgb: tuple) -> bytes:
    """Return a solid-colour PNG, so the image check needs no extra packages."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def post_json(url: str, payload: dict, timeout: int = 600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check(name: str, fn) -> bool:
    try:
        ok, detail = fn()
    except Exception as exc:  # report the failure, keep going with the other checks
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--image", help="path to an image to send (default: generated red square)")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    if args.image:
        with open(args.image, "rb") as fh:
            image_bytes = fh.read()
        mime = "image/png" if args.image.lower().endswith(".png") else "image/jpeg"
        expected = None
    else:
        image_bytes = make_png(64, 64, (220, 20, 20))
        mime = "image/png"
        expected = "red"
    image_url = f"data:{mime};base64," + base64.b64encode(image_bytes).decode("ascii")

    results = []

    def health():
        with urllib.request.urlopen(f"{base}/health", timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body.get("status") == "ok", json.dumps(body)

    def chat_text():
        out = post_json(
            f"{base}/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Reply with the word: pong"}],
                "max_tokens": 64,
                "temperature": 0,
            },
        )
        text = out["choices"][0]["message"].get("content") or ""
        return "pong" in text.lower(), repr(text[:200])

    def chat_image():
        out = post_json(
            f"{base}/v1/chat/completions",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": "What is the main colour of this image? Answer in one word."},
                        ],
                    }
                ],
                "max_tokens": 64,
                "temperature": 0,
            },
        )
        text = (out["choices"][0]["message"].get("content") or "").strip()
        if expected:
            return expected in text.lower(), repr(text[:200])
        return bool(text), repr(text[:200])

    def tool_call():
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string", "description": "City name"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        out = post_json(
            f"{base}/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "What is the weather in Paris right now?"}],
                "tools": tools,
                "max_tokens": 256,
                "temperature": 0,
            },
        )
        msg = out["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        if not calls:
            return False, f"no tool_calls; content={msg.get('content')!r}"
        fn = calls[0]["function"]
        args = json.loads(fn.get("arguments") or "{}")
        ok = fn.get("name") == "get_weather" and "paris" in json.dumps(args).lower()
        return ok, f"{fn.get('name')}({fn.get('arguments')})"

    print(f"Testing {base}")
    results.append(check("health", health))
    results.append(check("text chat", chat_text))
    results.append(check("image input", chat_image))
    results.append(check("tool calling", tool_call))

    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
