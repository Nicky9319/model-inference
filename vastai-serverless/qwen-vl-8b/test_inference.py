"""Smoke-test the already-running Qwen PyWorker inside the container.

For local Docker testing, start the container with UNSECURED=true. This sends
the same worker request shape used by Vast.ai, but with dummy auth metadata.
"""

import argparse
import base64
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the running Qwen PyWorker.")
    parser.add_argument("--prompt", default="Reply with exactly: Qwen inference is working.")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--url", default=None)
    args = parser.parse_args()

    if args.image and not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")

    if args.image:
        content = [
            {"type": "image_url", "image_url": {"url": image_data_url(args.image)}},
            {"type": "text", "text": args.prompt},
        ]
    else:
        content = args.prompt

    payload = {
        "auth_data": {
            "cost": "1",
            "endpoint": "local-test",
            "reqnum": 1,
            "request_idx": 1,
            "signature": "local-test",
            "url": "local-test",
        },
        "payload": {
            "input": {
                "model": os.getenv("MODEL_NAME", "Qwen/Qwen3-VL-8B-Instruct"),
                "messages": [{"role": "user", "content": content}],
                "max_tokens": args.max_tokens,
            }
        },
    }
    url = args.url or f"http://127.0.0.1:{os.getenv('WORKER_PORT', '18000')}/v1/chat/completions"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        print(f"Worker returned HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Could not reach worker at {url}: {exc}", file=sys.stderr)
        return 1

    result = body.get("result", body)
    print(json.dumps(result, indent=2))
    return 0 if result.get("choices") else 1


if __name__ == "__main__":
    raise SystemExit(main())
