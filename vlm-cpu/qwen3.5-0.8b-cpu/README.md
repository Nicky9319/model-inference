# Qwen3.5-0.8B on CPU (Docker Compose)

Runs `Qwen/Qwen3.5-0.8B` (quantised GGUF) with llama.cpp's OpenAI-compatible
server on CPU only. It serves text, image input and tool calling.

| Item | Value |
| --- | --- |
| Model | `unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M` (~530 MB) + `mmproj-BF16.gguf` (~207 MB) |
| Engine | `ghcr.io/ggml-org/llama.cpp:server-b13681` (CPU build) |
| Endpoint | `http://localhost:8081/v1/chat/completions` |
| Thinking | Off (`LLAMA_ARG_REASONING=off`) |

## Run

```bash
cd vlm-cpu/qwen3.5-0.8b-cpu
docker compose up -d --build     # first start downloads the model (~1 min)
docker compose logs -f           # wait for "listening on http://0.0.0.0:8080"
python3 test_api.py              # text, image and tool-call checks
```

Last verified result on this machine: 4/4 checks passed (health, text,
image, tool calling).

## Try a request

```bash
curl http://localhost:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":64}'
```

Image input uses the standard OpenAI format, with a base64 data URI:

```json
{"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64>"}}
```

Tool calling uses the standard `tools` parameter, and the response contains
`tool_calls`.

## Configuration

Settings live in `docker-compose.yml` and can be overridden from the shell:

```bash
QWEN_PORT=8090 docker compose up -d                 # different host port
QWEN_HF_REPO='unsloth/Qwen3.5-0.8B-GGUF:Q8_0' docker compose up -d   # higher-quality quant (~810 MB)
```

To enable thinking, set `LLAMA_ARG_REASONING: "on"` in the compose file.
Without it, the GGUF chat template turns thinking on by default, and short
answers can run out of tokens inside the reasoning block.

## Notes

- CPU only. The image has no GPU support and `LLAMA_ARG_N_GPU_LAYERS=0` is set.
- Weights are stored in the `qwen35_models` volume. Remove it with
  `docker compose down -v` to re-download.
- Vision quality at 0.8B is limited. Use `test_api.py --image your.jpg` with
  your own images before relying on it.
- Llama.cpp warns that Qwen-VL needs at least 1024 image tokens for grounding.
  Add `LLAMA_ARG_IMAGE_MIN_TOKENS: "1024"` if you need better grounding, at
  the cost of slower image processing on CPU.
- The server has no API key set. It listens on all interfaces inside the
  container, but the host port is published on all host interfaces too. For a
  shared machine, bind to `127.0.0.1:` in the `ports:` entry.
