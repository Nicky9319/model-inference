# Gemma 4 E2B on CPU (Docker Compose)

Runs `google/gemma-4-E2B-it` (quantised GGUF) with llama.cpp's
OpenAI-compatible server on CPU only. It serves text, image input and tool
calling. Thinking is off.

| Item | Value |
| --- | --- |
| Model | `ggml-org/gemma-4-E2B-it-GGUF:Q4_0` (~2.8 GB) + vision projector (~0.5–1 GB, auto-fetched) |
| Engine | `ghcr.io/ggml-org/llama.cpp:server-b13681` (CPU build) |
| Endpoint | `http://localhost:8083/v1/chat/completions` |
| Licence | Apache 2.0 (per the model card) |

## Run

```bash
cd vlm-cpu/gemma-4-e2b-cpu
docker compose up -d --build     # first start downloads ~3.5 GB; allow 20+ minutes
docker compose logs -f           # wait for "listening on http://0.0.0.0:8080"
python3 test_api.py              # text, image and tool-call checks
```

Health returns HTTP 503 while the model is still loading. That is expected.
Wait for 200 before testing.

Last verified result on this machine: 4/4 checks passed (health, text,
image, tool calling).

## Try a request

```bash
curl http://localhost:8083/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":64}'
```

## Configuration

```bash
GEMMA_PORT=8090 docker compose up -d                                 # different host port
GEMMA_HF_REPO='ggml-org/gemma-4-E2B-it-GGUF:Q8_0' docker compose up -d   # higher-quality quant (~5 GB)
```

Q4_K_M is not published in the ggml-org repo, so the smallest option here is
Q4_0.

To enable thinking, set `LLAMA_ARG_REASONING: "on"` in the compose file. Gemma 4
puts reasoning in `<|channel>thought` blocks, and llama.cpp separates them
from the answer.

## Notes

- CPU only. `LLAMA_ARG_N_GPU_LAYERS=0` is set.
- Audio input is part of the model card, but this image only exercises text
  and image input. Audio is not tested here.
- Weights are stored in the `gemma4_models` volume. Remove it with
  `docker compose down -v` to re-download.
- Sampling follows the model card: temperature 1.0, top-p 0.95, top-k 64.
