# LFM2.5-VL-1.6B on CPU (Docker Compose)

Runs `LiquidAI/LFM2.5-VL-1.6B` (quantised GGUF) with llama.cpp's
OpenAI-compatible server on CPU only. It serves text, image input and tool
calling. This model has no thinking mode.

| Item | Value |
| --- | --- |
| Model | `LiquidAI/LFM2.5-VL-1.6B-GGUF:Q4_K_M` (~730 MB) + `mmproj-LFM2.5-VL-1.6b-Q8_0.gguf` (~580 MB) |
| Engine | `ghcr.io/ggml-org/llama.cpp:server-b13681` (CPU build) |
| Endpoint | `http://localhost:8084/v1/chat/completions` |
| Licence | LFM Open License v1.0 (see the model card) |

## Run

```bash
cd vlm-cpu/lfm2.5-vl-1.6b-cpu
docker compose up -d --build     # first start downloads ~1.3 GB
docker compose logs -f           # wait for "listening on http://0.0.0.0:8080"
python3 test_api.py              # text, image and tool-call checks
```

Last verified result on this machine: 4/4 checks passed (health, text,
image, tool calling). The image was answered "Red." and the tool call was
`get_weather({"city":"Paris"})`.

## Try a request

```bash
curl http://localhost:8084/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":64}'
```

## Configuration

```bash
LFM_PORT=8090 docker compose up -d                                        # different host port
LFM_HF_REPO='LiquidAI/LFM2.5-VL-1.6B-GGUF:Q8_0' docker compose up -d      # higher-quality quant (~1.3 GB)
```

## Notes

- CPU only. `LLAMA_ARG_N_GPU_LAYERS=0` is set.
- Sampling follows the model card: temperature 0.1, min-p 0.15, repeat penalty 1.05.
- The model card says tool use is for text-only input. `test_api.py` tests
  tool calls with a text-only prompt, and the image check sends no tools. Tool
  calls that include an image are not tested.
- Liquid AI describes this model as narrow-purpose and not for
  knowledge-heavy tasks. Test it on your own images before relying on it.
- Weights are stored in the `lfm25_models` volume. Remove it with
  `docker compose down -v` to re-download.
