# MiniCPM-V 4.6 on CPU (Docker Compose)

Runs `openbmb/MiniCPM-V-4.6` (quantised GGUF) with llama.cpp's
OpenAI-compatible server on CPU only. It serves text, image input and tool
calling. This is the instruct model; thinking is off.

| Item | Value |
| --- | --- |
| Model | `openbmb/MiniCPM-V-4.6-gguf:Q4_K_M` (~530 MB) + `mmproj-model-f16.gguf` (~1.1 GB) |
| Engine | `ghcr.io/ggml-org/llama.cpp:server-b13681` (CPU build) |
| Endpoint | `http://localhost:8082/v1/chat/completions` |
| Thinking | Off (`LLAMA_ARG_REASONING=off`) |

## Run

```bash
cd vlm-cpu/minicpm-v-4.6-cpu
docker compose up -d --build     # first start downloads ~1.6 GB
docker compose logs -f           # wait for "listening on http://0.0.0.0:8080"
python3 test_api.py              # text, image and tool-call checks
```

Last verified result on this machine: 4/4 checks passed (health, text,
image, tool calling).

## Try a request

```bash
curl http://localhost:8082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":64}'
```

Image and tool-call formats are the same as the other folders in this repo.
See `test_api.py` for working examples.

## Configuration

```bash
MINICPM_PORT=8090 docker compose up -d                                          # different host port
MINICPM_HF_REPO='openbmb/MiniCPM-V-4.6-gguf:Q8_0' docker compose up -d          # higher-quality quant (~810 MB)
```

Set `LLAMA_ARG_REASONING: "on"` in the compose file to use the reasoning mode.
The Thinking variant (`openbmb/MiniCPM-V-4.6-Thinking`) is a separate model and
is not wired up here.

## Notes

- CPU only. `LLAMA_ARG_N_GPU_LAYERS=0` is set.
- The model card and the CookBook name the GGUF files differently. The compose
  file uses the `-hf` quant selector (`:Q4_K_M`), which matches the file that
  is actually in the repo, so no exact filename is needed.
- Weights are stored in the `minicpm_models` volume. Remove it with
  `docker compose down -v` to re-download.
- The model card does not state its default chat-template tool-call behaviour.
  The tool-call check in `test_api.py` passed in this setup.
