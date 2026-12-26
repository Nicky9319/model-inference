# CPU-only llama.cpp OpenAI-compatible server for LFM2.5-VL-1.6B (text, image, tool calls).
# The base image is pinned to a known llama.cpp build; bump the tag on purpose.
ARG LLAMA_CPP_IMAGE=ghcr.io/ggml-org/llama.cpp:server-b13681
FROM ${LLAMA_CPP_IMAGE}

# llama-server reads its options from LLAMA_ARG_* environment variables, so
# docker-compose.yml only has to set what differs per run.
ENV LLAMA_ARG_HOST=0.0.0.0 \
    LLAMA_ARG_PORT=8080 \
    LLAMA_ARG_N_GPU_LAYERS=0 \
    LLAMA_ARG_CTX_SIZE=8192 \
    LLAMA_CACHE=/models

EXPOSE 8080

# The first start downloads the GGUF and projector from Hugging Face, so the
# start period is generous.
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8080/health || exit 1

# ENTRYPOINT is inherited from the base image: /app/llama-server
