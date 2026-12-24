# Qwen3-VL-8B on Vast.ai Serverless

This image extends `vastai/vllm:v0.19.1-cuda-12.9`. The GPU-side application layer is [worker.py](./worker.py): it loads Qwen3-VL-8B through the vLLM Python API, converts text/image messages, generates the response, and exposes the Vast.ai PyWorker route. There is no separate vLLM HTTP server in this mode. Model weights are downloaded during worker initialization rather than baked into the image.

## Local client setup

Copy `.env.example` to the repository root as `.env`, fill in `VAST_API_KEY`, then run:

```bash
uv sync
uv run python client.py --prompt "Explain continuous batching in LLM inference." --max-tokens 128
uv run python client.py --image ./frame.jpg --prompt "Describe everything visible in this image." --max-tokens 256
```

## Build and publish

Verify the parent tag first, then build from this directory:

```bash
docker pull vastai/vllm:v0.19.1-cuda-12.9
docker build --platform linux/amd64 -t YOUR_DOCKERHUB_USER/qwen-vl-inference:v1 .
docker push YOUR_DOCKERHUB_USER/qwen-vl-inference:v1
```

## Build the image with model weights included

The normal `Dockerfile` downloads the model when a worker starts. To embed the weights instead, use `Dockerfile.baked`:

```bash
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 \
  -f Dockerfile.baked \
  -t YOUR_DOCKERHUB_USER/qwen-vl-inference:baked-v1 \
  .
docker push YOUR_DOCKERHUB_USER/qwen-vl-inference:baked-v1
```

The model is public, so no Hugging Face token is normally required. For a gated model, pass a BuildKit-only secret; never use `ARG HF_TOKEN` or `ENV HF_TOKEN`:

```bash
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 \
  --secret id=hf_token,src=/path/to/huggingface-token.txt \
  -f Dockerfile.baked \
  -t YOUR_DOCKERHUB_USER/qwen-vl-inference:baked-v1 \
  .
```

This produces a much larger image, but the worker loads Qwen from `/models/Qwen3-VL-8B-Instruct` and does not download weights during startup.

Use the published image in a duplicated Vast.ai serverless template with one GPU. For the baked image, do not override `MODEL_NAME`; it must remain `/models/Qwen3-VL-8B-Instruct`. This image starts `/opt/qwen/worker.py` directly; do not also configure the template to start a second vLLM server or a second PyWorker. Vast.ai must provide the worker environment, including `WORKER_PORT` (the image defaults it to `18000`).

## Local container smoke test

For a local GPU test, run the worker without Vast request authentication:

```bash
docker run --rm --gpus all --ipc=host \
  -e UNSECURED=true \
  -e WORKER_PORT=18000 \
  -p 18000:18000 \
  YOUR_DOCKERHUB_USER/qwen-vl-inference:v1
```

In a second terminal, wait until the model-load message appears, then run:

```bash
docker ps
docker exec -it CONTAINER_ID python /opt/qwen/test_inference.py
docker exec -it CONTAINER_ID python /opt/qwen/test_inference.py \
  --image /path/inside/container/frame.jpg \
  --prompt "Describe this image."
```

The test calls the running worker and does not load a second copy of Qwen. Use `UNSECURED=true` only for local testing; do not set it on Vast.ai.

For direct worker diagnostics, run `/opt/qwen/healthcheck.sh` inside the GPU container.
