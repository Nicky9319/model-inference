ARG BASE_IMAGE=vastai/vllm:v0.19.1-cuda-12.9
FROM ${BASE_IMAGE}

LABEL maintainer="model-inference"
LABEL description="Qwen3-VL-8B Serverless Inference"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV MODEL_NAME="Qwen/Qwen3-VL-8B-Instruct"
ENV MODEL_LOG="/tmp/qwen-vllm.log"
ENV MODEL_HEALTH_ENDPOINT=""
ENV VLLM_DTYPE="bfloat16"
ENV VLLM_TENSOR_PARALLEL_SIZE="1"
ENV VLLM_MAX_MODEL_LEN="4096"
ENV VLLM_MAX_NUM_SEQS="4"
ENV VLLM_GPU_MEMORY_UTILIZATION="0.90"
ENV WORKER_PORT="18000"
ENV PYTHONUNBUFFERED=1

COPY worker.py /opt/qwen/worker.py
COPY test_inference.py /opt/qwen/test_inference.py
COPY healthcheck.sh /opt/qwen/healthcheck.sh
RUN chmod +x /opt/qwen/healthcheck.sh

EXPOSE 18000

# The application owns model loading and PyWorker owns the serverless HTTP
# route. Vast.ai supplies WORKER_PORT and the worker authentication context.
ENTRYPOINT ["python", "/opt/qwen/worker.py"]
