FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Build llama.cpp for generic x86-64/ARM CPUs so the image runs on any host.
    CMAKE_ARGS="-DGGML_NATIVE=OFF"

# Build tools for llama-cpp-python, and Cairo for SVG rasterizing (cairosvg).
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake libcairo2 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ ./src/

RUN useradd --create-home appuser \
 && mkdir -p /models && chown appuser:appuser /models
USER appuser

ENV MODEL_DIR=/models \
    PORT=7860
EXPOSE 7860
VOLUME ["/models"]

CMD ["python", "src/app.py"]
