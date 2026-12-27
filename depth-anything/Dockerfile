# Depth lab: the page and the CPU models. GPU runs are sent from here to Modal.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
RUN apt-get update \
    && apt-get install -y --no-install-recommends libcairo2 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 depth && mkdir /models && chown depth /models
WORKDIR /app/depth-anything
RUN pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
    && pip install cairosvg==2.9.1 transformers==5.27.1 numpy==2.5.5 pillow==13.0.0 modal==1.7.1
# The same layout as the repository. matcher.py, depth.py and meta.py are shared with the DINO lab;
# app.py sends them, and engine.py, to Modal.
COPY --from=dino matcher.py depth.py meta.py ../dino/core/
COPY app.py models.py engine.py server.py gpu.py page.html ./
ENV PYTHONPATH=/app/dino/core
USER depth
EXPOSE 8800
CMD ["python", "server.py"]
