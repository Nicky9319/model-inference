FROM python:3.8-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
      openjdk-17-jre-headless libgl1 libglib2.0-0 libcairo2 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# CPU-only builds. mmcv-full 1.7.2 has a prebuilt CPU wheel, so nothing large is compiled.
RUN pip install --no-cache-dir torch==2.0.0+cpu torchvision==0.15.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir numpy==1.24.4
RUN pip install --no-cache-dir mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.0.0/index.html
RUN pip install --no-cache-dir mmdet==2.27.0 mmpose==0.29.0 xtcocotools==1.14.3 \
      torchserve==0.11.1 scikit-image==0.19.3 numpy==1.24.4 requests pyyaml cairosvg==2.7.1

# mmpose 0.29.0 caps mmcv at 1.7.0, but the only prebuilt CPU wheel is the 1.7.2 patch release.
RUN sed -i "s/mmcv_maximum_version = '1.7.0'/mmcv_maximum_version = '1.7.2'/" \
      /usr/local/lib/python3.8/site-packages/mmpose/__init__.py \
    && python -c "from mmpose.apis import init_pose_model; from mmdet.apis import init_detector"

# Meta's trained models (MIT), from the project's GitHub release.
RUN mkdir -p /app/model-store && cd /app/model-store \
    && curl -fsSLO https://github.com/facebookresearch/AnimatedDrawings/releases/download/v0.0.1/drawn_humanoid_detector.mar \
    && curl -fsSLO https://github.com/facebookresearch/AnimatedDrawings/releases/download/v0.0.1/drawn_humanoid_pose_estimator.mar

# Upstream image -> annotations script, pinned.
RUN curl -fsSL -o /app/image_to_annotations.py \
      https://raw.githubusercontent.com/facebookresearch/AnimatedDrawings/b859684857519c7424da51a0b0862fbd1fd258f4/examples/image_to_annotations.py

COPY config.properties parts.py server.py count_params.py /app/
WORKDIR /app
CMD ["sh", "-c", "torchserve --foreground --disable-token-auth --ts-config /app/config.properties & exec python server.py"]
