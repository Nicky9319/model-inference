# Sketch2Pose (kbrodt/sketch2pose) with CUDA PyTorch. Built by Modal (see app.py).
# Modal rejects Python 3.10, so the image runs Python 3.11 and the upstream code keeps its own 3.10 venv.
# No weights and no SMPL-X file are in this image; they live in the sketch2pose-weights Volume.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYOPENGL_PLATFORM=osmesa

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git wget unzip patch ca-certificates build-essential \
      libgl1 libglib2.0-0 libosmesa6 libsm6 libxext6 libxrender1 \
 && rm -rf /var/lib/apt/lists/*

# Pillow for the 3.11 side (turns the upload into a PNG), uv to fetch Python 3.10.
RUN pip install "pillow==12.3.0" "uv==0.9.*"

# Upstream code at the same commit as cpu/.
RUN git clone https://github.com/kbrodt/sketch2pose /tmp/upstream \
 && git -C /tmp/upstream checkout -q c027b65219b1eaba3c3f979a7e86ad19502d8f73 \
 && mkdir -p /app/src && cp -a /tmp/upstream/. /app/src/ && rm -rf /tmp/upstream \
 && UV_PYTHON_INSTALL_DIR=/opt/python uv venv --seed --python 3.10 /app/src/venv \
 && ln -s /weights/models /app/src/models

# Versions are the ones `pip freeze` reports in the working CPU image; torch is the CUDA 12.6 build.
COPY constraints.txt /app/constraints.txt
RUN cd /app/src \
 && venv/bin/pip install torch==2.14.1 torchvision==0.29.1 \
      --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple \
 && venv/bin/pip install -r requirements.txt -c /app/constraints.txt \
 && for p in patches/*.diff; do patch -p0 < "$p" || exit 1; done

# The same two headless fixes as the CPU version.
COPY patch_renderer.py patch_hmr.py patch_pose_only.py /app/
RUN cd /app/src \
 && venv/bin/python /app/patch_renderer.py src/renderer.py \
 && venv/bin/python /app/patch_hmr.py src/pose.py \
 && venv/bin/python /app/patch_pose_only.py src/pose.py \
 && venv/bin/pip install "PyOpenGL==3.1.7"
