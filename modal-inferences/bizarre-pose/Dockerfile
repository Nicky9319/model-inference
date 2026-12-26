# bizarre-pose-estimator (ShuhongChen, WACV2022). Built by Modal (see app.py).
# Modal needs a recent Python, so the image runs 3.11 and the upstream code keeps its own 3.8 venv.
# Versions follow upstream _env/Dockerfile (PyTorch 1.8.1 + CUDA 11.1); this build also runs on CPU.
# No weights in the image; they live in the bizarre-pose-weights Volume.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends git unzip ca-certificates libgl1 libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

RUN pip install "uv==0.9.*" "gdown==5.*"

RUN git clone https://github.com/ShuhongChen/bizarre-pose-estimator /app/src \
 && git -C /app/src checkout -q b72005c2521c42c34df5c91c3660abab4a86a00c \
 && UV_PYTHON_INSTALL_DIR=/opt/python uv venv --seed --python 3.8 /app/venv

RUN /app/venv/bin/pip install torch==1.8.1+cu111 torchvision==0.9.1+cu111 \
      -f https://download.pytorch.org/whl/torch_stable.html \
 && /app/venv/bin/pip install "numpy==1.21.6" "pillow==8.4.0" "scipy==1.7.1" "scikit-learn==1.0.1" \
      "scikit-image==0.18.3" "imagesize==1.3.0" "matplotlib==3.5.0" "pandas==1.3.5" requests psutil \
      "pyunpack==0.2.2" "opencv-contrib-python-headless==4.5.4.60" "kornia==0.6.2" \
      "pytorch-lightning==1.3.8" "torchmetrics==0.4.1" "setuptools==59.5.0" "protobuf==3.20.3" \
 && /app/venv/bin/pip install "detectron2==0.6" \
      -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu111/torch1.8/index.html

COPY worker.py /app/worker.py
