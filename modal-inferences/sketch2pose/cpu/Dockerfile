# Sketch2Pose (kbrodt/sketch2pose, SIGGRAPH/TOG 2022) on the CPU, with a small upload page.
#
# The SMPL-X body model is NOT downloaded here: it needs a registration at https://smpl-x.is.tue.mpg.de and its licence
# is non-commercial. Put models_smplx_v1_1.zip into ./assets/ before building. Do not push this image anywhere.
FROM python:3.10-slim
SHELL ["/bin/bash", "-c"]

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYOPENGL_PLATFORM=osmesa

# git: the pinned selfcontact/smplx dependencies. OSMesa: pyrender's offscreen renderer on a headless machine.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git wget unzip patch ca-certificates build-essential \
      libgl1 libglib2.0-0 libosmesa6 libsm6 libxext6 libxrender1 \
 && rm -rf /var/lib/apt/lists/*

# The upstream code at a fixed commit (the repo has no licence file, so it is cloned here, not copied in).
ARG SKETCH2POSE_REF=c027b65219b1eaba3c3f979a7e86ad19502d8f73
RUN git clone https://github.com/kbrodt/sketch2pose /app/src \
 && git -C /app/src checkout "${SKETCH2POSE_REF}"

WORKDIR /app/src

# Gated asset: the one file this build needs from you.
COPY assets/ ./assets/
RUN test -f assets/models_smplx_v1_1.zip || { \
      echo "ERROR: put models_smplx_v1_1.zip (from https://smpl-x.is.tue.mpg.de) into modal-inferences/sketch2pose/cpu/assets/ and rebuild." >&2; \
      exit 1; }

# Public assets: sketch2pose weights and test images, SPIN constants, SMPLify-XMC essentials, then the SMPL-X zip.
RUN bash scripts/download.sh

# Same steps as the upstream prepare.sh, using CPU PyTorch and the venv path the patches expect.
RUN python -m venv venv \
 && source venv/bin/activate \
 && pip install -U pip setuptools \
 && pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt \
 && for p in patches/*.diff; do patch -p0 < "${p}"; done

# Two fixes for the headless CPU build: PyOpenGL 3.1.7 has the OSMesa symbol pyrender needs (its pin of 3.1.0 does not),
# and the overlay renderer needs its alpha channel from the depth buffer (see patch_renderer.py).
COPY patch_renderer.py /app/patch_renderer.py
RUN /app/src/venv/bin/python /app/patch_renderer.py src/renderer.py \
 && /app/src/venv/bin/pip install "PyOpenGL==3.1.7"

# The container has no route to download.pytorch.org, so the HMR network must not fetch its ImageNet weights at run time
# (the SPIN checkpoint that pose.py loads afterwards covers every weight; see patch_hmr.py).
COPY patch_hmr.py /app/patch_hmr.py
RUN /app/src/venv/bin/python /app/patch_hmr.py src/pose.py

# The wrapper: an upload page and an HTTP endpoint that runs src/pose.py.
ENV PATH=/app/src/venv/bin:$PATH \
    SKETCH2POSE_SRC=/app/src \
    SKETCH2POSE_PYTHON=/app/src/venv/bin/python \
    WORK_DIR=/app/work \
    PORT=8080
COPY server.py page.html /app/web/
RUN mkdir -p /app/work

WORKDIR /app/web
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz')" || exit 1
CMD ["python", "server.py", "--host", "0.0.0.0"]
