# MediaPipe Pose Landmarker on the CPU, with a browser page for uploading a sketch, drawing or photo.
# The pose model is downloaded at build time and must match the pinned sha256, so no weights are committed.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libegl1 libgl1 libgles2 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 pose
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt
RUN mkdir -p models \
    && curl -fsSL -o models/pose_landmarker_heavy.task \
        https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task \
    && echo "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b  models/pose_landmarker_heavy.task" | sha256sum -c -
COPY server.py page.html ./
USER pose
EXPOSE 8800
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8800/healthz')" || exit 1
CMD ["python", "server.py", "--host", "0.0.0.0"]
