# YOLO26 pose on the CPU, with a browser page for uploading an SVG or image.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 YOLO_OFFLINE=true YOLO_CONFIG_DIR=/tmp/ultralytics
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libcairo2 libgl1 libglib2.0-0 libxcb1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 pose
WORKDIR /app
COPY requirements.txt ./
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
RUN curl -fsSL -o yolo26x-pose.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-pose.pt \
    && echo "08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d  yolo26x-pose.pt" | sha256sum -c -
COPY server.py page.html ./
USER pose
EXPOSE 8800
CMD ["python", "server.py"]
