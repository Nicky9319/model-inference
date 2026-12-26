# YOLO object detection on the CPU, with a browser page for uploading an SVG or image.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 YOLO_OFFLINE=true YOLO_CONFIG_DIR=/tmp/ultralytics
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libcairo2 libgl1 libglib2.0-0 libxcb1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 detect
WORKDIR /app
COPY requirements.txt ./
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
RUN curl -fsSL -o yoloe-26x-seg-pf.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26x-seg-pf.pt \
    && curl -fsSL -o yolo26x.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.pt \
    && echo "6591e328fc0012a00beba95710d159c26b0e2dd728ee04b0c8eca1fa0ff859f2  yoloe-26x-seg-pf.pt" | sha256sum -c - \
    && echo "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92  yolo26x.pt" | sha256sum -c -
RUN curl -fsSL -o yoloe-26x-seg.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26x-seg.pt \
    && curl -fsSL -o mobileclip2_b.ts https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts \
    && echo "d08d390a08f98195f7c87807839fe4ff93a5491645fef1bc3bf0700efafdd639  yoloe-26x-seg.pt" | sha256sum -c - \
    && echo "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f  mobileclip2_b.ts" | sha256sum -c -
COPY server.py page.html ./
USER detect
EXPOSE 8800
CMD ["python", "server.py"]
