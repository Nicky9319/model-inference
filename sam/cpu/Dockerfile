# EdgeSAM (ONNX Runtime) and FastSAM-s (PyTorch, with CLIP for text) on the CPU.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR=/tmp/ultralytics
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git libgl1 libglib2.0-0 libxcb1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 sam
WORKDIR /app
RUN pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install ultralytics==8.4.257 onnxruntime==1.23.2 numpy==2.3.5 pillow==12.0.0 ftfy regex tqdm packaging \
    && pip install --no-deps git+https://github.com/ultralytics/CLIP.git@88ade288431a46233f1556d1e141901b3ef0a36b
RUN mkdir /weights && curl -fsSL -o /weights/FastSAM-s.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/FastSAM-s.pt
RUN W=https://huggingface.co/spaces/chongzhou/EdgeSAM/resolve/main/weights \
    && curl -fsSL -o /weights/encoder.onnx $W/edge_sam_3x_encoder.onnx \
    && curl -fsSL -o /weights/decoder.onnx $W/edge_sam_3x_decoder.onnx \
    && echo "719a498cf5b3fe9be9f01ee513e13d3915f9028aa4f23dfd30eaaa0a17143159  /weights/encoder.onnx" | sha256sum -c - \
    && echo "83a2174d54571596913dcb7455d021e713623c3dca30a31c8c41ab98c9fb0863  /weights/decoder.onnx" | sha256sum -c -
# FastSAM's text model, which Ultralytics looks for in the working folder.
RUN curl -fsSL -o clip_b32_datacomp.ts https://github.com/ultralytics/assets/releases/download/v8.4.0/clip_b32_datacomp.ts
USER sam
COPY core/common.py core/edgesam.py core/fastsam.py core/models.py cpu/server.py ./
EXPOSE 8800
CMD ["python", "server.py"]
