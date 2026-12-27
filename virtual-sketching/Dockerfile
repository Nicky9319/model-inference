# virtual_sketching (SIGGRAPH 2021) on the CPU. TensorFlow 1.15 needs Python 3.6.
FROM tensorflow/tensorflow:1.15.5-py3
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLCONFIGDIR=/tmp/matplotlib
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libcairo2 libffi-dev libglib2.0-0 unzip \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 sketch
RUN pip install opencv-python-headless==4.5.5.64 pillow==8.4.0 scipy==1.5.4 matplotlib==3.3.4 \
    gizeh==0.1.11 cairosvg==2.5.2 gdown==4.6.0

ENV REPO_COMMIT=41d0fd9db2eb9603ecc314bc1ece72d554271bda
RUN mkdir -p /opt/virtual_sketching \
    && curl -fsSL https://github.com/MarkMoHR/virtual_sketching/archive/$REPO_COMMIT.tar.gz \
    | tar -xz --strip-components=1 -C /opt/virtual_sketching

# The three inference models from the authors' Google Drive, checked against the files first downloaded.
RUN set -e; mkdir -p /opt/weights; cd /opt/weights; \
    fetch() { gdown -q "https://drive.google.com/uc?id=$1" -O "$2.zip"; \
        echo "$3  $2.zip" | sha256sum -c -; mkdir "$2"; unzip -q -j "$2.zip" -d "$2"; rm "$2.zip"; }; \
    fetch 16q8Z8vi5ZZwNV1mo9HXD_ap5nomzij7R pretrain_clean_line_drawings 87eebedf793b2268f4c09b159f24dd6eec03c84f053c64e5ad0afbcb88f20ed9; \
    fetch 1XFmv4_FHY9MAh5uNfcEf_Bpof-sgSV-0 pretrain_rough_sketches b62f57bbc3759865f0ac76bdeb16c1bdf181a6cb34263d56af68b2ad402cd64b; \
    fetch 1z6Hxe_IwqO7fcuVyDvKvSL-ie5SBuCWr pretrain_faces fd6086cdfb4b275fd084a09313b75470f6f4a9c01ed889fcc7a30c3a6ddfc3f8

WORKDIR /app
COPY engine.py server.py page.html ./
USER sketch
EXPOSE 8800
CMD ["python", "server.py"]
