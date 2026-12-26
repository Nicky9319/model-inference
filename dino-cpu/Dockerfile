# DINO patch matching on the CPU, with a browser page to run and compare models.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
RUN apt-get update \
    && apt-get install -y --no-install-recommends libcairo2 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 dino && mkdir /models && chown dino /models
WORKDIR /app
COPY requirements.txt ./
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
COPY matcher.py worker.py server.py benchmark.py page.html ./
USER dino
EXPOSE 8800
CMD ["python", "server.py"]
