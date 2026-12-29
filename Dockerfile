FROM python:3.12-slim

WORKDIR /srv/dedup
ENV PYTHONUNBUFFERED=1 DEDUP_DATA_DIR=/srv/dedup/data DEDUP_MODEL_DIR=/srv/dedup/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY cli.py .

# 构建时预下载语义模型，运行时可离线；不需要可传 --build-arg DOWNLOAD_MODEL=0
ARG DOWNLOAD_MODEL=1
ARG DEDUP_MODEL=dinov2-base
ENV DEDUP_MODEL=${DEDUP_MODEL}
RUN if [ "$DOWNLOAD_MODEL" = "1" ]; then python cli.py download-model; fi

VOLUME ["/srv/dedup/data", "/srv/dedup/models"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s \
  CMD curl -f http://127.0.0.1:8765/health || exit 1
CMD ["python", "cli.py", "serve", "--host", "0.0.0.0", "--port", "8765"]
