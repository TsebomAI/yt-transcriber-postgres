# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf \
    TORCH_HOME=/models/torch \
    PYANNOTE_METRICS_ENABLED=0

# ffmpeg нужен yt-dlp (конвертация в MP3) и pyannote (декодирование аудио);
# nodejs — JS-рантайм для yt-dlp (часть роликов требует JS-вычисления YouTube)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg nodejs postgresql-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-сборки torch ставим из официального индекса — образ получается
# в разы меньше, чем с CUDA-вариантом
RUN pip install --no-cache-dir \
        torch==2.16.0 \
        torchaudio==2.11.0 \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# конфигурация yt-dlp: JS-рантайм node (как в проекте yt-downloader)
RUN mkdir -p /root/.config/yt-dlp \
    && printf '%s\n' '--js-runtimes' "node:$(command -v node)" \
       > /root/.config/yt-dlp/config

COPY app/ app/

ENV OUTPUT_DIR=/data/output

RUN mkdir -p /data/output

COPY web/ web/

ENTRYPOINT ["python", "-m", "app"]
