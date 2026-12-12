# Video Study Agent — Render free web service (Docker).
# Render injects $PORT at runtime; agent.py binds 0.0.0.0:$PORT (fallback 7860).
FROM python:3.12-slim

# ffmpeg: key frames + audio decode. libgomp1: faster-whisper/ctranslate2.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Run as non-root user 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user agent.py app.html ./

EXPOSE 7860
CMD ["python", "agent.py", "serve"]
