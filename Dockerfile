FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first so Docker caches this layer until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY scripts ./scripts
COPY model ./model

# Re-train inside the image so the artifact always matches the scikit-learn version installed here
# (pickled models are not guaranteed portable across versions). If you bring your own trained model,
# delete this line and keep your own /model files.
RUN python scripts/train_model.py

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Platforms like Render/Railway/Cloud Run inject $PORT; default to 8000 locally.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["sh", "-c", "python -c \"import os,urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT','8000'), timeout=3)\""]

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
