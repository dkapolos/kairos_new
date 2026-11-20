FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only torch keeps the image small; the GPU lives in the separate Ollama app.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY kairos ./kairos
RUN pip install ".[nowcast,news,dashboard]"

# Trained policies / forecasters (gitignored, so this only works from a local `fly deploy`).
COPY outputs ./outputs

EXPOSE 8000
CMD ["uvicorn", "kairos.api:app", "--host", "0.0.0.0", "--port", "8000"]
