FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only torch keeps the image small; the GPU lives in the separate Ollama app.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml ./
COPY kairos ./kairos
RUN pip install ".[nowcast,news,dashboard]"

# Runtime state (policies, twin vintages, news caches) is never baked into the image.
RUN mkdir -p /app/outputs && chmod 0777 /app/outputs

EXPOSE 8000
CMD ["uvicorn", "kairos.api:app", "--host", "0.0.0.0", "--port", "8000"]
