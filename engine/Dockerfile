FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1

# CPU-only torch keeps the image small; the GPU lives in the separate Ollama app.
# Same wheel as the production image (kairos-api-00005-mm8).
RUN pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu

# Every other package is pinned to the versions the production image runs.
COPY pyproject.toml constraints.txt ./
COPY kairos ./kairos
RUN pip install -c constraints.txt ".[nowcast,news,dashboard,gcp]"

# Runtime state, datasets and models are never baked into the image: they come
# from private buckets at start-up (kairos/core/persist.py, kairos/core/assets.py).
# Dedicated non-root runtime user owns the writable paths; nothing is world-writable.
RUN groupadd --system --gid 10001 kairos \
 && useradd --system --uid 10001 --gid kairos --no-create-home --shell /usr/sbin/nologin kairos \
 && mkdir -p /app/outputs /app/data \
 && chown -R kairos:kairos /app/outputs /app/data \
 && chmod 0750 /app/outputs /app/data
ENV KAIROS_OUT_DIR=/app/outputs KAIROS_DATA_DIR=/app/data
# The commit this image was built from, shown in every answer's provenance. Passed by engine/cloudbuild.yaml;
# without it the answer says the commit is unknown (the image has no .git to ask).
ARG KAIROS_CODE_COMMIT=""
ENV KAIROS_CODE_COMMIT=${KAIROS_CODE_COMMIT}
USER 10001:10001

EXPOSE 8000
# Cloud Run supplies PORT; 8000 is the default for local runs.
CMD ["sh", "-c", "exec uvicorn kairos.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
