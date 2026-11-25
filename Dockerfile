# Multi-arch (works on Apple Silicon arm64 and x86_64). Prototype image for the FastAPI demo.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OTTO_CONFIG=config/fixture.yaml \
    OTTO_ARTIFACTS_DIR=artifacts

# Build tools for lightgbm/faiss wheels are not needed (manylinux wheels), but libgomp is.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install uv, then dependencies (layer-cached on pyproject change).
RUN pip install uv
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install --system --no-cache -e .

COPY config ./config
COPY scripts ./scripts
COPY data/fixtures ./data/fixtures
COPY entrypoint.sh ./entrypoint.sh
RUN chmod +x entrypoint.sh

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

ENTRYPOINT ["./entrypoint.sh"]
