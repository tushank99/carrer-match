FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    PYTHONPATH=/app

WORKDIR /app

# CPU-only PyTorch wheel (~200MB instead of ~2GB with CUDA)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu


ARG INSTALL_DEV=false
COPY pyproject.toml ./
COPY app ./app
RUN if [ "$INSTALL_DEV" = "true" ]; then pip install ".[local-ml,dev]"; else pip install ".[local-ml]"; fi

COPY migrations ./migrations
COPY tests ./tests

RUN useradd --create-home appuser && mkdir -p /models && chown appuser /models
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
