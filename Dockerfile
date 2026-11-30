FROM python:3.11-slim

ARG PRELOAD_MODEL=true

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence_transformers \
    EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2 \
    FEEDBACK_PATH=/app/storage/feedback.csv \
    LOG_FILE_PATH=/app/storage/system_activity.log

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install CPU-only PyTorch on x86_64 to avoid multi-GB CUDA dependencies
RUN pip install --upgrade pip && \
    if [ "$(uname -m)" = "x86_64" ]; then \
        pip install torch --index-url https://download.pytorch.org/whl/cpu; \
    fi && \
    pip install -r requirements.txt

COPY . .

RUN mkdir -p /app/storage /app/.cache/huggingface /app/.cache/sentence_transformers && \
    if [ "$PRELOAD_MODEL" = "true" ]; then \
        python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"; \
    fi && \
    groupadd -r appgroup && useradd -r -g appgroup -d /app appuser && \
    chown -R appuser:appgroup /app

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -fsS http://localhost:${PORT:-8501}/_stcore/health || exit 1

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
