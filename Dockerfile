# ============================================================
# Production Dockerfile (Render Free & Container Deployments)
# ============================================================
FROM python:3.12-slim

# Set environment variables (PORT is injected dynamically by Render)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=10 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    ML_N_JOBS=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    CLOUD_FREE_TIER=true

# Install minimal runtime OS libraries (OpenMP for XGBoost/LightGBM + curl for healthchecks)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy packaging metadata first to leverage Docker layer caching
COPY pyproject.toml .

# Install Python dependencies
RUN pip install --upgrade pip setuptools wheel && \
    pip install .

# Copy application source code, configs, Streamlit settings, and starter sample data
COPY src/ ./src/
COPY app/ ./app/
COPY configs/ ./configs/
COPY .streamlit/ ./.streamlit/
COPY data/sample/ ./data/sample/
COPY train_model.py .

# Create runtime directories and pre-train lightweight starter artifact natively
RUN mkdir -p data/raw data/processed models/plots mlruns && \
    python train_model.py \
        --data data/sample/retail_transactions_sample.csv \
        --output models/purchase_predictor.joblib \
        --model xgboost \
        --horizon 365 \
        --cv 0

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 10000

# Health check dynamically probes Render's $PORT or local 8501
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD sh -c "curl --fail http://localhost:${PORT:-8501}/_stcore/health || exit 1"

# Launch Streamlit bound to 0.0.0.0 and Render's dynamic $PORT
CMD ["sh", "-c", "python -m streamlit run app/streamlit_app.py --server.port ${PORT:-8501} --server.address 0.0.0.0 --server.headless true"]
