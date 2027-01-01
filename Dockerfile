# ============================================================
# Stage 1: Build Frontend Assets
# ============================================================
FROM node:20-slim AS frontend-builder

WORKDIR /app/frontend

# Install frontend dependencies
COPY frontend/package*.json ./
RUN npm ci

# Build static React production bundle
COPY frontend/ ./
COPY models_price/ /app/models_price/
COPY models_study/ /app/models_study/
RUN npm run build

# ============================================================
# Stage 2: Python Production Runtime
# ============================================================
FROM python:3.11-slim AS runtime

# Python environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    HOST=0.0.0.0 \
    ENVIRONMENT=production \
    TF_CPP_MIN_LOG_LEVEL=2 \
    XDG_CACHE_HOME=/tmp/.cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    KERAS_HOME=/tmp/.keras

WORKDIR /app

# Install system dependencies (curl for container healthcheck, ca-certificates for TLS)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python ML and API dependencies
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model artifacts
COPY backend/ ./backend/
COPY ml/ ./ml/
COPY models_storage/ ./models_storage/
COPY models_storage_stationary/ ./models_storage_stationary/
COPY models_storage_v2/ ./models_storage_v2/
COPY models_storage_v3/ ./models_storage_v3/
COPY models_price/ ./models_price/
COPY models_study/ ./models_study/
COPY experiments/ ./experiments/
COPY data/ ./data/
COPY research/ ./research/
COPY scripts/ ./scripts/


# Copy compiled frontend from Stage 1
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Ensure non-root runtime UID (e.g. Hugging Face Spaces UID 1000) can write runtime caches & logs
RUN mkdir -p /app/data/live /tmp/.cache /tmp/matplotlib /tmp/.keras && \
    chmod -R a+rwX /app/data /app/research /tmp/.cache /tmp/matplotlib /tmp/.keras

# Expose port (7860 for Hugging Face Spaces, override via $PORT on Render/Railway/local)
EXPOSE 7860

# Container Healthcheck (polls local /api/system/health)
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:${PORT:-7860}/api/system/health || exit 1

# Start Uvicorn process listening on 0.0.0.0 and dynamic $PORT
CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
