# ==============================================================================
# ZebraID — Production Multi-Stage Dockerfile (Hugging Face Spaces & Cloud Compatible)
# ==============================================================================

FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency specifications
COPY requirements.txt pyproject.toml ./

# Build wheels for fast deployment
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip wheel --no-cache-dir --wheel-dir /app/wheels -r requirements.txt

# ==============================================================================
# Final Runtime Stage
# ==============================================================================
FROM python:3.11-slim AS runner

WORKDIR /app

# Install runtime libraries for OpenCV / FAISS / PyTorch
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    sqlite3 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create standard non-root user (UID 1000 for Hugging Face Spaces compatibility)
RUN useradd -m -u 1000 user && \
    mkdir -p /app/checkpoints /app/results /app/.tmp && \
    chown -R user:user /app

# Copy wheels from builder and install
COPY --from=builder /app/wheels /wheels
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir /wheels/* && \
    rm -rf /wheels

# Copy application source code and checkpoints
COPY --chown=user:user zebraid/ /app/zebraid/
COPY --chown=user:user demo/ /app/demo/
COPY --chown=user:user checkpoints/ /app/checkpoints/
COPY --chown=user:user demo_data/ /app/demo_data/
COPY --chown=user:user pyproject.toml /app/

# Install ZebraID package in editable/local mode
RUN pip install --no-cache-dir -e .

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860 \
    ORG_A_URL=http://127.0.0.1:8001 \
    ORG_B_URL=http://127.0.0.1:8002 \
    HOME=/home/user

# Switch to non-root user for security
USER user

# Expose ports: 7860 (Hugging Face default), 8000 (standard), 8001, 8002
EXPOSE 7860 8000 8001 8002

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:7860/health || curl -f http://localhost:8000/health || exit 1

# Default command starts the coordinator app
CMD ["python", "demo/app.py"]
