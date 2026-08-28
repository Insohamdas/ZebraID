# ==============================================================================
# ZebraID — Production Multi-Stage Dockerfile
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

# Copy wheels from builder and install
COPY --from=builder /app/wheels /wheels
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir /wheels/* && \
    rm -rf /wheels

# Copy application source code and checkpoints
COPY zebraid/ /app/zebraid/
COPY demo/ /app/demo/
COPY checkpoints/ /app/checkpoints/
COPY demo_data/ /app/demo_data/
COPY pyproject.toml /app/

# Install ZebraID package in editable/local mode
RUN pip install --no-cache-dir -e .

# Create volume mount points
RUN mkdir -p /app/checkpoints /app/results /app/.tmp

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    ORG_A_URL=http://127.0.0.1:8001 \
    ORG_B_URL=http://127.0.0.1:8002

# Expose ports: 8000 (UI/Coordinator), 8001 (Org A), 8002 (Org B)
EXPOSE 8000 8001 8002

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command starts the unified demo environment
CMD ["python", "demo/app.py"]
