FROM python:3.12-slim

# Configure Python environment.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Set working directory.
WORKDIR /app

# Install required system libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy project files.
COPY pyproject.toml README.md ./
COPY src/ ./src/

# Install project dependencies.
RUN python -m pip install --upgrade pip \
    && python -m pip install -e .

# Copy production model artifacts.
COPY artifacts/production/model.joblib ./artifacts/production/model.joblib
COPY artifacts/production/metadata.json ./artifacts/production/metadata.json

# Create a non-root user.
RUN useradd --create-home appuser

USER appuser

# Expose the API port.
EXPOSE 8000

# Check application health.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Start the FastAPI application.
CMD ["python", "-m", "uvicorn", "fraud_detection.api.main:app", "--host", "0.0.0.0", "--port", "8000"]