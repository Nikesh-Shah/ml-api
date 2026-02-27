FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better Docker layer caching
COPY requirement.txt .
RUN pip install --no-cache-dir -r requirement.txt

# Copy application code and model files
COPY . .

# Expose port (Render injects PORT env var)
EXPOSE 8000

# Start with dynamic port binding (Render sets $PORT)
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}
