# ─────────────────────────────────────────────────────────────────────────────
# Intern 8 — Dockerfile for the multi-agent-document-query application
# ─────────────────────────────────────────────────────────────────────────────
# Base image: Python 3.11 slim (matches pyproject.toml requirement >=3.11,<3.14)
FROM python:3.11-slim

# Metadata
LABEL maintainer="Intern 8 — QA/Docker"
LABEL description="Multi-Agent Document Query — Application Container"

# Prevent Python from writing .pyc files and enable unbuffered logs (good for Docker)
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# System-level dependencies required by some Python packages
# - libpq-dev / libpq5 for psycopg (PostgreSQL client)
# - poppler-utils for PDF tools
# - build-essential for packages that compile C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    libpq-dev \
    build-essential \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user for security (no need to run as root inside container)
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

WORKDIR /app

# Copy only the dependency files first (layer-cache optimization)
COPY requirements.txt pyproject.toml ./

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the entire project source
COPY . .

# Create the audit evidence directory and ensure permissions
RUN mkdir -p /app/evidence && chown -R appuser:appgroup /app/evidence

# Switch to the non-root user
USER appuser

# Default port for Streamlit
EXPOSE 8501

# Health check: verify the Streamlit process is responding
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# Entrypoint: start the Streamlit UI
# The app entrypoint (app/main.py or similar) will be defined by Intern 7.
# For now, we expose the default Streamlit run command.
CMD ["python", "-m", "streamlit", "run", "app/main.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true"]
