# Project image: Python code from src/, api/ and the shared feature pipeline, with all
# requirements installed. Default command serves the prediction API (component D);
# docker compose can reuse the same image with another `command:` (training, monitoring).
# Built and pushed to ghcr.io (image ...-api) by .github/workflows/cd.yml after CI passes on main.
# Build from the repo root: docker build -f docker/api.Dockerfile -t purchase-intent-api .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # `from schema import ...`, `import session_preprocessing` and `import src.x` all work
    PYTHONPATH=/app:/app/src:/app/notebooks

# LightGBM needs the OpenMP runtime, which the slim image does not have
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user, not root
RUN useradd --create-home --uid 1000 appuser

WORKDIR /app

# Dependencies first, so code changes do not reinstall them (layer cache)
COPY requirements/base.txt requirements/base.txt
RUN pip install -r requirements/base.txt

COPY --chown=appuser:appuser . .
USER appuser

EXPOSE 8000

# docker compose can wait for `condition: service_healthy` before starting the frontend.
# The slim image has no curl, so Python does the request; a non-2xx answer or no answer fails.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
