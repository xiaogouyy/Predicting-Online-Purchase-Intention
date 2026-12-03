# Project image: Python code from src/, api/ and the shared feature pipeline, with all
# requirements installed. Default command serves the prediction API (component D);
# docker compose can reuse the same image with another `command:` (training, monitoring).
# Built and pushed to ghcr.io by .github/workflows/cd.yml after CI passes on main.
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

WORKDIR /app

# Dependencies first, so code changes do not reinstall them (layer cache)
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
