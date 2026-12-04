# Image for the training side of the stack. docker-compose.yml runs four services from it:
# the MLflow server, the Prefect server, the one-off trainer and the retraining worker,
# so the MLflow and Prefect versions are the same in the servers and in the training code.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# LightGBM needs the OpenMP runtime, which the slim image does not have
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# requirements first, so a code change does not reinstall everything
COPY requirements.txt .
COPY frontend/requirements.txt frontend/requirements.txt
RUN pip install -r requirements.txt

# only the code the training needs; data/ is mounted by docker compose
COPY src/ src/
COPY notebooks/*.py notebooks/
