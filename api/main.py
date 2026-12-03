"""FastAPI app that serves purchase-intent predictions.

Run locally from the repo root:
    uvicorn api.main:app --reload
    # interactive docs at http://127.0.0.1:8000/docs
"""

import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from api.config import get_settings
from api.db import PredictionStore
from api.model_loader import load_model
from api.schemas import (
    FEATURE_COLUMNS,
    HealthResponse,
    Prediction,
    PredictRequest,
    PredictResponse,
)

log = logging.getLogger(__name__)
settings = get_settings()


def load_champion(app: FastAPI) -> None:
    """Load the champion from the registry and attach it to the app."""
    loaded = load_model(settings.mlflow_tracking_uri, settings.model_uri)
    app.state.model = loaded.model
    app.state.model_version = loaded.version


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start even if the registry is not ready yet (e.g. before the first training run):
    # /health then reports "degraded" and /predict answers 503 instead of the container crashing.
    try:
        load_champion(app)
    except Exception as exc:  # noqa: BLE001 - any MLflow / network error
        log.warning("Could not load %s at startup: %s", settings.model_uri, exc)
    if settings.database_url:
        store = PredictionStore(settings.database_url)
        store.create_tables()
        app.state.store = store
    yield


app = FastAPI(
    title="Purchase intent API",
    description="Scores online shopping sessions with the champion purchase-intent model.",
    version="0.1.0",
    lifespan=lifespan,
)
# Filled by lifespan() at startup, or directly by the tests.
app.state.model = None
app.state.model_version = None
app.state.store = None  # PredictionStore; None = predictions are not logged


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    loaded = request.app.state.model is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_uri=settings.model_uri,
        model_version=request.app.state.model_version,
        detail=None if loaded else "No model loaded",
    )


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    if len(body.sessions) > settings.max_batch_size:
        raise HTTPException(
            status_code=413,
            detail=f"At most {settings.max_batch_size} sessions per request",
        )

    threshold = (
        settings.decision_threshold if body.threshold is None else body.threshold
    )
    rows = [s.model_dump() for s in body.sessions]
    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    probabilities = model.predict_proba(frame)[:, 1]

    store = request.app.state.store
    if store is not None:
        # Logging must not cost the user their prediction: a database outage is logged, not raised.
        try:
            store.write(rows, probabilities, threshold, request.app.state.model_version)
        except Exception as exc:  # noqa: BLE001 - any database error
            log.error("Could not log %d predictions: %s", len(rows), exc)

    return PredictResponse(
        model_uri=settings.model_uri,
        model_version=request.app.state.model_version,
        threshold=threshold,
        predictions=[
            Prediction(probability=float(p), will_purchase=bool(p >= threshold))
            for p in probabilities
        ],
    )
