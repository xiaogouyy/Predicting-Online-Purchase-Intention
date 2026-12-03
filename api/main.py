"""FastAPI app that serves purchase-intent predictions.

Run locally from the repo root:
    uvicorn api.main:app --reload
    # interactive docs at http://127.0.0.1:8000/docs
"""

import logging
import secrets
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from prometheus_fastapi_instrumentator import Instrumentator

from api import metrics
from api.config import get_settings
from api.db import PredictionStore
from api.model_loader import load_model
from api.schemas import (
    FEATURE_COLUMNS,
    HealthResponse,
    Prediction,
    PredictRequest,
    PredictResponse,
    ReloadResponse,
)

log = logging.getLogger(__name__)
settings = get_settings()


def load_champion(app: FastAPI) -> None:
    """Load the champion from the registry and attach it to the app."""
    loaded = load_model(settings.mlflow_tracking_uri, settings.model_uri)
    app.state.model = loaded.model
    app.state.model_version = loaded.version
    metrics.set_model_state(settings.model_uri, loaded.version, loaded=True)


def connect_store(
    database_url: str, attempts: int = 10, wait_seconds: float = 3.0
) -> PredictionStore:
    """Create the predictions table, retrying while PostgreSQL is still starting up."""
    for attempt in range(1, attempts + 1):
        try:
            store = PredictionStore(database_url)
            store.create_tables()
            return store
        except Exception as exc:
            if attempt == attempts:
                raise
            log.warning(
                "Database not ready (attempt %d/%d): %s", attempt, attempts, exc
            )
            time.sleep(wait_seconds)
    raise RuntimeError("unreachable")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start even if the registry is not ready yet (e.g. before the first training run):
    # /health then reports "degraded" and /predict answers 503 instead of the container crashing.
    try:
        load_champion(app)
    except Exception as exc:  # noqa: BLE001 - any MLflow / network error
        log.warning("Could not load %s at startup: %s", settings.model_uri, exc)
        metrics.set_model_state(settings.model_uri, None, loaded=False)
    if settings.database_url:
        app.state.store = connect_store(settings.database_url)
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

# GET /metrics for Prometheus: request count, latency and status codes of every endpoint,
# plus the model metrics defined in api/metrics.py.
Instrumentator(excluded_handlers=["/metrics"]).instrument(app).expose(
    app, include_in_schema=False
)


@app.exception_handler(RequestValidationError)
async def count_invalid_input(request: Request, exc: RequestValidationError):
    if request.url.path == "/predict":
        metrics.PREDICT_ERRORS.labels(reason="invalid_input").inc()
    return await request_validation_exception_handler(request, exc)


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
        metrics.PREDICT_ERRORS.labels(reason="model_unavailable").inc()
        raise HTTPException(status_code=503, detail="Model is not loaded")
    if len(body.sessions) > settings.max_batch_size:
        metrics.PREDICT_ERRORS.labels(reason="batch_too_large").inc()
        raise HTTPException(
            status_code=413,
            detail=f"At most {settings.max_batch_size} sessions per request",
        )

    threshold = (
        settings.decision_threshold if body.threshold is None else body.threshold
    )
    rows = [s.model_dump() for s in body.sessions]
    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    try:
        probabilities = model.predict_proba(frame)[:, 1]
    except Exception as exc:
        metrics.PREDICT_ERRORS.labels(reason="model_error").inc()
        log.exception("Model failed on %d sessions", len(rows))
        raise HTTPException(
            status_code=500, detail="The model could not score this input"
        ) from exc
    metrics.record_predictions(probabilities, threshold)

    store = request.app.state.store
    if store is not None:
        # Logging must not cost the user their prediction: a database outage is logged, not raised.
        try:
            store.write(rows, probabilities, threshold, request.app.state.model_version)
        except Exception as exc:  # noqa: BLE001 - any database error
            metrics.DB_WRITE_ERRORS.inc()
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


@app.post("/reload", response_model=ReloadResponse)
def reload_model(
    request: Request,
    x_reload_token: str | None = Header(default=None),
) -> ReloadResponse:
    """Load the current champion again, without restarting the container.

    Called by the retraining flow (component F) after it moves the champion alias to a new
    version. If loading fails, the API keeps serving the previous model.
    """
    if settings.reload_token and not secrets.compare_digest(
        x_reload_token or "", settings.reload_token
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Reload-Token")

    previous = request.app.state.model_version
    try:
        load_champion(request.app)
    except Exception as exc:
        metrics.MODEL_RELOADS.labels(status="failure").inc()
        log.error(
            "Reload of %s failed, keeping version %s: %s",
            settings.model_uri,
            previous,
            exc,
        )
        raise HTTPException(
            status_code=503,
            detail=f"Could not load {settings.model_uri}; still serving version {previous}",
        ) from exc
    metrics.MODEL_RELOADS.labels(status="success").inc()
    log.info(
        "Reloaded %s: version %s -> %s",
        settings.model_uri,
        previous,
        request.app.state.model_version,
    )
    return ReloadResponse(
        model_uri=settings.model_uri,
        previous_version=previous,
        model_version=request.app.state.model_version,
    )
