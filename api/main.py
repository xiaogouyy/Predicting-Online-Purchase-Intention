"""FastAPI app that serves purchase-intent predictions.

Run locally from the repo root:
    uvicorn api.main:app --reload
    # interactive docs at http://127.0.0.1:8000/docs
"""

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from api.config import get_settings
from api.schemas import (
    FEATURE_COLUMNS,
    HealthResponse,
    Prediction,
    PredictRequest,
    PredictResponse,
)

settings = get_settings()

app = FastAPI(
    title="Purchase intent API",
    description="Scores online shopping sessions with the champion purchase-intent model.",
    version="0.1.0",
)
# The model is attached here at startup (next commit) or by the tests.
app.state.model = None
app.state.model_version = None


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
    frame = pd.DataFrame(
        [s.model_dump() for s in body.sessions], columns=FEATURE_COLUMNS
    )
    probabilities = model.predict_proba(frame)[:, 1]

    return PredictResponse(
        model_uri=settings.model_uri,
        model_version=request.app.state.model_version,
        threshold=threshold,
        predictions=[
            Prediction(probability=float(p), will_purchase=bool(p >= threshold))
            for p in probabilities
        ],
    )
