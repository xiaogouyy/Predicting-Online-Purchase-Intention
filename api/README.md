# Model API

A FastAPI service that scores online shopping sessions with the champion model from the MLflow Model Registry (`models:/purchase-intent-stacking@champion`). It runs in its own container. The frontend calls it, every prediction is logged to PostgreSQL for drift monitoring, and Prometheus scrapes its `/metrics`.

```
Frontend ──POST /predict──▶ Model API ──load champion──▶ MLflow Model Registry
                               │  ├──INSERT──▶ PostgreSQL: predictions table ──▶ Evidently drift monitor
                               │  └──GET /metrics◀── Prometheus ──▶ Grafana
Retraining flow ──POST /reload─┘
```

## Endpoints

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | `status: ok` when a model is loaded, `degraded` otherwise; also the model URI and version |
| `POST` | `/predict` | Scores 1 to 1,000 sessions and logs each one to the `predictions` table |
| `POST` | `/reload` | Loads the current champion again after retraining, without a restart; keeps the old model if loading fails |
| `GET` | `/metrics` | Prometheus metrics (see below) |
| `GET` | `/docs` | Interactive Swagger documentation |

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"sessions": [{
        "Administrative": 2, "Administrative_Duration": 64.0,
        "Informational": 0, "Informational_Duration": 0.0,
        "ProductRelated": 30, "ProductRelated_Duration": 1100.5,
        "BounceRates": 0.01, "ExitRates": 0.03, "PageValues": 12.4,
        "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2,
        "Browser": 2, "Region": 1, "TrafficType": 2,
        "VisitorType": "Returning_Visitor", "Weekend": false}]}'
```

Example response:

```json
{"model_uri": "models:/purchase-intent-stacking@champion", "model_version": "1",
 "threshold": 0.36, "predictions": [{"probability": 0.83, "will_purchase": true}]}
```

`threshold` is optional in the request. The default of 0.36 is the threshold chosen on the training folds in `notebooks/09_fine_tuning.ipynb`.

## Input validation

Invalid input gets HTTP 422 with a message that names the field. The rules match `src/data_validation.py`:

- All 17 fields are required, and unknown fields (for example `Revenue`) are rejected.
- Page counts and category codes are whole numbers; codes start at 1.
- Durations and `PageValues` are ≥ 0; `BounceRates`, `ExitRates` and `SpecialDay` are in [0, 1].
- `Month` uses the dataset's spelling (`June`, not `Jun`); `VisitorType` is `Returning_Visitor`, `New_Visitor` or `Other`.

Other errors: 503 when no model is loaded, 413 when a batch has more than 1,000 sessions, and 500 when the model fails on the input.

## Prediction log

Each scored session is one row in the `predictions` table: `created_at`, `request_id`, `model_version`, the 17 input features as separate columns, `probability`, `threshold` and `will_purchase`. The drift monitor compares these feature columns with the training data. If the database is down, the user still gets the prediction, and `purchase_prediction_db_write_errors_total` goes up.

## Metrics for Prometheus

| Metric | Meaning |
|---|---|
| `http_requests_total{handler, method, status}` | Request count by endpoint and status class (2xx, 4xx, 5xx) |
| `http_request_duration_seconds` | Request latency histogram |
| `purchase_predict_errors_total{reason}` | Failed `/predict` calls: `invalid_input`, `model_unavailable`, `batch_too_large`, `model_error` |
| `purchase_predictions_total{predicted_label}` | Scored sessions by label (`purchase` / `no_purchase`) |
| `purchase_prediction_probability` | Histogram of predicted probabilities (prediction drift) |
| `purchase_model_loaded`, `purchase_model_info{model_version}` | Whether a model is loaded and which version |
| `purchase_model_reloads_total{status}` | `/reload` calls by outcome |

## Configuration

All settings are environment variables (`api/config.py`). Passwords go in `.env`, which is git-ignored, and never in the code.

| Variable | Default | docker-compose |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | `http://mlflow:5000` |
| `MODEL_URI` | `models:/purchase-intent-stacking@champion` | same |
| `DATABASE_URL` | `sqlite:///predictions.db` | `postgresql+psycopg://<user>:<password>@postgres:5432/<db>` |
| `DECISION_THRESHOLD` | `0.36` | same |
| `RELOAD_TOKEN` | empty (no check) | from `.env`; send as header `X-Reload-Token` |

## Run and test

```bash
# Locally, from the repo root
pip install -r requirements/base.txt
uvicorn api.main:app --reload          # http://127.0.0.1:8000/docs

# As a container (docker/api.Dockerfile, also pushed to GHCR by CD as ...-api)
docker build -f docker/api.Dockerfile -t purchase-intent-api .
docker run -p 8000:8000 -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 purchase-intent-api

# Unit tests (no model, database or network needed)
pytest tests/unit/test_api_*.py
```

| Test file | What it checks |
|---|---|
| `test_api_validation.py` | Valid sessions are scored; missing fields, out-of-range values and wrong categories get 422 |
| `test_api_model_loading.py` | The champion alias is loaded from a real (temporary) MLflow registry with its version |
| `test_api_prediction_logging.py` | One logged row per session; a database outage does not block predictions; startup retries |
| `test_api_metrics.py` | `/metrics` counts requests, predictions and errors by reason |
| `test_api_reload.py` | `/reload` swaps the model, keeps the old one on failure, and checks the token |
| `test_api_sensible_predictions.py` | With a fitted pipeline, probabilities are in [0, 1] and stable, and a higher `PageValues` raises the purchase probability |
| `integration/test_api_container.py` | CI builds the image, starts the container with PostgreSQL and a registered model, and sends real HTTP requests |
