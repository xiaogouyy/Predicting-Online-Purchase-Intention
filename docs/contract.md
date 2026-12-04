# Interface contract

This file records the interfaces the components share, **as built**. Where the code differs from the plan agreed at the design meeting, the code wins and the plan's value is noted. To change anything below, say so in the group chat first, then open a separate PR that updates the code and this file together.

Dataset: UCI Online Shoppers Purchasing Intention (12,330 sessions, 17 input features, binary target `Revenue`, about 15% positive).

## Repository layout and owners

| Path | Owner | Contents |
|---|---|---|
| `notebooks/schema.py`, `notebooks/preprocessing.py`, `notebooks/session_preprocessing.py` | B | Shared 17-feature schema, raw records → model input, feature pipeline (used by training, API, simulator, monitor) |
| `src/data_validation.py` | B | Download, checksum, validate, dedupe, stratified 80/20 split → `data/processed/` |
| `src/train_mlflow.py`, `src/training_flow.py` | C | MLflow runs and registry; Prefect training flow and `retrain` deployment |
| `src/drift.py`, `src/drift_monitor.py` | F | Drift computation (Evidently, scipy fallback); scheduled monitor and retraining trigger |
| `api/` | D | FastAPI prediction service, prediction logging, `/metrics`, `/reload` |
| `frontend/app.py`, `frontend/traffic.py` | E | Flask frontend; traffic simulator with drift switch |
| `monitoring/` | G | Prometheus config, Grafana provisioning, dashboards, alert rules, `monitoring_metrics` DDL |
| `docker-compose.yml`, `docs/`, `README.md` | A | Stack definition, architecture, contract, README |
| `.github/workflows/` | B | `ci.yml` (lint, tests, integration), `cd.yml` (images to GHCR) |
| `docker/`, `requirements/`, `pyproject.toml` | A | Dockerfiles, dependency lists, pytest/coverage/ruff settings |
| `tests/unit/`, `tests/integration/` | each owner | Unit tests and container tests |

Plan → as built: `src/schema.py` → `notebooks/schema.py`; `services/api/` → `api/`; `services/frontend/` and `services/simulator/` → `frontend/`; `infra/` → `monitoring/`; `flows/` → `src/`.

## Services and ports

Inside compose, services call each other by service name (`http://api:8000`, `postgres:5432`, `http://mlflow:5000`, `http://prefect:4200/api`).

| Service | Container port | Host port | Owner | Role |
|---|---|---|---|---|
| `postgres` | 5432 | 127.0.0.1:5432 | A | `predictions`, `monitoring_metrics`, drift audit tables |
| `mlflow` | 5000 | 5050 | C | Tracking server and Model Registry (host 5050: macOS AirPlay holds 5000) |
| `prefect` | 4200 | 4200 | C | Prefect server and UI |
| `trainer` | – | – | C | Runs the training flow once (skipped if a champion exists), then exits |
| `retrain` | – | – | C | Serves the `retrain` deployment that the monitor triggers |
| `api` | 8000 | 127.0.0.1:8000 | D | Prediction API |
| `frontend` | 5001 | 127.0.0.1:5001 | E | Web form (plan: 8080) |
| `prometheus` | 9090 | 127.0.0.1:9090 | G | Scrapes `api:8000/metrics` every 10 s |
| `grafana` | 3000 | 127.0.0.1:3000 | G | Dashboard `purchase-intent-operations` and 7 alert rules |
| `monitor` | – | – | F | `python src/drift_monitor.py --serve`, every 5 minutes |
| simulator | – | – | E | `python -m frontend.traffic --mode normal\|drift`, run on demand |

## Prediction API (`api/`, component D)

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Score one or more sessions |
| `GET /health` | `status`, `model_loaded`, `model_uri`, `model_version` |
| `GET /metrics` | Prometheus metrics |
| `POST /reload` | Load the current `@champion` without a restart; needs header `X-Reload-Token` when `RELOAD_TOKEN` is set |

Request (a batch of sessions; field names and spelling as in the UCI file, `extra="forbid"`):

```json
{
  "sessions": [{
    "Administrative": 2, "Administrative_Duration": 64.0,
    "Informational": 0, "Informational_Duration": 0.0,
    "ProductRelated": 30, "ProductRelated_Duration": 1100.5,
    "BounceRates": 0.01, "ExitRates": 0.03, "PageValues": 12.4, "SpecialDay": 0.0,
    "Month": "Nov", "OperatingSystems": 2, "Browser": 2, "Region": 1, "TrafficType": 2,
    "VisitorType": "Returning_Visitor", "Weekend": false
  }],
  "threshold": 0.36
}
```

`threshold` is optional (default `DECISION_THRESHOLD` = 0.36, the F1-optimal threshold from `09_fine_tuning.ipynb`). The plan's optional `true_label` field was not added: the simulator's drifted sessions have no valid labels.

Response:

```json
{
  "model_uri": "models:/purchase-intent-stacking@champion",
  "model_version": "1",
  "threshold": 0.36,
  "predictions": [{"probability": 0.73, "will_purchase": true}]
}
```

Errors: invalid input → **422** with FastAPI's field-by-field message; more than `MAX_BATCH_SIZE` sessions → 413; no model loaded → 503; model failure → 500.

Prometheus metrics: `purchase_predictions_total{predicted_label}`, `purchase_prediction_probability` (histogram), `purchase_model_loaded`, `purchase_model_info{model_uri,model_version}`, `purchase_predict_errors_total{reason}`, `purchase_model_reloads_total{status}`, `purchase_prediction_db_write_errors_total`.

## Database tables (PostgreSQL)

| Table | Created by | Written by | Read by |
|---|---|---|---|
| `predictions` | API at start-up (`api/db.py`) | API, one row per scored session | monitor (F) |
| `monitoring_metrics` | `monitoring/postgres/monitoring.sql` on a new volume | monitor (F), one row per window with ≥ 100 sessions | Grafana (G) |
| `drift_runs`, `drift_features` | monitor (`src/drift_monitor.py`) | monitor (F), one row per check / per feature | audit |

- `predictions`: `id`, `created_at`, `request_id`, `model_version`, the 17 feature columns, `probability`, `threshold`, `will_purchase`.
- `monitoring_metrics`: `id`, `window_start`, `window_end`, `dataset_drift`, `drift_share`, `drift_threshold`, `sample_count`, `n_reference`, `n_drifted`, `engine`, `accuracy`, `f1`, `model_version`, `data_source`, `created_at`. `accuracy` and `f1` stay NULL because the logged predictions carry no purchase labels.
- Grafana reads through the `grafana_reader` role (SELECT only).
- Init scripts run only on an empty volume: after a schema change, run `docker compose down -v`.

## Model registry and flows

| Item | Value |
|---|---|
| MLflow experiment | `purchase-intent` (7 runs: baseline, logistic regression, random forest, XGBoost, KNN, LightGBM, stacking) |
| Registered model | `purchase-intent-stacking` (plan: `online-shoppers-clf`) |
| Production pointer | alias `champion` (no stages) |
| API loads | `models:/purchase-intent-stacking@champion`, overridable with `MODEL_URI` (CI uses a local test registry) |
| Training flow | Prefect flow `purchase-intent-training`, deployment `purchase-intent-training/retrain` |
| Monitoring flow | Prefect flow `drift-monitoring` |
| Drift rule | Retrain when the share of drifted features ≥ `DRIFT_SHARE_THRESHOLD` (0.3, i.e. 6 of 17); 60-minute cooldown |
| Closing the loop | After registering a new champion, the training flow calls `API_RELOAD_URL` (`http://api:8000/reload`) |

## Environment variables

`.env.example` is committed; `.env` is git-ignored and holds real passwords.

| Variable | Used by | Default / note |
|---|---|---|
| `POSTGRES_USER`, `POSTGRES_DB`, `POSTGRES_PASSWORD` | postgres, api, monitor | password required |
| `GRAFANA_DB_PASSWORD` | postgres, grafana | password of `grafana_reader`, required |
| `GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD` | grafana | `admin` / required (plan: `GF_SECURITY_ADMIN_PASSWORD`, set from this) |
| `MLFLOW_TRACKING_URI` | trainer, retrain, api, monitor | `http://mlflow:5000` in compose |
| `MODEL_URI` | api | `models:/purchase-intent-stacking@champion` (plan: `MODEL_NAME` + `MODEL_ALIAS`) |
| `DATABASE_URL` | api, monitor | `postgresql+psycopg://…@postgres:5432/…` in compose |
| `DECISION_THRESHOLD`, `MAX_BATCH_SIZE` | api | 0.36, 1000 |
| `RELOAD_TOKEN`, `API_RELOAD_URL` | api, retrain | shared secret for `/reload`; reload URL |
| `PREDICTION_API_URL` | frontend, simulator | `http://api:8000/predict` (plan: `API_URL`) |
| `PREFECT_API_URL` | trainer, retrain, monitor | `http://prefect:4200/api` |
| `DRIFT_SHARE_THRESHOLD` | monitor | 0.3 (plan: `DRIFT_THRESHOLD`) |
| `DRIFT_WINDOW_MINUTES`, `DRIFT_MIN_ROWS`, `MONITOR_INTERVAL_MINUTES`, `RETRAIN_COOLDOWN_MINUTES` | monitor | 10, 100, 5, 60 |

## Branches and pull requests

- Branch names: `feat/`, `fix/`, `test/`, `ci/` or `docs/` plus a short description, e.g. `feat/training-flow`.
- `main` is protected: one approving review and the `tests` check are required, also for admins.
- Merge with a merge commit or rebase; squash merge is disabled in the repository settings.
- Reviews rotate downstream: A→B→C→D→E→F→G→A.
