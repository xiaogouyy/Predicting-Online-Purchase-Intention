# Software architecture

The diagram is written as code (Mermaid), so GitHub renders it and it is reviewed in pull requests like the code it describes. Every box is a file or a `docker-compose.yml` service that exists on `main`; interfaces (ports, tables, names) are listed in [contract.md](contract.md).

```mermaid
flowchart LR
    subgraph DATA["Data (B)"]
        RAW["UCI CSV"] --> DV["src/data_validation.py<br/>checksum, schema, dedupe,<br/>stratified 80/20 split"]
        DV --> SPLIT[("data/processed<br/>train_raw.csv / test_raw.csv")]
        SCHEMA["notebooks/schema.py<br/>17-feature schema<br/>(shared by every component)"]
    end

    subgraph TRAIN["Training (C)"]
        PREFECT["prefect<br/>Prefect server :4200"]
        TRAINER["trainer<br/>training flow, runs once"]
        RETRAIN["retrain<br/>deployment purchase-intent-training/retrain"]
        MLFLOW[("mlflow :5000 (host 5050)<br/>experiment purchase-intent<br/>registry purchase-intent-stacking@champion")]
    end

    subgraph SERVE["Serving (D, E)"]
        API["api :8000<br/>FastAPI /predict /health /metrics /reload"]
        FE["frontend :5001<br/>Flask form"]
        SIM["simulator<br/>frontend/traffic.py<br/>--mode normal | drift"]
    end

    subgraph STORE["Storage (A)"]
        PG[("postgres :5432<br/>predictions<br/>monitoring_metrics<br/>drift_runs, drift_features")]
    end

    subgraph MON["Monitoring (F, G)"]
        MONITOR["monitor<br/>drift-monitoring flow, every 5 min<br/>Evidently / scipy"]
        PROM["prometheus :9090"]
        GRAF["grafana :3000<br/>dashboard + 7 alert rules"]
    end

    subgraph CICD["CI/CD (B)"]
        PR["Pull request"] --> CI["GitHub Actions CI<br/>ruff, pytest,<br/>API + observability integration"]
        CI -->|"required check + 1 review"| MAIN["protected main"]
        MAIN --> CD["CD: build images"] --> GHCR[("ghcr.io")]
    end

    SPLIT --> TRAINER
    SPLIT --> RETRAIN
    PREFECT --- TRAINER
    PREFECT --- RETRAIN
    TRAINER -->|"7 runs, baseline check,<br/>register champion"| MLFLOW
    RETRAIN -->|"new champion"| MLFLOW
    MLFLOW -->|"load @champion"| API
    RETRAIN -->|"POST /reload"| API

    FE -->|"POST /predict"| API
    SIM -->|"POST /predict"| API
    API -->|"one row per session"| PG

    PG -->|"last 10 min of predictions"| MONITOR
    SPLIT -->|"reference"| MONITOR
    MONITOR -->|"window result"| PG
    MONITOR -->|"drift share >= 0.3:<br/>start retrain run"| RETRAIN

    PROM -->|"scrape /metrics every 10 s"| API
    GRAF --> PROM
    GRAF -->|"grafana_reader"| PG
```

## How a request and the retraining loop flow

1. **Training.** On the first `docker compose up`, `trainer` runs the Prefect flow `purchase-intent-training`: prepare data → train 7 models (baseline plus six) and log them to MLflow → check the stacking model beats the baseline → register it as `purchase-intent-stacking` with alias `champion`. Later starts skip this if a champion exists.
2. **Serving.** `api` loads `models:/purchase-intent-stacking@champion` from `mlflow`. The Flask `frontend` and the traffic simulator send sessions to `POST /predict`; the API validates them against the shared schema (invalid input → 422), scores them and writes one row per session to `predictions`.
3. **Metrics.** `prometheus` scrapes the API's `/metrics` (requests, latency, errors, predicted labels, model loaded). `grafana` shows them next to the drift results it reads from PostgreSQL.
4. **Drift.** Every 5 minutes, `monitor` compares the last 10 minutes of logged sessions (at least 100) with the training split and writes one row to `monitoring_metrics`. Grafana's "Data drift detected" alert reads the latest row.
5. **Retraining.** If 30% or more of the 17 features drift, `monitor` starts a run of the `retrain` deployment (at most once per hour). The run registers a new champion and calls `POST /reload`, so the API serves it without a restart.

## Containers and images

| Service | Image (built from) | Owner |
|---|---|---|
| `api`, `frontend` | `docker/api.Dockerfile` → `ghcr.io/xiaogouyy/predicting-online-purchase-intention-api` | D, E |
| `mlflow`, `prefect`, `trainer`, `retrain`, `monitor` | `docker/training.Dockerfile` → `…-training` | C, F |
| `postgres` | `postgres:16` | A |
| `prometheus` | `prom/prometheus:v3.16.0` | G |
| `grafana` | `grafana/grafana:13.3.2` | G |

The simulator is not a long-running service: run `python -m frontend.traffic --mode normal` or `--mode drift` against the running API.
