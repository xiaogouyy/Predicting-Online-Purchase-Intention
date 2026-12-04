# Predicting Online Purchase Intention: an MLOps pipeline

**INSY 684 · Fall 2026 · Group 3 · McGill University**

[![CI](https://github.com/xiaogouyy/Predicting-Online-Purchase-Intention/actions/workflows/ci.yml/badge.svg)](https://github.com/xiaogouyy/Predicting-Online-Purchase-Intention/actions/workflows/ci.yml)
[![CD](https://github.com/xiaogouyy/Predicting-Online-Purchase-Intention/actions/workflows/cd.yml/badge.svg)](https://github.com/xiaogouyy/Predicting-Online-Purchase-Intention/actions/workflows/cd.yml)

An online retailer wants to know, from how a visitor browses, whether a session will end in a purchase. We trained that model in INSY 674. In this project we put it into production: one `docker compose up` trains and registers the model, serves it behind an API and a web form, logs every prediction, checks the incoming data for drift, retrains when drift appears, and shows all of it in Grafana with alerts. CI tests every pull request, and CD publishes the images to GitHub Container Registry.

| | |
|---|---|
| **Data** | [UCI Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset): 12,330 sessions, 17 features, target `Revenue` (15.5% buy) |
| **Model** | Stacking ensemble (random forest, XGBoost, KNN, LightGBM), registered as `purchase-intent-stacking@champion` |
| **Stack** | Prefect · MLflow · FastAPI · Flask · PostgreSQL · Evidently · Prometheus · Grafana · GitHub Actions · GHCR |
| **Run it** | `cp .env.example .env`, set three passwords, `docker compose up -d --build` ([Quick start](#quick-start)) |

## Contents

1. [Team](#team)
2. [Problem and model](#problem-and-model)
3. [Architecture](#architecture)
4. [Quick start](#quick-start)
5. [Demo: drift, alert and automatic retraining](#demo-drift-alert-and-automatic-retraining)
6. [Components](#components): data, training, API, frontend, drift monitoring, observability, CI/CD
7. [Tests](#tests)
8. [Repository structure](#repository-structure)
9. [How we worked](#how-we-worked)
10. [Limitations](#limitations)

## Team

Each member owned one stage of the pipeline, delivered it through pull requests, and reviewed the next member's pull requests (A→B→C→D→E→F→G→A).

| | Member | GitHub | Role | Main pull requests |
|---|---|---|---|---|
| A | Yangyang Liu | [@xiaogouyy](https://github.com/xiaogouyy) | Lead, platform integration: compose stack, PostgreSQL, architecture, contract, README, release | #45, #46, #47 |
| B | Weiwei Xu | [@weiweicathy](https://github.com/weiweicathy) | Data and CI/CD: shared schema, validation, split, GitHub Actions, GHCR | #25–#29, #33 |
| C | Yanjie Gu | [@YanjieGu20](https://github.com/YanjieGu20) | Training pipeline: Prefect flow, MLflow experiments and registry, retraining deployment | #22, #32 |
| D | Yidi Mo | [@hazelmok704-cloud](https://github.com/hazelmok704-cloud) | Model API: FastAPI, registry loading, prediction logging, `/metrics`, `/reload`, integration test | #24, #30, #31, #34–#37 |
| E | Vincent Wang | [@VincentWang35](https://github.com/VincentWang35) | Frontend and traffic: Flask form, normal/drift traffic simulator, data preparation script | #21, #39 |
| F | Yorkin Ma | [@Yorkinpp](https://github.com/Yorkinpp) | Drift monitoring and retraining: Evidently checks, monitoring flow, retraining trigger; first API version | #23, #38, #41 |
| G | Eric Sun | [@Eric0730-04](https://github.com/Eric0730-04) | Observability: Prometheus, Grafana dashboard and alerts as code, monitoring evidence | #40 |

## Problem and model

**Business question.** Which browsing sessions are likely to end in a purchase? Marketing and CRM teams use the ranking to study high-intent sessions and plan follow-up after the visit. The features describe a whole session, so the model scores a session after it ends, not during the visit.

**Model.** In INSY 674 we compared six model families and tuned four of them. The final model stacks tuned random forest, XGBoost, KNN and LightGBM under a logistic regression. Its decision threshold, 0.36, maximises F1 on out-of-fold predictions.

| | Value |
|---|---|
| Cross-validated average precision (3 × 5 folds) | 0.757 ± 0.013 |
| Test average precision / ROC-AUC | 0.763 / 0.938 |
| Majority-class baseline, average precision | 0.156 |

`PageValues` carries most of the signal: without it, cross-validated average precision falls to 0.38. Intended use, metrics and limits are in the [model card](docs/model_card.md); the full model comparison and tuning are in [08_model_comparison.ipynb](notebooks/08_model_comparison.ipynb) and [09_fine_tuning.ipynb](notebooks/09_fine_tuning.ipynb).

## Architecture

Every box is a file or a `docker-compose.yml` service on `main`. The interfaces between them (ports, request and response, tables, names, environment variables) are fixed in [docs/contract.md](docs/contract.md); the diagram and the request flow are also in [docs/architecture.md](docs/architecture.md).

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

**How it runs.** On the first start, `trainer` downloads and validates the data, trains seven models, checks the best one beats the baseline and registers it as `@champion`. The `api` loads the champion and logs every scored session to PostgreSQL. Every five minutes, `monitor` compares the latest sessions with the training data; if 30% or more of the 17 features drift, it starts the `retrain` deployment, which registers a new champion and tells the API to reload it. Prometheus scrapes the API, and Grafana combines those metrics with the drift results.

## Quick start

**You need** Docker Desktop (give it about 8 GB of memory) and Git. Python is only needed for the traffic simulator and the tests.

```bash
git clone https://github.com/xiaogouyy/Predicting-Online-Purchase-Intention.git
cd Predicting-Online-Purchase-Intention
cp .env.example .env
```

Open `.env` and set `POSTGRES_PASSWORD`, `GRAFANA_DB_PASSWORD` and `GRAFANA_ADMIN_PASSWORD`: three different values, letters and digits only. `.env` is git-ignored. Then start everything:

```bash
docker compose up -d --build     # first start: about 5 minutes (builds images, trains, registers v1)
docker compose ps -a             # every service running and healthy; trainer "Exited (0)" when done
```

| Service | Open | What you see |
|---|---|---|
| Web form | http://localhost:5001 | Enter a session, see its purchase probability and the predicted label |
| API docs | http://localhost:8000/docs | Try `/predict`, `/health`, `/metrics`, `/reload` |
| MLflow | http://localhost:5050 | Experiment `purchase-intent`, registered model with `@champion` |
| Prefect | http://localhost:4200 | Flow runs; deployments `retrain` and `every-5-minutes` |
| Prometheus | http://localhost:9090/targets | Target `purchase-api` is up |
| Grafana | http://localhost:3000 | Dashboard *Purchase intent · Operations* and 7 alert rules (view without login; admin: `admin` / your `.env` password) |

**Stop.** `docker compose down` keeps the data (models, predictions, monitoring history). `docker compose down -v` deletes it, for a fresh start; the next `up` trains again. After changing a password in `.env`, use `down -v`, because PostgreSQL stores the passwords only when its volume is first created.

**Troubleshooting.** Port 5000 is not used on the host because macOS AirPlay Receiver holds it, so MLflow is on 5050. If a service is unhealthy, `docker compose logs <service>` shows why.

## Demo: drift, alert and automatic retraining

With the stack running, send normal traffic and then drifted traffic from the held-out test set (Python 3.11+ with `pip install -r requirements/base.txt`):

```bash
python -m frontend.traffic --mode normal --requests 200 --rps 5 --seed 42
python -m frontend.traffic --mode drift  --requests 200 --rps 5 --seed 42
```

The monitor checks every five minutes. To check right away:

```bash
docker compose exec monitor prefect deployment run 'drift-monitoring/every-5-minutes'
```

**What we measured** on 4 December 2026, from a clean `docker compose down -v && docker compose up`:

| Step | Result |
|---|---|
| Training | 7 runs logged; stacking CV average precision 0.753 > baseline 0.156; registered as version 1, alias `champion` |
| Serving | `/health` ok with model v1; valid session → 200; `ExitRates = 5` → 422 with the field named |
| Drift traffic | 200 / 200 requests succeeded, mean latency 57 ms, 200 rows in `predictions` |
| Drift check | 11 of 17 features drifted (share 0.65 > threshold 0.30), engine Evidently; one row in `monitoring_metrics` |
| Retraining | Run started by the monitor; version 2 registered as `champion`; API reloaded it (`/health` → version 2) without a restart |
| Cooldown | The next scheduled check still saw drift but did not retrain again (60-minute cooldown) |
| Alert | Grafana "Data drift detected" firing; the other six rules normal |

![Web form: sample session scored at 59.3%, purchase predicted](docs/screenshots/web-form.png)

*The web form with the pre-filled sample session: a purchase probability of 59.3% is above the 36% decision threshold, so a purchase is predicted.*

![Grafana before the drift traffic: API up, champion ready, awaiting monitor](docs/screenshots/grafana-start.png)

*Grafana right after startup and one prediction from the web form: the API is up and the champion ready, and no drift check has run yet ("Awaiting monitor").*

![Grafana with normal traffic: 1.58 req/s, 0% errors, NO DRIFT](docs/screenshots/grafana-normal.png)

*Grafana during normal traffic (`--mode normal`): about 1.6 requests per second, no errors, and the scheduled check found 3 of 17 features drifted (share 0.18, green), below the 0.30 threshold (yellow), so "No drift" and no retraining.*

![Grafana: API up, champion ready, latest window DRIFT](docs/screenshots/grafana-drift.png)

*Grafana after the drift traffic: the API is up and the champion ready; the share of drifted features (green) is far above the threshold (yellow).*

![MLflow: purchase-intent-stacking, champion is version 2](docs/screenshots/mlflow-registry.png)

*MLflow Model Registry after retraining: the `champion` alias moved to version 2.*

![Prefect: four completed flow runs](docs/screenshots/prefect-runs.png)

*Prefect: initial training, two monitoring checks and the retraining run, all completed.*

G also ran the full cycle normal → drift → recovery on a schedule: 3/17 features drifted for normal traffic, 11/17 for drift traffic, and 3/17 again after recovery, with the alert going Normal → Firing → Normal. That evidence, with dashboards and raw observations, is in [docs/monitoring/scheduled-20261204](docs/monitoring/scheduled-20261204/README.md).

## Components

### Data and shared schema (B)

- [src/data_validation.py](src/data_validation.py) downloads the UCI file, checks its SHA-256, validates it, removes 125 exact duplicates and makes a stratified 80/20 split (`random_state=42`): 9,764 training and 2,441 test sessions in `data/processed/`. The training flow calls it, so nobody downloads the data by hand. Details: [data/README.md](data/README.md).
- [notebooks/schema.py](notebooks/schema.py) defines the 17 input features once: names, types, ranges and allowed categories. Training, the API, the frontend, the simulator and the drift monitor all import it. A contract test checks that the API accepts exactly these fields.
- [notebooks/preprocessing.py](notebooks/preprocessing.py) turns raw records (CSV rows, form fields, database rows) into validated model input; the learned steps (log transform, scaling, one-hot encoding) stay inside the model pipeline, [notebooks/session_preprocessing.py](notebooks/session_preprocessing.py), so they are fitted on training data only.

### Training pipeline: Prefect and MLflow (C)

[src/training_flow.py](src/training_flow.py) is the Prefect flow `purchase-intent-training`. Each step is a task:

1. `prepare_data`: download, validate, split (retried if the download fails).
2. `train_model`: seven runs in the MLflow experiment `purchase-intent` (majority-class baseline, logistic regression, random forest, XGBoost, KNN, LightGBM, stacking), each with its parameters, 5-fold cross-validated average precision and ROC-AUC, and the fitted pipeline.
3. `check_baseline`: the stacking model must beat the baseline, or the flow stops before registering anything.
4. `register_model`: registers `purchase-intent-stacking` and moves the alias `champion` to the new version (aliases, not the deprecated stages).
5. `reload_api`: calls `POST /reload` so the API serves the new version.

The same flow is served as the deployment `purchase-intent-training/retrain`, which the drift monitor starts. Model code is in [src/train_mlflow.py](src/train_mlflow.py); the tuned hyperparameters are in [configs/training.yaml](configs/training.yaml). In compose, MLflow stores runs in SQLite and model files in a volume, and serves the artifacts itself, so other containers only need its URL.

| Run (5-fold CV on the training set) | Average precision | ROC-AUC |
|---|---|---|
| logistic_regression | 0.682 ± 0.011 | 0.916 |
| random_forest | 0.753 ± 0.025 | 0.932 |
| xgboost | 0.754 ± 0.025 | 0.934 |
| knn | 0.657 ± 0.012 | 0.902 |
| lightgbm | 0.750 ± 0.025 | 0.933 |
| **stacking** (registered) | **0.754 ± 0.026** | **0.933** |

![MLflow runs of the purchase-intent experiment](docs/mlflow/runs_table.png)

### Prediction API (D)

[api/](api/) is a FastAPI service. At start-up it loads `models:/purchase-intent-stacking@champion` (`MODEL_URI` overrides it; CI uses a local test registry).

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Score one or more sessions; returns probability and label per session, model version and threshold |
| `GET /health` | Whether a model is loaded, and which version |
| `GET /metrics` | Prometheus metrics: request rate and latency, predictions by label, probability histogram, errors by reason, model loaded and version, reloads, database write errors |
| `POST /reload` | Load the current champion without a restart (header `X-Reload-Token` when `RELOAD_TOKEN` is set) |

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{"sessions": [{
  "Administrative": 2, "Administrative_Duration": 64.0, "Informational": 0, "Informational_Duration": 0.0,
  "ProductRelated": 30, "ProductRelated_Duration": 1100.5, "BounceRates": 0.01, "ExitRates": 0.03,
  "PageValues": 12.4, "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2, "Browser": 2,
  "Region": 1, "TrafficType": 2, "VisitorType": "Returning_Visitor", "Weekend": false}]}'
# {"model_uri":"models:/purchase-intent-stacking@champion","model_version":"1","threshold":0.36,
#  "predictions":[{"probability":0.59,"will_purchase":true}]}
```

Invalid input (a missing or unknown field, a rate above 1, an unknown month) gets **422** with the field and the reason; too many sessions get 413; no model loaded gets 503. Every scored session is written to the `predictions` table, one column per feature, which the drift monitor reads. Details: [api/README.md](api/README.md).

### Web frontend and traffic simulator (E)

- **Frontend** ([frontend/app.py](frontend/app.py)): a Flask page with all 17 fields, pre-filled with an example session (drop-downs for month and visitor type), that calls the API and shows the purchase probability as a percentage with the predicted label. If the API rejects the input or cannot be reached, the page says so instead of failing. It runs in its own container on port 5001.
- **Traffic simulator** ([frontend/traffic.py](frontend/traffic.py)): replays held-out test sessions against the API. `--mode drift` shifts nine features (more pages and time, higher bounce and exit rates, `PageValues` × 0.1, all new visitors, all weekend); `--requests`, `--rps` and `--seed` set the volume, rate and sample. Each run writes a request log and a summary to `results/traffic/`. Details: [frontend/README.md](frontend/README.md).

### Drift monitoring and retraining (F)

[src/drift_monitor.py](src/drift_monitor.py) is the Prefect flow `drift-monitoring`, served by the `monitor` container every 5 minutes:

1. Read the sessions logged in the last 10 minutes (at most the newest 500; fewer than 100 → no decision).
2. Compare each of the 17 features with the training split using Evidently's data-drift tests ([src/drift.py](src/drift.py)); if Evidently cannot run, the same tests run in scipy and the row records which engine ran.
3. Write the window to `monitoring_metrics` (for Grafana) and the per-feature results to `drift_runs` and `drift_features`.
4. If at least 30% of the features drifted (6 of 17), start the `retrain` deployment, at most once per 60 minutes.

The decision uses the share of drifted features, not one feature, because one test in 17 can fail by chance. `accuracy` and `f1` stay empty: logged predictions have no purchase labels, and the original labels are not valid for drifted sessions. Thresholds and windows are set in `.env` (`DRIFT_SHARE_THRESHOLD`, `MONITOR_INTERVAL_MINUTES`, …).

### Observability: Prometheus and Grafana (G)

Prometheus scrapes `api:8000/metrics` every 10 seconds. Grafana's data sources, dashboard and alert rules are provisioned from files in [monitoring/](monitoring/), so they exist on a fresh start without any clicking. Grafana reads PostgreSQL through a read-only role.

The dashboard *Purchase intent · Operations* shows API availability, model readiness, request rate by status, p50/p95 latency, errors, predictions, mean predicted probability, drift share against the threshold and monitoring freshness.

| Alert rule | Fires when |
|---|---|
| Prediction API unavailable | Prometheus cannot scrape the API for 30 s |
| Champion model not loaded | `purchase_model_loaded` below 1 for 1 min |
| Prediction server error rate | More than 5% of `/predict` calls return 5xx |
| Prediction latency | p95 above 1 second for 1 min |
| Prediction logging failed | Database write errors increase |
| Data drift detected | The latest monitoring window has `dataset_drift = true` |
| Monitoring window missing or stale | No window written for 10 minutes |

Details, thresholds and how to change the dashboard: [monitoring/README.md](monitoring/README.md).

### CI/CD: GitHub Actions and GHCR (B)

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on every pull request to `main` and every push to `main`:

| Job | What it does |
|---|---|
| `lint` | `ruff check` (rules in [pyproject.toml](pyproject.toml)) |
| `tests` | All unit tests with coverage; reports uploaded as an artifact and summarised in the run |
| `api-integration` | Builds the API image, starts it with PostgreSQL and a test registry, sends real HTTP requests; then starts real Prometheus and Grafana with our configuration and checks scraping, data sources and the drift alert going Normal → Firing → Normal |

`main` is protected: a pull request needs the checks to pass and one approving review, also for admins. Squash merging is disabled so every commit stays in the history.

[.github/workflows/cd.yml](.github/workflows/cd.yml) runs after CI succeeds on `main`. It builds every Dockerfile in `docker/` and pushes the images with the built-in `GITHUB_TOKEN`, tagged `latest` and `sha-<commit>`:

```bash
docker pull ghcr.io/xiaogouyy/predicting-online-purchase-intention-api:latest        # api, frontend
docker pull ghcr.io/xiaogouyy/predicting-online-purchase-intention-training:latest   # mlflow, prefect, trainer, retrain, monitor
```

## Tests

| Requirement | Test file | What it checks |
|---|---|---|
| Data validation | [tests/unit/test_schema.py](tests/unit/test_schema.py), [test_data_split.py](tests/unit/test_data_split.py) | Missing or extra columns, wrong types, out-of-range values and unknown categories are rejected; split is 80/20, stratified, without overlap or lost rows |
| Preprocessing | [tests/unit/test_preprocessing.py](tests/unit/test_preprocessing.py), [test_preprocessing_edges.py](tests/unit/test_preprocessing_edges.py) | Known input gives the expected features; zero activity, missing values and unseen categories are handled |
| Model beats baseline | [tests/unit/test_baseline.py](tests/unit/test_baseline.py), [test_training_flow.py](tests/unit/test_training_flow.py) | The model must beat the majority-class baseline; a model that loses is not registered |
| Sensible predictions | [tests/unit/test_api_sensible_predictions.py](tests/unit/test_api_sensible_predictions.py) | Probabilities in [0, 1], stable for the same input, and higher `PageValues` raises the purchase probability |
| Drift detection | [tests/unit/test_drift.py](tests/unit/test_drift.py), [test_drift_monitor.py](tests/unit/test_drift_monitor.py) | Injected drift is detected, normal data is not, and drift starts exactly one retraining request (mocked) |
| Integration | [tests/integration/test_api_container.py](tests/integration/test_api_container.py), [test_observability.py](tests/integration/test_observability.py) | Real API container: health, prediction, 422 on bad input, rows in PostgreSQL; real Prometheus and Grafana |

Other unit tests cover API validation, metrics, reload and logging, the frontend and simulator, the model factory and the decision threshold: 247 tests in 20 files, 76% line and branch coverage. They use small synthetic data, so they need no download, model or server:

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.11+
pip install -r requirements/dev.txt
ruff check .
python -m pytest                                       # integration tests are skipped without running services
```

On macOS, LightGBM needs OpenMP: `brew install libomp`.

## Repository structure

```
.
├── docker-compose.yml       the whole stack: 10 services, one command
├── .env.example             settings and passwords to copy into .env (git-ignored)
├── pyproject.toml           pytest, coverage and ruff settings
├── requirements/            base.txt (everything to run), dev.txt (+ tests, lint), verification.txt (G's replay helper)
├── docker/                  api.Dockerfile (api, frontend), training.Dockerfile (mlflow, prefect, trainer, retrain, monitor)
├── .github/                 CI and CD workflows, pull request template
│
├── src/                     pipeline code
│   ├── data_validation.py   download, validate, split                 (B)
│   ├── train_mlflow.py      models, MLflow logging and registration    (C)
│   ├── training_flow.py     Prefect training flow and retrain deployment (C)
│   ├── drift.py             drift tests (Evidently, scipy fallback)    (F)
│   ├── drift_monitor.py     Prefect monitoring flow and retraining trigger (F)
│   └── train.py, evaluate.py, model_pipeline.py   final model of notebook 09 as scripts
├── api/                     FastAPI prediction service                 (D)
├── frontend/                Flask web form and traffic simulator      (E)
├── monitoring/              Prometheus, Grafana provisioning, dashboard, alerts, Postgres init (G)
├── configs/training.yaml    tuned hyperparameters
├── notebooks/               INSY 674 analysis (01–09) and the shared schema and preprocessing modules
├── tests/                   unit/ (20 files) and integration/ (API container, observability)
├── docs/                    architecture, contract, model card, screenshots, monitoring evidence
├── data/                    not committed; filled by the training flow (see data/README.md)
└── results/                 notebook outputs and traffic logs
```

## How we worked

- **Waterfall with contracts.** We froze the interfaces first ([docs/contract.md](docs/contract.md)), then worked in six stages: design, data and training, serving, monitoring, integration, documentation. Downstream members built against the contract with mock data until the upstream piece was merged.
- **Branches and pull requests.** One change per branch (`feat/`, `fix/`, `test/`, `ci/`, `docs/`), never a direct push to `main`. Each pull request says what changed and how it was tested ([template](.github/pull_request_template.md)) and is reviewed by the next member in the chain, who uses that code.
- **Merging.** CI must pass and one reviewer must approve; merge commits only, no squash.
- **Integration fixes found by running the full stack** (PRs #45, #46): a dependency release that broke FastAPI (pinned), a project path containing a colon that broke Docker bind mounts (long mount syntax), and a Postgres init script that was not executable.

## Limitations

- **`PageValues` may leak.** It is the value of pages seen before a transaction, possibly computed over the same period. The no-`PageValues` model (average precision 0.38) is the conservative estimate.
- **The drift is synthetic.** The simulator shifts inputs on purpose; real drift would be gradual. Retraining uses the same UCI data, so it refreshes the model but cannot learn the new behaviour; in production the retraining set would include recent labelled sessions.
- **No live labels.** The API does not see purchases, so we monitor input drift, not accuracy or F1.
- **Single machine.** The stack runs on one Docker host with SQLite for MLflow; production would use a managed database and object storage.

## References

1. Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31, 6893–6908.
2. Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q
