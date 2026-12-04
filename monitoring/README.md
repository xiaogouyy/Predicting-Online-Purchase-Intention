# Observability (component G)

Prometheus scrapes the prediction API every 10 seconds. Grafana automatically loads two
data sources, a versioned operations dashboard and seven alert rules. API metrics come
from Prometheus; measured Evidently window results come from PostgreSQL.

```mermaid
flowchart LR
    T[Frontend / traffic simulator] -->|POST /predict| API[Model API]
    API -->|predictions| DB[(PostgreSQL)]
    P[Prometheus] -->|scrape /metrics| API
    G[Grafana dashboard + alerts] -->|PromQL| P
    G -->|read monitoring_metrics| DB
    F[F: scheduled Prefect monitor] -->|monitoring_metrics + audit rows| DB
    DB -->|recent predictions| F
    F -->|drift + cooldown| R[C: retrain deployment]
    R -->|new champion + reload| API
```

## Start and stop

From the repository root, copy `.env.example` to `.env` and set three different,
URL-safe local passwords (`POSTGRES_PASSWORD`, `GRAFANA_DB_PASSWORD`,
`GRAFANA_ADMIN_PASSWORD`). Keep `.env` out of Git. Then:

```bash
docker compose up -d --build
docker compose ps -a
```

The first start trains and registers the champion through C's Prefect flow; allow
several minutes. Subsequent starts reuse the registered model and persistent data.
The `monitor` service checks every 5 minutes, writes measured windows automatically,
and requests C's retraining deployment on drift, with a 60-minute cooldown.
Evidently 0.7.23 and pandas 2 are constrained together so the normal stack runs
the actual Evidently adapter; F retains its explicitly labelled SciPy fallback.

| Service | Local URL |
| --- | --- |
| Frontend | http://localhost:5001 |
| Model API / metrics | http://localhost:8000/docs / http://localhost:8000/metrics |
| Prometheus targets | http://localhost:9090/targets |
| Operations dashboard | http://localhost:3000/d/purchase-intent-operations |
| Grafana alert rules | http://localhost:3000/alerting/list |
| MLflow / Prefect | http://localhost:5000 / http://localhost:4200 |

Grafana permits local read-only viewing. Sign in with `GRAFANA_ADMIN_USER` (default
`admin`) and your `.env` password to inspect administration settings. Its PostgreSQL
data source uses a separate `grafana_reader` role with SELECT privileges.

```bash
docker compose down       # retains predictions, metrics, models and monitoring history
docker compose down -v    # deletes this Compose project's persisted data; use only for a fresh demo
```

## Dashboard and alerts as code

`grafana/dashboards/purchase-intent.json` is the provisioned dashboard. It shows
API availability, model readiness, request rate, p50/p95 latency, server errors,
prediction classes/probabilities, drift share and threshold, monitoring freshness,
window provenance, and labelled model performance when labels exist.

Edit `generate_config.py`, run `python monitoring/generate_config.py`, commit the
generated JSON, then restart Grafana. File provisioning makes these resources
reproducible; dashboard changes in the UI do not replace their committed source.
See [Grafana provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/)
and [alert file provisioning](https://grafana.com/docs/grafana/latest/alerting/set-up/provision-alerting-resources/file-provisioning/).

| Native Grafana rule | Condition | Pending period |
| --- | --- | --- |
| Prediction API unavailable | Prometheus `up` is 0 or absent | 30 seconds |
| Champion model not loaded | `purchase_model_loaded` is below 1 or absent | 1 minute |
| Prediction server error rate | More than 5% 5xx among `/predict` calls, with at least 10 calls in 2 minutes | 1 minute |
| Prediction latency | p95 above 1 second | 1 minute |
| Prediction logging failed | DB-write-error counter increases over 2 minutes | immediate |
| Data drift detected | Latest persisted `dataset_drift` is true | 20 seconds |
| Monitoring window missing or stale | No window, or latest `window_end` is over 10 minutes old | 1 minute |

Rules evaluate every 10 seconds and appear in Grafana's alert UI and dashboard alert
list. No email/webhook destination is configured by this change. A quiet API does
not count as high error rate. Missing monitoring rows display `AWAITING MONITOR`,
and the freshness rule alerts; missing metrics are never presented as a measured
no-drift result. Time windows use UTC in the database and the browser timezone in Grafana.
Dashboard metrics respect its selected time range; the native alert-state list
always shows live evaluation state, including when inspecting historical traffic.

## Contract with F: persisted window results

`postgres/monitoring.sql` initializes `monitoring_metrics` on a new PostgreSQL
volume. F's scheduled flow from PR #41 writes this exact contract, together with
its `drift_runs` / `drift_features` audit tables. The root Compose file starts that
monitor alongside G's services. PR #41 is merged into main; this G integration
builds on its original implementation and preserves F's authorship.

F inserts one row per sufficiently populated window with the following mapping:

| SQL column | F / meaning |
| --- | --- |
| `window_start`, `window_end` | UTC bounds of the measured prediction window |
| `dataset_drift` | `DriftResult.drift_detected` |
| `drift_share`, `drift_threshold` | `share_drifted`, `threshold` |
| `sample_count`, `n_reference`, `n_drifted` | `n_current`, `n_reference`, `n_drifted` |
| `engine` | Actual engine (`evidently` or explicit `scipy` fallback) |
| `model_version` | Served version(s) in the measured window |
| `data_source` | `live`, or an explicit replay/verification description |
| `accuracy`, `f1` | Nullable measured ground-truth metrics; leave NULL without valid labels |

The identity `id` and `created_at` are assigned by PostgreSQL. Ordering uses
`window_end, id`, so the latest complete window is unambiguous. The API's existing
`predictions` table is untouched. On a pre-existing PostgreSQL volume, an owner
must apply the initialization SQL/reader grants once; entrypoint scripts run only
when the database volume is first initialized.

**Ground truth:** prediction probability is not accuracy. The API does not log
observed Revenue labels, and original labels cease to be valid after synthetic
feature shifts. The performance panel stays empty until F supplies valid labelled
window results; G does not fill it with invented values.

## Verify the scheduled F/G pipeline

Start the full stack, then use the read-only observer below. It sends E's requests
and waits for F to write a result and Grafana to evaluate it. It never inserts or
updates monitoring results.

For a faster demonstration, temporarily use a 30-second schedule and the newest
200 sessions (the production defaults remain 5 minutes / 500 sessions):

```bash
MONITOR_INTERVAL_MINUTES=0.5 DRIFT_MAX_ROWS=200 DRIFT_DATA_SOURCE=scheduled-fg-validation \
  docker compose up -d --no-build monitor
python monitoring/verify_scheduled.py --mode normal --output /tmp/fg-normal
python monitoring/verify_scheduled.py --mode drift --wait-retrain --output /tmp/fg-drift
python monitoring/verify_scheduled.py --mode normal --output /tmp/fg-recovered
```

The drift round waits for the API to serve a new champion version after automatic
retraining/reload. A cooldown can legitimately suppress a second request: run this
on a fresh demo or inspect F's audit before using `--wait-retrain`. The normal
round after drift checks alert recovery. The verifier saves observed rows, audit
decisions, alert states, model versions and traffic summaries.

Restore the normal schedule/settings after the demonstration:

```bash
docker compose up -d --no-build monitor
```

See the [scheduled integration evidence](../docs/monitoring/scheduled-20261204/README.md).

## Original one-off replay evidence

Use E's simulator against the running API. Save each round's exact time bounds:

```bash
python -m frontend.traffic --mode normal --requests 200 --rps 2 --seed 42 --output /tmp/g-normal
python -m frontend.traffic --mode drift  --requests 200 --rps 2 --seed 42 --output /tmp/g-drift
```

The earlier December 3 run used the **one-off verification helper** below before
F's scheduled writer was available. It remains useful for an exact-window diagnosis:

```bash
python -m venv .venv-observability
.venv-observability/bin/pip install -r monitoring/requirements-verification.txt
.venv-observability/bin/python monitoring/record_window.py \
  --start '<started_at_utc from the round summary>' \
  --end '<finished_at_utc from the round summary>' \
  --source normal-api-replay --require-evidently \
  --output docs/monitoring/normal-window.json
```

The helper reads local `.env` credentials without printing them. It needs F's
`src/drift.py` (merge PR #38 first, or pass `--drift-module /path/to/reviewed/drift.py`).
For a second round use its own bounds/source/output. At least 100 logged sessions
are required. The isolated verification requirements use pandas 2 so Evidently's
legacy adapter runs; `--require-evidently` refuses to save a SciPy fallback result.
This command is not a scheduled monitor and never requests retraining.

Allow approximately 30 seconds after a drift row is saved for the next evaluation
and pending period. Capture the dashboard under normal traffic and after drift,
plus the firing alert. The source/engine window panel makes replay provenance
visible. A successful client request alone is not evidence that prediction logging
or drift detection succeeded.

## Verification

CI builds and starts the API with a registered test model and PostgreSQL, then
starts real Prometheus and Grafana using these committed configurations. Integration
tests verify scraping, both data sources, dashboard provisioning and a native
Grafana drift alert's **Normal → Firing → Normal** transition. The CI test sends
normal/drift/recovery requests to the real API, calls F against PostgreSQL, and
checks the real native alert. Only the CI retraining callback is replaced by a spy;
it also verifies the cooldown. Fixture records are removed afterwards. Scheduled
monitoring and actual training/reload are additionally exercised in the local evidence.

`tests/integration/test_observability.py` is skipped unless both `PROMETHEUS_URL`
and `GRAFANA_URL` are set. Do not point the alert-transition test at an active
shared demo while F is writing windows. Standard unit tests and Ruff still run on
every PR. Prometheus's configuration format is documented in its
[official reference](https://prometheus.io/docs/prometheus/latest/configuration/configuration/).
