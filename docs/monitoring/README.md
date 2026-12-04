# Component G: normal and drift verification

**Latest:** [scheduled F/G integration on December 4](scheduled-20261204/README.md)
verifies the automatic monitor, database writes, alerts, retraining and reload.
The report below preserves the original December 3 one-off verification.

Verified locally on **3 December 2026 (America/Toronto)** using the running Compose
stack, the project's standard Prefect training flow, and MLflow's registered
`purchase-intent-stacking@champion` version 1. Requests were served by the real API
and logged in PostgreSQL; these screenshots do not use the CI alert-test fixture.

| Scenario | API successes | Mean client latency | Drifted features | Share | F threshold | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Normal test-set replay | 200 / 200 | 68.229 ms | 3 / 17 | 17.65% | 30% | No dataset drift |
| Synthetic drift replay | 200 / 200 | 70.882 ms | 11 / 17 | 64.71% | 30% | Dataset drift; Grafana alert firing |

Both rounds used the same held-out CSV, seed 42, sampling with replacement, and a
limit of 2 request starts/second. Client mean latency differs from Prometheus p95;
the dashboard request rate uses a 2-minute moving window. See
[normal summary](normal-traffic-summary.json), [drift summary](drift-traffic-summary.json),
[normal measured window](normal-window.json) and [drift measured window](drift-window.json).

The Grafana PostgreSQL data source read each saved result. `engine` is explicitly
`evidently`, using Evidently 0.7.23/pandas 2.3.3 in an isolated verification
environment. The one-off [verification helper](../../monitoring/record_window.py)
called the reviewed F module from PR #38 (`aa23d5b`); it did not implement or claim
F's scheduled writer/retraining flow, which was not available during this historical run. Metrics were computed from the
actual API prediction rows in each exact request window, with 9,764 reference
training sessions. No original Revenue labels were reused after feature shifts.
Accuracy and F1 remain NULL because observed ground truth is not logged by the API.

The screenshots preserve the observed browser size. API panels use fixed evidence
time ranges so completed traffic can be inspected after the round ends; the alert
list/details show live alert state. Screenshots and source configuration are
versioned together.

## Normal traffic

The API is up, the champion is ready, and the request/latency metrics are present.

![Normal API metrics](normal-dashboard.jpg)

The latest measured normal window reports **NO DRIFT**; the 3 individually flagged
features are below the dataset threshold, so normal does not mean zero statistical
variation.

## After synthetic drift

The API continues serving successfully while the measured drift verdict changes.

![API metrics after drift](drift-dashboard.jpg)

The measured drift-share curve crosses its 30% threshold, while the prediction
distribution also changes.

![Measured feature drift and prediction distribution](drift-share.jpg)

The native Grafana rule evaluates the persisted result and reaches **Firing** after
its pending period. At the captured check, all other six rule evaluations were
healthy and inactive; see [recorded rule states](drift-alert-states.json).

![Native Grafana drift alert firing](drift-alert.jpg)

## Reproduce / checks

Follow [monitoring setup and the F/G contract](../../monitoring/README.md). The
inputs, configuration hashes and request-log hashes are recorded in
[verification metadata](verification.json); local absolute source paths have been
normalized in the published traffic summaries.

- `docker compose up -d --build`: standard training completed, API/frontend healthy.
- `promtool check config`: valid Prometheus configuration.
- Ruff: passed. Local standard suite: 221 passed, 6 integration skips when URLs are unset.
- Real-service observability integration: 2 passed, including native **Normal → Firing → Normal**.
- All 17 saved panel queries executed through Grafana successfully.
- `grafana_reader`: SELECT permitted; INSERT, UPDATE and DELETE denied.

The CI job repeats scraping, datasource/dashboard provisioning, panel queries and
alert transitions with disposable containers on every PR. This historical report
validates the one-off measured replay; the December 4 report above adds scheduled
persistence, actual automatic retraining and API reload. Ground-truth metrics
remain unavailable without observed purchase labels.
