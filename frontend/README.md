# Flask purchase intent frontend

Component E provides a form for scoring one completed shopping session. Predictions
come from the existing FastAPI service in `api/`. The form uses its request and
response models and the shared feature definitions in `notebooks/schema.py`.

## Run locally

Run these commands from the repository root:

```bash
python -m pip install -r frontend/requirements.txt
python -m frontend.app
```

Open http://127.0.0.1:5001. Port 5001 keeps the page separate from MLflow on 5000
and the prediction API on 8000.

The form can be opened while the API is starting. A successful prediction requires
the API to have loaded the registered champion model. Its `GET /health` response
should have `model_loaded: true`.

## Connect to the prediction API

The default endpoint is `http://127.0.0.1:8000/predict`. To use a different endpoint:

```bash
export PREDICTION_API_URL="http://127.0.0.1:8000/predict"
python -m frontend.app
```

Set the environment variable before starting the page. The address must be
reachable from the machine or container running Flask.

The page sends `{"sessions": [session]}`. The 17 features follow the API's shared
schema. An optional threshold is sent only when supplied; otherwise the API chooses
its configured threshold. The returned purchase probability, class and actual
threshold are displayed together.

The frontend rejects invalid or non-finite inputs before sending them. It handles
connection failures, timeouts, model-unavailable responses and malformed results,
while keeping the entered form values. `GET /health` on port 5001 checks the
frontend process independently of the model service.

## Files

- `app.py`: form handling, shared-schema validation and API requests.
- `templates/index.html`: form and prediction result.
- `static/style.css`: responsive page styling.
- `requirements.txt`: dependencies for this component.

## Traffic simulator (component E)

Keep the API running with a loaded model. Use the same Python environment as the
frontend, and run from the repository root. The default source is
`data/processed/test_raw.csv`, created by the project's data preparation flow.

First replay normal traffic, then run the artificial drift scenario:

```bash
python -m frontend.traffic --mode normal --requests 200 --rps 2 --seed 42
python -m frontend.traffic --mode drift --requests 200 --rps 2 --seed 42
```

Each round sends 200 single-session POST requests directly to the prediction API,
at no more than two request starts per second. Slow inference reduces the rate.
The script runs sequentially and is a demonstration of monitoring traffic, not
a concurrent load benchmark. A round takes at least about 100 seconds.

Normal mode samples CSV rows with replacement. The seed repeats the selected row
sequence when the same source file is used. Drift mode uses the same sampled rows
and applies these changes to a copy:

| Feature | Artificial drift transformation |
| --- | --- |
| Administrative | `2 * original + 5` |
| Administrative_Duration | `2 * original + 120` seconds |
| ProductRelated | `3 * original + 50` |
| ProductRelated_Duration | `3 * original + 1800` seconds |
| BounceRates | `original + 0.25`, capped at 1 |
| ExitRates | `original + 0.35`, capped at 1 and at least the new bounce rate |
| PageValues | `0.1 * original` |
| VisitorType | `New_Visitor` |
| Weekend | `True` |

This is a deliberately artificial input-distribution shift. It does not establish
concept drift or model accuracy. Original Revenue labels do not describe the
modified sessions and are never used to calculate accuracy. Monitoring and any
retraining decision belong to component F; the simulator does not trigger them.

Every session is validated with the API's shared request schema. Only the 17 model
features are sent; `Revenue`, `source_row_id` and the traffic mode never enter the
API payload. Source IDs remain in the local audit log. Without `--threshold`, the
API's configured decision threshold is used.

Options include `--data PATH`, `--url FULL_PREDICT_URL`, `--requests N`, `--rps N`,
`--timeout SECONDS`, `--seed N`, `--threshold VALUE` and `--output NEW_DIRECTORY`.
The URL defaults to `PREDICTION_API_URL` or `http://127.0.0.1:8000/predict`.

Each run prints its output directory under `results/traffic/` and writes:

- `requests.jsonl`: UTC timestamps, mode, source ID, exact payload, HTTP status,
  latency, validated predictions or errors for each completed attempt.
- `summary.json`: start/end times, input SHA-256, seed, attempted/successful/failed
  counts and mean client latency. Generated directories are unique; a supplied
  output directory must not already exist.

Failures are recorded and the round continues. There are no automatic retries,
which avoids duplicating prediction writes. Exit status is 0 only if every
requested call succeeded, 1 for failures and 130 after Ctrl+C. A timeout may occur
after the API has already processed a request; client counts therefore do not
prove how many rows reached the database.

The API writes its own prediction database records when logging is configured;
the simulator never edits that database. Coordinate the normal/drift round times
with components F/G, which consume the database and Prometheus metrics. A 200
prediction response alone does not confirm that database logging succeeded.

## Tests

From the repository root, with development dependencies installed:

```bash
python -m pytest tests/test_frontend.py tests/test_traffic.py -q
```

Tests cover the form/API contract, validation, connection and model failures,
normal/drift CSV replay, deterministic row selection, local HTTP calls, failed
request accounting and preservation of run logs. They do not need MLflow or a
trained model. Real normal/drift run summaries must be collected separately on
the running project; test fixtures are not project monitoring evidence.
