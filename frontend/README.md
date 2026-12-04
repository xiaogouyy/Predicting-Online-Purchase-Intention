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
