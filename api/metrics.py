"""Prometheus metrics of the prediction API, scraped by Prometheus at GET /metrics (component G).

HTTP request counts and latencies come from prometheus-fastapi-instrumentator
(http_requests_total, http_request_duration_seconds). The metrics below describe the model.
"""

from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter(
    "purchase_predictions_total",
    "Sessions scored by the model, by predicted label",
    ["predicted_label"],  # "purchase" or "no_purchase"
)
PROBABILITY = Histogram(
    "purchase_prediction_probability",
    "Predicted purchase probability of each scored session",
    buckets=[0.05, 0.1, 0.2, 0.3, 0.36, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
MODEL_LOADED = Gauge(
    "purchase_model_loaded",
    "1 if a model is loaded and /predict can answer, else 0",
)
MODEL_INFO = Gauge(
    "purchase_model_info",
    "Always 1; the labels say which model version is being served",
    ["model_uri", "model_version"],
)
PREDICT_ERRORS = Counter(
    "purchase_predict_errors_total",
    "Failed /predict calls, by reason",
    ["reason"],  # invalid_input, model_unavailable, batch_too_large, model_error
)
MODEL_RELOADS = Counter(
    "purchase_model_reloads_total",
    "Calls to POST /reload, by outcome",
    ["status"],  # success or failure
)
DB_WRITE_ERRORS = Counter(
    "purchase_prediction_db_write_errors_total",
    "Prediction batches that could not be written to the database",
)


def set_model_state(model_uri: str, model_version, loaded: bool) -> None:
    MODEL_LOADED.set(1 if loaded else 0)
    MODEL_INFO.clear()
    if loaded:
        MODEL_INFO.labels(model_uri=model_uri, model_version=str(model_version)).set(1)


def record_predictions(probabilities, threshold: float) -> None:
    for p in probabilities:
        PROBABILITY.observe(float(p))
        PREDICTIONS.labels(
            predicted_label="purchase" if p >= threshold else "no_purchase"
        ).inc()
