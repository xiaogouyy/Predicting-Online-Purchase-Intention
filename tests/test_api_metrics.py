"""GET /metrics exposes what Prometheus and Grafana need: traffic, latency, errors, model output."""

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from test_api_validation import VALID, ConstantModel

from api.main import app


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def client():
    app.state.model = ConstantModel()
    app.state.model_version = "1"
    yield TestClient(app)
    app.state.model = app.state.model_version = None


def test_metrics_endpoint_is_prometheus_text(client):
    client.post("/predict", json={"sessions": [VALID]})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "text/plain" in r.headers["content-type"]
    for name in [
        "http_requests_total",
        "http_request_duration_seconds",
        "purchase_predictions_total",
        "purchase_prediction_probability",
        "purchase_predict_errors_total",
    ]:
        assert name in r.text


def test_each_scored_session_is_counted(client):
    before = value("purchase_predictions_total", predicted_label="purchase")
    client.post("/predict", json={"sessions": [VALID, VALID]})
    assert value("purchase_predictions_total", predicted_label="purchase") == before + 2


def test_low_probability_counts_as_no_purchase(client):
    before = value("purchase_predictions_total", predicted_label="no_purchase")
    client.post("/predict", json={"sessions": [VALID], "threshold": 0.95})
    assert (
        value("purchase_predictions_total", predicted_label="no_purchase") == before + 1
    )


@pytest.mark.parametrize(
    "payload, reason",
    [
        ({"sessions": [{**VALID, "Month": "Jun"}]}, "invalid_input"),
        ({"sessions": [VALID]}, "model_unavailable"),
    ],
)
def test_errors_are_counted_by_reason(client, payload, reason):
    if reason == "model_unavailable":
        app.state.model = None
    before = value("purchase_predict_errors_total", reason=reason)
    client.post("/predict", json=payload)
    assert value("purchase_predict_errors_total", reason=reason) == before + 1


def test_model_failure_is_a_clean_500(client):
    class BrokenModel:
        def predict_proba(self, X):
            raise ValueError("unexpected input")

    app.state.model = BrokenModel()
    before = value("purchase_predict_errors_total", reason="model_error")
    r = client.post("/predict", json={"sessions": [VALID]})
    assert r.status_code == 500
    assert value("purchase_predict_errors_total", reason="model_error") == before + 1
