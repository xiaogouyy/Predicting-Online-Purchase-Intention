"""Input validation of the prediction API: bad sessions are rejected before the model runs."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app

VALID = {
    "Administrative": 2,
    "Administrative_Duration": 64.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 30,
    "ProductRelated_Duration": 1100.5,
    "BounceRates": 0.01,
    "ExitRates": 0.03,
    "PageValues": 12.4,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


class ConstantModel:
    """Stand-in for the champion model: returns 0.8 for every session."""

    def predict_proba(self, X):
        return np.tile([0.2, 0.8], (len(X), 1))


@pytest.fixture
def client():
    app.state.model = ConstantModel()
    app.state.model_version = "test"
    yield TestClient(app)
    app.state.model = None
    app.state.model_version = None


def post(client, *sessions, **extra):
    return client.post("/predict", json={"sessions": list(sessions), **extra})


def test_valid_session_is_scored(client):
    r = post(client, VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["predictions"] == [{"probability": 0.8, "will_purchase": True}]
    assert body["threshold"] == 0.36


def test_threshold_override_changes_the_label(client):
    r = post(client, VALID, threshold=0.9)
    assert r.json()["predictions"][0]["will_purchase"] is False


@pytest.mark.parametrize("column", list(VALID))
def test_missing_column_is_rejected(client, column):
    session = {k: v for k, v in VALID.items() if k != column}
    assert post(client, session).status_code == 422


@pytest.mark.parametrize(
    "column, value",
    [
        ("ProductRelated", -1),  # negative count
        ("ProductRelated", 2.5),  # counts are whole numbers
        ("Administrative_Duration", -3.0),  # negative duration
        ("BounceRates", 1.5),  # rates are in [0, 1]
        ("ExitRates", -0.1),
        ("SpecialDay", 2),
        ("PageValues", -5),
        ("Browser", 0),  # category codes start at 1
        ("Month", "Jun"),  # the dataset spells it "June"
        ("VisitorType", "Visitor"),
        ("Weekend", "sometimes"),
        ("PageValues", "high"),
    ],
)
def test_invalid_value_is_rejected(client, column, value):
    assert post(client, {**VALID, column: value}).status_code == 422


def test_unknown_column_is_rejected(client):
    assert post(client, {**VALID, "Revenue": 1}).status_code == 422


def test_empty_batch_is_rejected(client):
    assert client.post("/predict", json={"sessions": []}).status_code == 422


def test_threshold_outside_0_1_is_rejected(client):
    assert post(client, VALID, threshold=1.5).status_code == 422


def test_batch_returns_one_prediction_per_session(client):
    r = post(client, VALID, {**VALID, "PageValues": 0.0}, VALID)
    assert len(r.json()["predictions"]) == 3


def test_predict_without_model_returns_503():
    app.state.model = None
    assert (
        TestClient(app).post("/predict", json={"sessions": [VALID]}).status_code == 503
    )


def test_health_reports_model_state(client):
    assert client.get("/health").json()["status"] == "ok"
    app.state.model = None
    assert client.get("/health").json() == {
        "status": "degraded",
        "model_loaded": False,
        "model_uri": "models:/purchase-intent-stacking@champion",
        "model_version": "test",
        "detail": "No model loaded",
    }
