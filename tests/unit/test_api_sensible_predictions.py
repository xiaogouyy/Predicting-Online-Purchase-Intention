"""Sensible predictions: a real fitted pipeline behind the API gives valid, stable, logical outputs.

The model is trained on the synthetic sessions from conftest.py, where buyers have high PageValues
(as in the real data, where PageValues is by far the strongest predictor).
"""

import pytest
from conftest import make_sessions
from fastapi.testclient import TestClient
from session_preprocessing import make_preprocessing_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from test_api_validation import VALID

from api.main import app


@pytest.fixture(scope="module")
def client():
    data = make_sessions(n=600, seed=1)
    X, y = data.drop(columns="Revenue"), data["Revenue"]
    model = Pipeline(
        [
            ("prep", make_preprocessing_pipeline(include_pagevalues=True)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    ).fit(X, y)
    app.state.model = model
    app.state.model_version = "test"
    yield TestClient(app)
    app.state.model = app.state.model_version = None


def probabilities(client, sessions):
    r = client.post("/predict", json={"sessions": sessions})
    assert r.status_code == 200
    return [p["probability"] for p in r.json()["predictions"]]


def test_probabilities_are_valid(client):
    sessions = make_sessions(n=50, seed=7).drop(columns="Revenue")
    sessions["Weekend"] = sessions["Weekend"].astype(bool)
    probs = probabilities(client, sessions.to_dict(orient="records"))
    assert len(probs) == 50
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_same_input_gives_same_output(client):
    assert probabilities(client, [VALID]) == probabilities(client, [VALID])


def test_higher_page_value_raises_purchase_probability(client):
    low, high = probabilities(
        client, [{**VALID, "PageValues": 0.0}, {**VALID, "PageValues": 40.0}]
    )
    assert high > low


def test_label_follows_the_threshold(client):
    r = client.post(
        "/predict", json={"sessions": [VALID, {**VALID, "PageValues": 0.0}]}
    )
    body = r.json()
    for pred in body["predictions"]:
        assert pred["will_purchase"] == (pred["probability"] >= body["threshold"])
