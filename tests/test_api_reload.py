"""POST /reload swaps in a new champion without a restart, and keeps the old one if loading fails."""

import dataclasses

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_api_validation import VALID, ConstantModel

from api import main
from api.model_loader import LoadedModel


class OtherModel:
    def predict_proba(self, X):
        return np.tile([0.9, 0.1], (len(X), 1))


@pytest.fixture
def client():
    main.app.state.model = ConstantModel()
    main.app.state.model_version = "1"
    yield TestClient(main.app)
    main.app.state.model = main.app.state.model_version = None


def score(client):
    return client.post("/predict", json={"sessions": [VALID]}).json()["predictions"][0][
        "probability"
    ]


def test_reload_serves_the_new_champion(client, monkeypatch):
    monkeypatch.setattr(main, "load_model", lambda *a: LoadedModel(OtherModel(), "2"))
    assert score(client) == 0.8

    r = client.post("/reload")
    assert r.status_code == 200
    assert r.json()["previous_version"] == "1"
    assert r.json()["model_version"] == "2"
    assert score(client) == 0.1
    assert client.get("/health").json()["model_version"] == "2"


def test_failed_reload_keeps_the_old_model(client, monkeypatch):
    def fail(*args):
        raise RuntimeError("registry unreachable")

    monkeypatch.setattr(main, "load_model", fail)
    r = client.post("/reload")
    assert r.status_code == 503
    assert "still serving version 1" in r.json()["detail"]
    assert score(client) == 0.8


@pytest.mark.parametrize(
    "header, expected",
    [
        ({}, 401),
        ({"X-Reload-Token": "wrong"}, 401),
        ({"X-Reload-Token": "s3cret"}, 200),
    ],
)
def test_reload_token_is_checked_when_configured(client, monkeypatch, header, expected):
    monkeypatch.setattr(
        main, "settings", dataclasses.replace(main.settings, reload_token="s3cret")
    )
    monkeypatch.setattr(main, "load_model", lambda *a: LoadedModel(OtherModel(), "2"))
    assert client.post("/reload", headers=header).status_code == expected
