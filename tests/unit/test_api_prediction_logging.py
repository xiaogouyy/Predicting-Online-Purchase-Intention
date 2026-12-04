"""Every scored session is logged to the predictions table, which the drift monitor reads."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api_validation import VALID, ConstantModel

from api.db import PredictionStore
from api.main import app
from api.schemas import FEATURE_COLUMNS


@pytest.fixture
def store(tmp_path):
    store = PredictionStore(f"sqlite:///{tmp_path / 'predictions.db'}")
    store.create_tables()
    return store


@pytest.fixture
def client(store):
    app.state.model = ConstantModel()
    app.state.model_version = "3"
    app.state.store = store
    yield TestClient(app)
    app.state.model = app.state.model_version = app.state.store = None


def read_log(store):
    return pd.read_sql_table("predictions", store.engine)


def test_one_row_per_session_with_all_features(client, store):
    client.post("/predict", json={"sessions": [VALID, {**VALID, "Month": "Dec"}]})
    log = read_log(store)
    assert len(log) == 2
    assert set(FEATURE_COLUMNS) <= set(log.columns)
    assert list(log["Month"]) == ["Nov", "Dec"]
    assert log["request_id"].nunique() == 1  # same request
    assert (log["model_version"] == "3").all()
    np.testing.assert_allclose(log["probability"], 0.8)
    assert log["will_purchase"].all()


def test_threshold_used_is_logged(client, store):
    client.post("/predict", json={"sessions": [VALID], "threshold": 0.9})
    row = read_log(store).iloc[0]
    assert row["threshold"] == 0.9
    assert not row["will_purchase"]


def test_rejected_input_is_not_logged(client, store):
    client.post("/predict", json={"sessions": [{**VALID, "BounceRates": 3}]})
    assert read_log(store).empty


def test_database_outage_does_not_block_prediction(client, store, monkeypatch):
    def broken_write(*args, **kwargs):
        raise RuntimeError("database is down")

    monkeypatch.setattr(store, "write", broken_write)
    r = client.post("/predict", json={"sessions": [VALID]})
    assert r.status_code == 200
    assert r.json()["predictions"][0]["probability"] == 0.8


def test_startup_retries_until_the_database_is_up(tmp_path, monkeypatch):
    from api import main

    calls = {"n": 0}
    real_create = PredictionStore.create_tables

    def flaky_create(self):
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("postgres is starting")
        real_create(self)

    monkeypatch.setattr(PredictionStore, "create_tables", flaky_create)
    store = main.connect_store(
        f"sqlite:///{tmp_path / 'p.db'}", attempts=5, wait_seconds=0
    )
    assert calls["n"] == 3
    assert read_log(store).empty
