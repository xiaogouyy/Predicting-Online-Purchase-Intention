"""The Prefect training flow: steps run in order, and a model that loses to the baseline is not registered.

The flow runs for real on Prefect's temporary test server. Data loading, training and the
MLflow registry are replaced by mocks, so no dataset, MLflow server or model training is needed.
"""
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from prefect.testing.utilities import prefect_test_harness

import training_flow


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    with prefect_test_harness():
        yield


@pytest.fixture
def fake_steps(monkeypatch, X_y):
    X, y = X_y
    monkeypatch.delenv("API_RELOAD_URL", raising=False)
    monkeypatch.setattr(training_flow, "data_validation", SimpleNamespace(
        download_data=Mock(return_value="raw.csv"), validate_data=Mock(), create_splits=Mock()))
    monkeypatch.setattr(training_flow.pd, "read_csv", Mock())

    steps = SimpleNamespace(trained=[], ap={"baseline": 0.16, "stacking": 0.75})

    def train_and_log(name, X, y, quick, tags):
        steps.trained.append((name, quick, tags))
        return {"cv_ap_mean": steps.ap.get(name, 0.7)}, f"runs:/fake/{name}"

    steps.register = Mock(return_value="3")
    monkeypatch.setattr(training_flow, "train_mlflow", SimpleNamespace(
        MODEL_NAMES=training_flow.train_mlflow.MODEL_NAMES,
        setup_mlflow=Mock(),
        load_train_data=Mock(return_value=(X, y)),
        train_and_log=train_and_log,
        check_beats_baseline=training_flow.train_mlflow.check_beats_baseline,
        register_champion=steps.register,
    ))
    return steps


def test_flow_trains_every_model_and_registers_the_stacking_model(fake_steps):
    version = training_flow.training_pipeline(quick=True, reason="drift")

    assert [name for name, _, _ in fake_steps.trained] == training_flow.train_mlflow.MODEL_NAMES
    assert all(quick is True and tags == {"trigger": "drift"} for _, quick, tags in fake_steps.trained)
    training_flow.data_validation.create_splits.assert_called_once()
    fake_steps.register.assert_called_once_with("runs:/fake/stacking")
    assert version == "3"


def test_flow_stops_before_registering_a_model_that_loses_to_the_baseline(fake_steps):
    fake_steps.ap["stacking"] = 0.15

    with pytest.raises(ValueError, match="does not beat the baseline"):
        training_flow.training_pipeline(quick=True)
    fake_steps.register.assert_not_called()


@pytest.fixture
def fake_api():
    """A small local HTTP server standing in for POST /reload: 200 with the right token, else 401."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            token = self.headers.get("X-Reload-Token")
            received.append(token)
            self.send_response(200 if token == "secret" else 401)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}/reload", received=received)
    server.shutdown()


def test_reload_sends_the_token_from_the_environment(fake_api, monkeypatch, capsys):
    monkeypatch.setenv("API_RELOAD_URL", fake_api.url)
    monkeypatch.setenv("RELOAD_TOKEN", "secret")

    training_flow.reload_api.fn("3")

    assert fake_api.received == ["secret"]
    assert "API answered 200" in capsys.readouterr().out


def test_reload_prints_the_status_when_the_api_says_no(fake_api, monkeypatch, capsys):
    monkeypatch.setenv("API_RELOAD_URL", fake_api.url)
    monkeypatch.delenv("RELOAD_TOKEN", raising=False)

    training_flow.reload_api.fn("3")  # must not raise: the model is registered anyway

    assert fake_api.received == [None]
    assert "API answered 401" in capsys.readouterr().out
