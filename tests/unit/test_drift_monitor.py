"""Tests for src/drift_monitor.py (component F): predictions table -> drift check -> results -> retraining.

Sessions are written with the API's own PredictionStore (api/db.py) into a temporary SQLite file,
so the monitor reads exactly the table the API writes, and results are read back from
`monitoring_metrics`, the table Grafana reads (component G). Retraining is replaced by a spy.
"""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import select

import drift_monitor
from api.db import PredictionStore
from conftest import make_sessions
from drift import simulate_drift
from drift_monitor import DriftStore, MonitorSettings, run_check


def _now():
    """Just after the sessions the API store stamped with the real clock."""
    return datetime.now(timezone.utc) + timedelta(seconds=1)


def _features(n, seed):
    return make_sessions(n=n, seed=seed).drop(columns="Revenue")


def _log(url, df, version="1"):
    """Write sessions the way the API does after a /predict call."""
    api_store = PredictionStore(url)
    api_store.create_tables()
    api_store.write(df.to_dict(orient="records"), [0.2] * len(df), threshold=0.36, model_version=version)


@pytest.fixture
def url(tmp_path):
    return f"sqlite:///{tmp_path / 'monitor.db'}"


@pytest.fixture
def reference():
    return _features(600, seed=1)


@pytest.fixture
def settings(url):
    return MonitorSettings(database_url=url, window_minutes=60, max_rows=500, min_rows=100, threshold=0.3,
                           interval_minutes=5, cooldown_minutes=60, retrain=True, data_source="test")


@pytest.fixture
def retrain_spy():
    calls = []

    def retrain(reason):
        calls.append(reason)
        return SimpleNamespace(name=f"drift-run-{len(calls)}")

    retrain.calls = calls
    return retrain


def _table(url, table):
    store = DriftStore(url)
    with store.engine.connect() as conn:
        return pd.read_sql(select(table), conn)


def test_no_predictions_table_yet_gives_no_decision(url, reference, settings, retrain_spy):
    summary = run_check(DriftStore(url), reference, settings, retrain_spy, now=_now())
    assert summary["status"] == "not_enough_data"
    assert retrain_spy.calls == []
    runs = _table(url, drift_monitor.drift_runs)
    assert runs["status"].tolist() == ["not_enough_data"]
    assert runs["n_current"].tolist() == [0]
    assert len(_table(url, drift_monitor.monitoring_metrics)) == 0  # Grafana shows "awaiting monitor"


def test_too_few_sessions_give_no_decision(url, reference, settings, retrain_spy):
    _log(url, simulate_drift(_features(50, seed=2)))
    summary = run_check(DriftStore(url), reference, settings, retrain_spy, now=_now())
    assert summary["status"] == "not_enough_data"
    assert retrain_spy.calls == []
    assert len(_table(url, drift_monitor.monitoring_metrics)) == 0


def test_sessions_outside_the_time_window_are_ignored(url, reference, settings, retrain_spy):
    _log(url, simulate_drift(_features(300, seed=2)))
    summary = run_check(DriftStore(url), reference, settings, retrain_spy, now=_now() + timedelta(hours=2))
    assert summary["status"] == "not_enough_data"  # the sessions are older than the 60-minute window
    assert retrain_spy.calls == []


def test_normal_traffic_is_stored_without_retraining(url, reference, settings, retrain_spy):
    _log(url, _features(300, seed=2))
    summary = run_check(DriftStore(url), reference, settings, retrain_spy, now=_now())

    assert summary["status"] == "no_drift" and not summary["drift_detected"]
    assert retrain_spy.calls == []
    runs = _table(url, drift_monitor.drift_runs)
    assert len(runs) == 1 and runs.loc[0, "n_current"] == 300 and runs.loc[0, "n_reference"] == 600
    assert not runs.loc[0, "retrain_requested"]
    features = _table(url, drift_monitor.drift_features)
    assert len(features) == 17 and set(features["run_id"]) == {summary["run_id"]}
    metrics = _table(url, drift_monitor.monitoring_metrics)
    assert len(metrics) == 1
    row = metrics.iloc[0]
    assert not row["dataset_drift"] and row["drift_share"] < 0.3 and row["drift_threshold"] == 0.3
    assert (row["sample_count"], row["n_reference"]) == (300, 600)
    assert (row["model_version"], row["data_source"]) == ("1", "test")
    assert row["window_end"] > row["window_start"]
    assert pd.isna(row["accuracy"]) and pd.isna(row["f1"])  # no purchase labels in the API logs


def test_drifted_traffic_requests_retraining(url, reference, settings, retrain_spy):
    _log(url, simulate_drift(_features(300, seed=2)))
    summary = run_check(DriftStore(url), reference, settings, retrain_spy, now=_now())

    assert summary["status"] == "drift" and summary["retrain_requested"]
    assert retrain_spy.calls == ["drift"]
    assert "PageValues" in summary["drifted_features"]
    runs = _table(url, drift_monitor.drift_runs)
    assert runs.loc[0, "retrain_run"] == "drift-run-1"
    assert runs.loc[0, "share_drifted"] >= 0.3
    features = _table(url, drift_monitor.drift_features).set_index("feature")
    assert features.loc["PageValues", "drifted"] and not features.loc["Region", "drifted"]
    metrics = _table(url, drift_monitor.monitoring_metrics)
    assert metrics.loc[0, "dataset_drift"] and metrics.loc[0, "drift_share"] >= 0.3
    assert metrics.loc[0, "n_drifted"] == len(summary["drifted_features"])


def test_cooldown_stops_repeated_retraining(url, reference, settings, retrain_spy):
    _log(url, simulate_drift(_features(300, seed=2)))
    store = DriftStore(url)
    settings = replace(settings, window_minutes=180)  # the same sessions stay in the window
    t0 = _now()

    run_check(store, reference, settings, retrain_spy, now=t0)
    second = run_check(store, reference, settings, retrain_spy, now=t0 + timedelta(minutes=10))
    assert retrain_spy.calls == ["drift"]  # still drifted, but inside the 60-minute cooldown
    assert second["drift_detected"] and not second["retrain_requested"]
    assert "cooldown" in second["message"]
    assert len(_table(url, drift_monitor.monitoring_metrics)) == 2  # Grafana still gets every window

    third = run_check(store, reference, settings, retrain_spy, now=t0 + timedelta(hours=2))
    assert third["retrain_requested"] and retrain_spy.calls == ["drift", "drift"]


def test_failed_retraining_request_is_recorded_not_raised(url, reference, settings):
    def unreachable(reason):
        raise ConnectionError("Prefect server not reachable")

    _log(url, simulate_drift(_features(300, seed=2)))
    summary = run_check(DriftStore(url), reference, settings, unreachable, now=_now())

    assert summary["drift_detected"] and not summary["retrain_requested"]
    runs = _table(url, drift_monitor.drift_runs)
    assert "Prefect server not reachable" in runs.loc[0, "detail"]


def test_dry_run_never_requests_retraining(url, reference, settings, retrain_spy):
    _log(url, simulate_drift(_features(300, seed=2)))
    dry = replace(settings, retrain=False)
    summary = run_check(DriftStore(url), reference, dry, retrain_spy, now=_now())
    assert summary["drift_detected"] and not summary["retrain_requested"]
    assert retrain_spy.calls == []


def test_only_the_newest_sessions_of_the_window_are_checked(url, reference, settings, retrain_spy):
    _log(url, simulate_drift(_features(300, seed=2)))  # older, drifted
    _log(url, _features(300, seed=3))  # newer, normal
    window = replace(settings, max_rows=300)
    summary = run_check(DriftStore(url), reference, window, retrain_spy, now=_now())
    assert summary["status"] == "no_drift"


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite:///x.db")
    monkeypatch.setenv("DRIFT_WINDOW_MINUTES", "15")
    monkeypatch.setenv("DRIFT_RETRAIN", "false")
    monkeypatch.setenv("DRIFT_DATA_SOURCE", "drift-replay")
    s = drift_monitor.get_settings()
    assert (s.database_url, s.window_minutes, s.max_rows, s.retrain, s.threshold, s.data_source) == (
        "sqlite:///x.db", 15, 500, False, 0.3, "drift-replay")


def test_prefect_flow_runs_end_to_end(url, tmp_path, monkeypatch, retrain_spy):
    from prefect.testing.utilities import prefect_test_harness

    reference_csv = tmp_path / "train_raw.csv"
    _features(600, seed=1).to_csv(reference_csv, index=False)
    _log(url, simulate_drift(_features(300, seed=2)))
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("REFERENCE_DATA_PATH", str(reference_csv))
    monkeypatch.setattr(drift_monitor, "request_retraining", retrain_spy)

    with prefect_test_harness():
        summary = drift_monitor.drift_monitoring()

    assert summary["drift_detected"] and summary["retrain_requested"]
    assert retrain_spy.calls == ["drift"]
    assert len(_table(url, drift_monitor.drift_runs)) == 1
    assert _table(url, drift_monitor.monitoring_metrics).loc[0, "data_source"] == "live"


def test_monitor_does_not_need_the_api_package():
    """The training image (docker/training.Dockerfile) has src/ and notebooks/ but not api/."""
    import subprocess
    import sys

    from conftest import ROOT

    code = "import sys; sys.path.insert(0, 'src'); import drift_monitor; assert 'api' not in sys.modules"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
