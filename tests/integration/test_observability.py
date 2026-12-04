"""Exercise real Prometheus, Grafana provisioning and the normal/firing/recovered drift alert.

Skipped unless both service URLs are explicitly set. Run against a disposable test stack:
F computes window results from real API calls; test fixtures are removed afterwards.
"""

import os
import time
from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
import requests
from sqlalchemy import create_engine, text

PROMETHEUS = os.getenv("PROMETHEUS_URL")
GRAFANA = os.getenv("GRAFANA_URL")
pytestmark = pytest.mark.skipif(
    not (PROMETHEUS and GRAFANA), reason="Prometheus/Grafana integration URLs not set"
)


def wait_for(check, timeout=100):
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            value = check()
            if value:
                return value
        except (requests.RequestException, KeyError, IndexError, AssertionError, ValueError) as exc:
            last_error = exc
        time.sleep(2)
    pytest.fail(f"Observability condition did not become true: {last_error}")


@pytest.fixture(scope="module")
def grafana():
    client = requests.Session()
    client.auth = (os.getenv("GRAFANA_ADMIN_USER", "admin"), os.environ["GRAFANA_ADMIN_PASSWORD"])
    wait_for(lambda: client.get(f"{GRAFANA}/api/health", timeout=5).ok)
    yield client
    client.close()


def query_prometheus(query):
    response = requests.get(f"{PROMETHEUS}/api/v1/query", params={"query": query}, timeout=5)
    response.raise_for_status()
    return response.json()["data"]["result"]


def drift_state(client):
    response = client.get(f"{GRAFANA}/api/prometheus/grafana/api/v1/rules", timeout=5)
    response.raise_for_status()
    for group in response.json()["data"]["groups"]:
        for rule in group["rules"]:
            if rule.get("name") == "Data drift detected":
                assert rule.get("health") == "ok", rule
                return rule["state"]
    raise AssertionError("Provisioned drift rule not found")


def test_prometheus_scrapes_the_real_api_and_grafana_loads_both_sources(grafana):
    wait_for(lambda: any(float(row["value"][1]) == 1 for row in query_prometheus('up{job="purchase-api"}')))
    assert any(float(row["value"][1]) == 1 for row in query_prometheus('purchase_model_loaded{job="purchase-api"}'))
    for uid in ("purchase-prometheus", "purchase-postgres"):
        def healthy(uid=uid):
            result = grafana.get(f"{GRAFANA}/api/datasources/uid/{uid}/health", timeout=5)
            return result.ok and result.json().get("status") == "OK"
        wait_for(healthy)
    result = grafana.get(f"{GRAFANA}/api/dashboards/uid/purchase-intent-operations", timeout=5)
    result.raise_for_status()
    assert result.json()["meta"]["provisioned"] is True
    panels = result.json()["dashboard"]["panels"]
    assert len(panels) >= 10
    # Execute every saved panel query through its real Grafana data source, including SQL macros.
    # Empty results are valid before traffic/labels; syntax errors and failed queries are not.
    for panel in panels:
        for target in panel.get("targets", []):
            response = grafana.post(f"{GRAFANA}/api/ds/query", json={
                "from": "now-30m", "to": "now", "queries": [
                    {**target, "datasource": panel["datasource"], "intervalMs": 10000, "maxDataPoints": 300}
                ],
            }, timeout=10)
            assert response.ok, (panel["title"], response.text)
            assert not response.json()["results"][target["refId"]].get("error"), (panel["title"], response.text)


def test_native_grafana_drift_alert_fires_and_recovers(grafana):
    import drift_monitor
    from conftest import make_sessions
    from frontend.traffic import apply_drift

    engine = create_engine(os.environ["DATABASE_URL"])
    store = drift_monitor.DriftStore(os.environ["DATABASE_URL"])
    reference = make_sessions(n=600, seed=1).drop(columns="Revenue")
    normal = make_sessions(n=300, seed=2).drop(columns="Revenue")
    source = "integration-fg-test"
    settings = drift_monitor.MonitorSettings(
        database_url=os.environ["DATABASE_URL"], window_minutes=10, max_rows=300,
        min_rows=100, threshold=0.3, interval_minutes=5, cooldown_minutes=0,
        retrain=True, data_source=source,
    )
    store.create_tables()
    run_ids = []
    retraining = []
    with engine.connect() as connection:
        before = connection.execute(text("SELECT COALESCE(MAX(id), 0) FROM predictions")).scalar_one()

    def request_retraining(reason):
        retraining.append(reason)
        return SimpleNamespace(name="ci-drift-retraining-request")

    def send_and_check(records):
        response = requests.post(f"{os.environ['API_URL']}/predict", json={"sessions": records}, timeout=30)
        response.raise_for_status()
        assert len(response.json()["predictions"]) == 300
        result = drift_monitor.run_check(
            store, reference, settings, request_retraining, now=datetime.now(timezone.utc),
        )
        run_ids.append(result["run_id"])
        return result

    try:
        result = send_and_check(normal.to_dict(orient="records"))
        assert result["status"] == "no_drift" and not retraining
        wait_for(lambda: drift_state(grafana) == "inactive")
        result = send_and_check([apply_drift(row) for row in normal.to_dict(orient="records")])
        assert result["status"] == "drift" and result["retrain_requested"]
        assert retraining == ["drift"]
        wait_for(lambda: drift_state(grafana) == "firing")
        # Establish this episode independently of earlier disposable-stack runs,
        # then verify the real 60-minute cooldown against its persisted request.
        settings = replace(settings, cooldown_minutes=60)
        cooldown = drift_monitor.run_check(store, reference, settings, request_retraining)
        run_ids.append(cooldown["run_id"])
        assert cooldown["drift_detected"] and not cooldown["retrain_requested"]
        assert retraining == ["drift"]
        recovered = make_sessions(n=300, seed=3).drop(columns="Revenue")
        result = send_and_check(recovered.to_dict(orient="records"))
        assert result["status"] == "no_drift" and len(retraining) == 1
        wait_for(lambda: drift_state(grafana) == "inactive")
        with engine.connect() as connection:
            rows = connection.execute(text(
                "SELECT engine, sample_count, accuracy, f1 FROM monitoring_metrics WHERE data_source = :source"
            ), {"source": source}).all()
        assert len(rows) == 4
        assert all(row.engine == "evidently" and row.sample_count == 300 for row in rows)
        assert all(row.accuracy is None and row.f1 is None for row in rows)
    finally:
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM monitoring_metrics WHERE data_source = :source"), {"source": source})
            if run_ids:
                connection.execute(drift_monitor.drift_features.delete().where(
                    drift_monitor.drift_features.c.run_id.in_(run_ids)))
                connection.execute(drift_monitor.drift_runs.delete().where(drift_monitor.drift_runs.c.id.in_(run_ids)))
            connection.execute(text("DELETE FROM predictions WHERE id > :before"), {"before": before})
        store.engine.dispose()
        engine.dispose()
