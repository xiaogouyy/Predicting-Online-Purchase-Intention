"""Exercise real Prometheus, Grafana provisioning and the normal/firing/recovered drift alert.

Skipped unless both service URLs are explicitly set. Run against a disposable test stack:
these tests insert a labelled integration fixture into monitoring_metrics and delete it after.
"""

import os
import time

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
    engine = create_engine(os.environ["DATABASE_URL"])
    identifier = None
    try:
        with engine.begin() as connection:
            identifier = connection.execute(text(
                "INSERT INTO monitoring_metrics (window_start, window_end, dataset_drift, drift_share, "
                "sample_count, data_source) VALUES (NOW() - INTERVAL '1 minute', NOW(), false, 0, 200, "
                "'integration-test') RETURNING id"
            )).scalar_one()
        wait_for(lambda: drift_state(grafana) == "inactive")
        with engine.begin() as connection:
            connection.execute(text(
                "UPDATE monitoring_metrics SET dataset_drift = true, drift_share = 0.6, window_end = NOW() WHERE id = :id"
            ), {"id": identifier})
        wait_for(lambda: drift_state(grafana) == "firing")
        with engine.begin() as connection:
            connection.execute(text(
                "UPDATE monitoring_metrics SET dataset_drift = false, drift_share = 0, window_end = NOW() WHERE id = :id"
            ), {"id": identifier})
        wait_for(lambda: drift_state(grafana) == "inactive")
    finally:
        if identifier is not None:
            with engine.begin() as connection:
                connection.execute(text("DELETE FROM monitoring_metrics WHERE id = :id"), {"id": identifier})
        engine.dispose()
