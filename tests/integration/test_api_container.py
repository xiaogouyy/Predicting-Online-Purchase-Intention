"""Integration test: send real HTTP requests to a running API container.

Skipped unless API_URL is set. CI starts the container (see .github/workflows/ci.yml);
locally:
    python tests/integration/register_test_model.py /tmp/api-it
    MLFLOW_TRACKING_URI=sqlite:////tmp/api-it/mlflow.db uvicorn api.main:app --port 8000
    API_URL=http://localhost:8000 pytest tests/integration
If DATABASE_URL is also set, the test checks that the predictions were logged there.
"""

import os
import re
import time

import pytest
import requests

API_URL = os.getenv("API_URL")
pytestmark = pytest.mark.skipif(
    not API_URL, reason="API_URL not set: no running API container"
)

SESSION = {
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


def metric(text, name, **labels):
    """Value of one sample in Prometheus text format, 0 if absent."""
    label_part = ",".join(f'{k}="{v}"' for k, v in labels.items())
    pattern = rf"^{name}\{{{label_part}\}} (\S+)$" if labels else rf"^{name} (\S+)$"
    match = re.search(pattern, text, re.MULTILINE)
    return float(match.group(1)) if match else 0.0


@pytest.fixture(scope="module")
def api():
    """Wait until the container answers and has loaded the champion."""
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            health = requests.get(f"{API_URL}/health", timeout=3).json()
            if health["model_loaded"]:
                return API_URL
        except requests.RequestException:
            pass
        time.sleep(2)
    pytest.fail(f"API at {API_URL} did not load a model within 90 s")


def test_health_reports_the_registered_champion(api):
    health = requests.get(f"{api}/health", timeout=5).json()
    assert health["status"] == "ok"
    assert health["model_uri"].endswith("@champion")
    assert health["model_version"] is not None


def test_predict_end_to_end(api):
    before = metric(
        requests.get(f"{api}/metrics", timeout=5).text,
        "http_requests_total",
        handler="/predict",
        method="POST",
        status="2xx",
    )

    r = requests.post(
        f"{api}/predict",
        json={"sessions": [SESSION, {**SESSION, "PageValues": 0}]},
        timeout=10,
    )
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2
    assert all(0 <= p["probability"] <= 1 for p in preds)

    after = metric(
        requests.get(f"{api}/metrics", timeout=5).text,
        "http_requests_total",
        handler="/predict",
        method="POST",
        status="2xx",
    )
    assert after == before + 1


def test_bad_input_gets_a_clear_422(api):
    r = requests.post(
        f"{api}/predict", json={"sessions": [{**SESSION, "Month": "Jun"}]}, timeout=5
    )
    assert r.status_code == 422
    assert "Month" in r.text


@pytest.mark.skipif(not os.getenv("DATABASE_URL"), reason="DATABASE_URL not set")
def test_predictions_are_logged_to_the_database(api):
    from sqlalchemy import create_engine, text

    engine = create_engine(os.environ["DATABASE_URL"])
    with engine.connect() as conn:
        before = conn.execute(text("SELECT COUNT(*) FROM predictions")).scalar_one()
    requests.post(
        f"{api}/predict", json={"sessions": [SESSION]}, timeout=10
    ).raise_for_status()
    with engine.connect() as conn:
        after = conn.execute(text("SELECT COUNT(*) FROM predictions")).scalar_one()
    assert after == before + 1
