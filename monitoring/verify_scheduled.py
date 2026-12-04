"""Replay one traffic phase and observe F/G. Never inserts or updates monitoring results.

Requires the running Compose monitor, API and Grafana. A shortened monitor interval/window
can be used for a demo; production defaults remain 5/10 minutes. See monitoring/README.md.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

from record_window import ROOT, database_url


def alert_states():
    response = requests.get(
        "http://127.0.0.1:3000/api/prometheus/grafana/api/v1/rules",
        auth=(os.getenv("GRAFANA_ADMIN_USER", "admin"), os.environ["GRAFANA_ADMIN_PASSWORD"]), timeout=5,
    )
    response.raise_for_status()
    return [{"name": rule["name"], "state": rule["state"], "health": rule.get("health")}
            for group in response.json()["data"]["groups"] for rule in group["rules"]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("normal", "drift"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", default="scheduled-fg-validation")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--rps", type=float, default=5)
    parser.add_argument("--settle-seconds", type=float, default=0,
                        help="wait for the previous traffic window to expire before replaying")
    parser.add_argument("--timeout", type=float, default=420)
    parser.add_argument("--wait-retrain", action="store_true")
    args = parser.parse_args(argv)
    load_dotenv(ROOT / ".env", override=False)
    args.output.mkdir(parents=True, exist_ok=False)
    engine = create_engine(database_url(), pool_pre_ping=True)
    before = requests.get("http://127.0.0.1:8000/health", timeout=5).json()
    if args.settle_seconds:
        print(f"Waiting {args.settle_seconds:g}s for the prior traffic window to expire.", flush=True)
        time.sleep(args.settle_seconds)
    subprocess.run([
        sys.executable, "-m", "frontend.traffic", "--mode", args.mode,
        "--requests", str(args.requests), "--rps", str(args.rps), "--seed", "42",
        "--output", str(args.output / "traffic"),
    ], cwd=ROOT, check=True)
    summary = json.loads((args.output / "traffic/summary.json").read_text())
    finished = datetime.fromisoformat(summary["finished_at_utc"])
    expected = args.mode == "drift"
    deadline = time.monotonic() + args.timeout
    measured = None
    while time.monotonic() < deadline:
        with engine.connect() as connection:
            row = connection.execute(text(
                "SELECT * FROM monitoring_metrics WHERE data_source = :source AND window_end >= :finished "
                "ORDER BY window_end DESC, id DESC LIMIT 1"
            ), {"source": args.source, "finished": finished}).mappings().first()
        if row and row["dataset_drift"] == expected:
            measured = dict(row)
            break
        time.sleep(2)
    if measured is None:
        raise RuntimeError("F did not write the expected scheduled result before the timeout")
    assert measured["engine"] == "evidently", measured["engine"]
    assert measured["accuracy"] is None and measured["f1"] is None
    expected_state = "firing" if expected else "inactive"
    while time.monotonic() < deadline:
        states = alert_states()
        if any(rule["name"] == "Data drift detected" and rule["state"] == expected_state for rule in states):
            break
        time.sleep(2)
    else:
        raise RuntimeError("Grafana did not reach the expected alert state")
    with engine.connect() as connection:
        audits = [dict(row) for row in connection.execute(text(
            "SELECT * FROM drift_runs WHERE run_at >= :start ORDER BY id"
        ), {"start": datetime.fromisoformat(summary["started_at_utc"])}).mappings()]
    result = {"mode": args.mode, "observed_at": datetime.now(timezone.utc),
              "monitoring_window": measured, "audit_runs": audits, "alert_states": states,
              "health_before": before, "health_after": requests.get("http://127.0.0.1:8000/health", timeout=5).json()}
    if args.wait_retrain:
        while time.monotonic() < deadline:
            health = requests.get("http://127.0.0.1:8000/health", timeout=5).json()
            if health["model_loaded"] and health["model_version"] != before["model_version"]:
                result["health_after"] = health
                break
            time.sleep(3)
        else:
            raise RuntimeError("The API did not reload a new champion before the timeout")
        with engine.connect() as connection:
            result["audit_runs"] = [dict(row) for row in connection.execute(text(
                "SELECT * FROM drift_runs WHERE run_at >= :start ORDER BY id"
            ), {"start": datetime.fromisoformat(summary["started_at_utc"])}).mappings()]
    result["completed_at"] = datetime.now(timezone.utc)
    (args.output / "observed.json").write_text(json.dumps(result, indent=2, default=str, allow_nan=False) + "\n")
    summary["data_path"] = "data/processed/test_raw.csv"
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(result, indent=2, default=str, allow_nan=False), flush=True)
    engine.dispose()


if __name__ == "__main__":
    main()
