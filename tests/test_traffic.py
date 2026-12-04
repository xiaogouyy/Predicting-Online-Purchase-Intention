"""Traffic replay contracts, deterministic drift and audit records; no trained model needed."""

import csv
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from api.schemas import FEATURE_COLUMNS, PredictRequest, Session
from frontend import traffic

SAMPLE = dict(Session.model_config["json_schema_extra"]["example"])


def write_csv(path, values=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_row_id", *FEATURE_COLUMNS, "Revenue"])
        writer.writeheader()
        for index in range(3):
            writer.writerow({
                "source_row_id": index,
                **SAMPLE,
                "ProductRelated": 10 + index,
                "Revenue": "True",
                **(values or {}),
            })
    return path


def test_csv_normal_and_drift_use_only_features_and_do_not_mutate_source(tmp_path):
    rows = traffic.load_sessions(write_csv(tmp_path / "source.csv"))
    source_id, original = rows[0]
    before = dict(original)
    normal = traffic.make_payload(original, "normal")
    drift = traffic.make_payload(original, "drift", 0.8)
    assert source_id == "0"
    assert normal == {"sessions": [before]}
    assert original == before
    assert set(drift["sessions"][0]) == set(FEATURE_COLUMNS)
    assert "Revenue" not in json.dumps(drift)
    assert "source_row_id" not in json.dumps(drift)
    assert drift["threshold"] == 0.8
    assert drift["sessions"][0]["ProductRelated"] > before["ProductRelated"]
    assert drift["sessions"][0]["PageValues"] < before["PageValues"]
    assert drift["sessions"][0]["Weekend"] is True
    PredictRequest.model_validate(drift)


def test_drift_clips_rates_even_at_upper_bound():
    shifted = traffic.apply_drift({**SAMPLE, "BounceRates": 1, "ExitRates": 1})
    assert shifted["BounceRates"] == shifted["ExitRates"] == 1
    PredictRequest(sessions=[shifted])


@pytest.mark.parametrize("changes", [
    {"Weekend": "perhaps"}, {"Month": "Jun"}, {"PageValues": "inf"},
    {"ProductRelated": "1.2"}, {"BounceRates": "1.2"},
])
def test_bad_csv_fails_before_sending(tmp_path, changes):
    with pytest.raises(ValueError, match="CSV line 2"):
        traffic.load_sessions(write_csv(tmp_path / "source.csv", changes))


@pytest.mark.parametrize("content,message", [
    ("Month,Month\nNov,Nov\n", "duplicate"),
    ("Month\nNov\n", "missing features"),
    (",".join(FEATURE_COLUMNS) + "\n", "no sessions"),
])
def test_csv_structure_is_checked(tmp_path, content, message):
    source = tmp_path / "source.csv"
    source.write_text(content)
    with pytest.raises(ValueError, match=message):
        traffic.load_sessions(source)


@pytest.fixture
def local_api():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            PredictRequest.model_validate(body)
            calls.append(body)
            status = 503 if len(calls) == 2 else 200
            response = {
                "model_uri": "test-model", "model_version": "1", "threshold": 0.36,
                "predictions": [{"probability": 0.6, "will_purchase": True}],
            }
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/predict", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_real_http_replay_logs_errors_continues_and_is_reproducible(tmp_path, local_api):
    url, calls = local_api
    source = write_csv(tmp_path / "source.csv")
    base = ["--data", str(source), "--url", url, "--requests", "3", "--rps", "100", "--seed", "7"]
    normal_output = tmp_path / "normal"
    assert traffic.main([*base, "--mode", "normal", "--output", str(normal_output)]) == 1
    summary = json.loads((normal_output / "summary.json").read_text())
    logs = [json.loads(line) for line in (normal_output / "requests.jsonl").read_text().splitlines()]
    assert (summary["attempted"], summary["successful"], summary["failed"]) == (3, 2, 1)
    assert [entry["http_status"] for entry in logs] == [200, 503, 200]
    assert logs[1]["error"] == "HTTP 503"
    assert logs[0]["result"]["model_version"] == "1"
    assert all(entry["latency_ms"] >= 0 for entry in logs)
    assert summary["data_sha256"] and not summary["interrupted"]
    drift_output = tmp_path / "drift"
    assert traffic.main([*base, "--mode", "drift", "--output", str(drift_output)]) == 0
    drift_logs = [json.loads(line) for line in (drift_output / "requests.jsonl").read_text().splitlines()]
    assert [entry["source_row_id"] for entry in logs] == [entry["source_row_id"] for entry in drift_logs]
    assert len(calls) == 6
    assert all(set(call["sessions"][0]) == set(FEATURE_COLUMNS) for call in calls)
    assert json.loads((drift_output / "summary.json").read_text())["successful"] == 3
    # Rerunning with the same output must preserve the existing evidence.
    prior_log = (drift_output / "requests.jsonl").read_bytes()
    assert traffic.main([*base, "--mode", "drift", "--output", str(drift_output)]) == 1
    assert (drift_output / "requests.jsonl").read_bytes() == prior_log
    assert len(calls) == 6


@pytest.mark.parametrize("failure,expected", [
    (requests.Timeout(), "timeout"),
    (requests.ConnectionError(), "connection_or_transport_error"),
    (ValueError(), "invalid_prediction_response"),
])
def test_failures_are_recorded_and_exit_is_nonzero(tmp_path, monkeypatch, failure, expected):
    def post(*args, **kwargs):
        raise failure

    monkeypatch.setattr(requests.Session, "post", post)
    source = write_csv(tmp_path / "source.csv")
    output = tmp_path / "output"
    assert traffic.main([
        "--mode", "normal", "--data", str(source), "--requests", "1", "--output", str(output),
    ]) == 1
    entry = json.loads((output / "requests.jsonl").read_text())
    assert entry["error"] == expected and not entry["success"]


def test_interrupt_preserves_a_partial_summary(tmp_path, monkeypatch):
    def post(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(requests.Session, "post", post)
    output = tmp_path / "output"
    assert traffic.main([
        "--mode", "normal", "--data", str(write_csv(tmp_path / "source.csv")),
        "--output", str(output),
    ]) == 130
    summary = json.loads((output / "summary.json").read_text())
    assert summary["interrupted"] and summary["attempted"] == 0


@pytest.mark.parametrize("options", [
    ["--requests", "0"], ["--rps", "nan"], ["--timeout", "-1"], ["--threshold", "inf"],
])
def test_invalid_cli_settings_are_rejected(options):
    with pytest.raises(SystemExit):
        traffic.parse_args(["--mode", "normal", *options])


@pytest.mark.parametrize("probability,threshold,label", [
    (float("nan"), 0.36, False), (0.5, 1.1, False), (0.5, 0.36, False),
])
def test_bad_api_results_are_not_counted_as_success(probability, threshold, label):
    with pytest.raises(ValueError):
        traffic.check_result({
            "model_uri": "test", "model_version": "1", "threshold": threshold,
            "predictions": [{"probability": probability, "will_purchase": label}],
        })
