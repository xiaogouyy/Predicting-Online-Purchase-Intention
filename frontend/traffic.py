"""Component E: replay held-out sessions, with an optional synthetic drift profile.

Run from the repository root: python -m frontend.traffic --mode normal
Only the 17 model features reach the API; source IDs stay in local audit logs.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests

from api.schemas import FEATURE_COLUMNS, PredictRequest, PredictResponse, Session

ROOT = Path(__file__).resolve().parents[1]
DRIFT_DESCRIPTION = (
    "Synthetic shift: more administrative/product browsing, longer durations, "
    "higher bounce/exit rates, lower page values, new visitors and weekend visits. "
    "Original Revenue labels are not valid for these modified sessions."
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_session(values):
    session = Session.model_validate(values).model_dump(mode="json")
    for value in session.values():
        if isinstance(value, (int, float)):
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError("Session contains a non-finite number")
    return session


def load_sessions(path):
    """Read CSV strings through the API schema; do not use Revenue as an input."""
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)):
            raise ValueError("CSV has duplicate column names")
        missing = set(FEATURE_COLUMNS) - set(headers)
        if missing:
            raise ValueError(f"CSV is missing features: {sorted(missing)}")
        for line, raw in enumerate(reader, start=2):
            try:
                session = validate_session({name: raw[name] for name in FEATURE_COLUMNS})
            except ValueError as exc:
                raise ValueError(f"Invalid session on CSV line {line}: {exc}") from exc
            rows.append((raw.get("source_row_id"), session))
    if not rows:
        raise ValueError("CSV contains no sessions")
    return rows


def apply_drift(session):
    """Return a changed copy, keeping every feature inside the shared API schema."""
    changed = dict(session)
    changed.update(
        Administrative=session["Administrative"] * 2 + 5,
        Administrative_Duration=session["Administrative_Duration"] * 2 + 120,
        ProductRelated=session["ProductRelated"] * 3 + 50,
        ProductRelated_Duration=session["ProductRelated_Duration"] * 3 + 1800,
        BounceRates=min(1.0, session["BounceRates"] + 0.25),
        ExitRates=min(1.0, max(session["ExitRates"] + 0.35, session["BounceRates"] + 0.25)),
        PageValues=session["PageValues"] * 0.1,
        VisitorType="New_Visitor",
        Weekend=True,
    )
    return validate_session(changed)


def make_payload(session, mode, threshold=None):
    values = apply_drift(session) if mode == "drift" else dict(session)
    return PredictRequest(sessions=[values], threshold=threshold).model_dump(
        mode="json", exclude_none=True
    )


def check_result(data):
    result = PredictResponse.model_validate(data)
    if len(result.predictions) != 1:
        raise ValueError("Expected exactly one prediction")
    prediction = result.predictions[0]
    for value in (prediction.probability, result.threshold):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid probability or threshold")
    if prediction.will_purchase != (prediction.probability >= result.threshold):
        raise ValueError("Class does not match probability and threshold")
    return result.model_dump(mode="json")


def run_traffic(args):
    rows = load_sessions(args.data)
    digest = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    output = args.output or ROOT / "results" / "traffic" / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"-{args.mode}-{uuid.uuid4().hex[:8]}"
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    started = utc_now()
    clock_start = time.monotonic()
    successful = attempted = 0
    latencies = []
    interrupted = False
    print(f"Mode: {args.mode} | requests: {args.requests} | rate limit: {args.rps}/s", flush=True)
    print(f"Source sessions: {len(rows)} | output: {output}", flush=True)
    if args.mode == "drift":
        print(DRIFT_DESCRIPTION, flush=True)
    with requests.Session() as transport, (output / "requests.jsonl").open("w") as log:
        try:
            for index in range(args.requests):
                source_id, session = rng.choice(rows)
                payload = make_payload(session, args.mode, args.threshold)
                record = {
                    "request_number": index + 1,
                    "timestamp_utc": utc_now(),
                    "mode": args.mode,
                    "source_row_id": source_id,
                    "payload": payload,
                    "http_status": None,
                    "success": False,
                }
                request_start = time.monotonic()
                try:
                    # No retries: a retried POST could log a prediction twice.
                    response = transport.post(
                        args.url, json=payload, timeout=(3, args.timeout), allow_redirects=False
                    )
                    record["http_status"] = response.status_code
                    if response.status_code == 200:
                        record["result"] = check_result(response.json())
                        record["success"] = True
                    else:
                        record["error"] = f"HTTP {response.status_code}"
                except requests.Timeout:
                    record["error"] = "timeout"
                except requests.RequestException:
                    record["error"] = "connection_or_transport_error"
                except ValueError:
                    record["error"] = "invalid_prediction_response"
                elapsed = time.monotonic() - request_start
                record["latency_ms"] = round(elapsed * 1000, 3)
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                attempted += 1
                successful += int(record["success"])
                latencies.append(elapsed * 1000)
                if attempted == 1 or attempted % 25 == 0 or attempted == args.requests:
                    print(f"{attempted}/{args.requests} | successful: {successful}", flush=True)
                if attempted < args.requests:
                    # At most one request start per interval; slow responses lower the rate.
                    time.sleep(max(0, 1 / args.rps - elapsed))
        except KeyboardInterrupt:
            interrupted = True
    summary = {
        "mode": args.mode,
        "drift_profile": DRIFT_DESCRIPTION if args.mode == "drift" else None,
        "started_at_utc": started,
        "finished_at_utc": utc_now(),
        "api_url": args.url,
        "data_path": str(Path(args.data).resolve()),
        "data_sha256": digest,
        "seed": args.seed,
        "source_sessions": len(rows),
        "sampling": "with replacement",
        "rate_limit_rps": args.rps,
        "requested": args.requests,
        "attempted": attempted,
        "successful": successful,
        "failed": attempted - successful,
        "interrupted": interrupted,
        "mean_latency_ms": round(sum(latencies) / attempted, 3) if attempted else None,
        "elapsed_seconds": round(time.monotonic() - clock_start, 3),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 130 if interrupted else (0 if successful == args.requests else 1)


def positive_number(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["normal", "drift"], required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/test_raw.csv")
    parser.add_argument("--url", default=os.getenv("PREDICTION_API_URL", "http://127.0.0.1:8000/predict"))
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--rps", type=positive_number, default=2.0)
    parser.add_argument("--timeout", type=positive_number, default=15.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--output", type=Path, help="new directory; existing paths are never overwritten")
    args = parser.parse_args(argv)
    if args.requests < 1:
        parser.error("--requests must be at least 1")
    if args.threshold is not None and not (
        math.isfinite(args.threshold) and 0 <= args.threshold <= 1
    ):
        parser.error("--threshold must be between 0 and 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        return run_traffic(args)
    except (OSError, ValueError) as exc:
        print(f"Traffic simulator could not start or save its results: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
