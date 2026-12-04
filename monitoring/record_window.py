"""One-off G integration check: compute F's drift result from a real prediction window.

This is a verification command, not F's scheduled monitor or retraining flow.
It reads the API's predictions and inserts one measured result into G's SQL contract.
"""

import argparse
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import URL, create_engine, text

ROOT = Path(__file__).resolve().parents[1]


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("Use a timestamp with a timezone, for example 2026-12-04T01:00:00Z")
    return parsed.astimezone(timezone.utc)


def load_drift(path):
    if not path.is_file():
        raise FileNotFoundError("F's drift.py is not present; merge PR #38 or pass --drift-module PATH")
    spec = importlib.util.spec_from_file_location("verified_drift", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def database_url():
    if os.getenv("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    return URL.create(
        "postgresql+psycopg", username=os.getenv("POSTGRES_USER", "purchase_intent"),
        password=os.environ["POSTGRES_PASSWORD"], host=os.getenv("POSTGRES_HOST", "127.0.0.1"),
        port=int(os.getenv("POSTGRES_PORT", "5432")), database=os.getenv("POSTGRES_DB", "purchase_intent"),
    )


def record_window(engine, drift, reference, start, end, source, require_evidently=False):
    if start >= end:
        raise ValueError("Window start must be earlier than its end")
    with engine.connect() as connection:
        current = pd.read_sql(text(
            "SELECT * FROM predictions WHERE created_at >= :start AND created_at < :end ORDER BY id"
        ), connection, params={"start": start, "end": end})
    result = drift.compute_drift(reference, current)
    if require_evidently and result.engine != "evidently":
        raise RuntimeError("Evidently did not run; no metric was saved. Use a compatible verification environment.")
    versions = sorted(str(v) for v in current["model_version"].dropna().unique())
    measured = {
        "window_start": start, "window_end": end,
        "dataset_drift": result.drift_detected, "drift_share": result.share_drifted,
        "drift_threshold": result.threshold, "sample_count": result.n_current,
        "n_reference": result.n_reference, "n_drifted": result.n_drifted,
        "engine": result.engine, "model_version": ",".join(versions) or None, "data_source": source,
    }
    # Accuracy/F1 are deliberately omitted: the API logs have no observed ground-truth labels.
    # In particular, original labels cannot be reused after synthetic feature shifts.
    with engine.begin() as connection:
        identifier = connection.execute(text(
            "INSERT INTO monitoring_metrics "
            "(window_start, window_end, dataset_drift, drift_share, drift_threshold, sample_count, "
            "n_reference, n_drifted, engine, model_version, data_source) "
            "VALUES (:window_start, :window_end, :dataset_drift, :drift_share, :drift_threshold, "
            ":sample_count, :n_reference, :n_drifted, :engine, :model_version, :data_source) RETURNING id"
        ), measured).scalar_one()
    return {"id": identifier, **measured, "drifted_columns": result.drifted_columns(),
            "accuracy": None, "f1": None, "engine_note": result.note}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "data/processed/train_raw.csv")
    parser.add_argument("--start", type=timestamp, required=True)
    parser.add_argument("--end", type=timestamp, default=None)
    parser.add_argument("--source", required=True, help="describe the measured traffic, e.g. normal-api-replay")
    parser.add_argument("--drift-module", type=Path, default=ROOT / "src/drift.py")
    parser.add_argument("--require-evidently", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    load_dotenv(ROOT / ".env", override=False)
    engine = create_engine(database_url(), pool_pre_ping=True)
    try:
        drift = load_drift(args.drift_module)
        report = record_window(
            engine, drift, drift.load_reference(args.reference), args.start,
            args.end or datetime.now(timezone.utc), args.source, args.require_evidently,
        )
        serialized = json.dumps(report, indent=2, default=str, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(serialized)
        print(serialized)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
