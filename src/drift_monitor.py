"""Drift monitoring flow (component F): predictions table -> drift check -> results -> retraining.

Each run of the Prefect flow `drift-monitoring`:
    1. reads the sessions the API scored in the last DRIFT_WINDOW_MINUTES (at most DRIFT_MAX_ROWS,
       the newest ones) from the `predictions` table (api/db.py, component D)
    2. compares them with the training split, feature by feature (src/drift.py)
    3. writes the window result to `monitoring_metrics`, the table Grafana's drift panels and
       alerts read (component G's contract, monitoring/postgres/monitoring.sql), plus F's own
       audit rows: `drift_runs` (one per check, with the retraining decision) and
       `drift_features` (one per feature)
    4. if drift is found, starts the "retrain" deployment of the training flow
       (request_retraining("drift") in src/training_flow.py, component C), at most once per
       RETRAIN_COOLDOWN_MINUTES so a lasting drift does not start a new training on every check

With fewer than DRIFT_MIN_ROWS sessions in the window nothing is measured: `drift_runs` records
"not_enough_data" and no `monitoring_metrics` row is written, so Grafana shows the monitor as
waiting instead of reporting "no drift".

How to run (from the repo root; needs data/processed/train_raw.csv, see data/README.md):
    python src/drift_monitor.py                 # one check now
    python src/drift_monitor.py --dry-run       # one check, never asks for retraining
    python src/drift_monitor.py --serve         # check every MONITOR_INTERVAL_MINUTES (default 5)

Settings (environment variables, all optional):
    DATABASE_URL               same database as the API (default: sqlite:///predictions.db in the repo)
    REFERENCE_DATA_PATH        training sessions (default: data/processed/train_raw.csv)
    DRIFT_WINDOW_MINUTES       length of the checked window, ending now (default 10)
    DRIFT_MAX_ROWS             at most this many (newest) sessions of the window (default 500)
    DRIFT_MIN_ROWS             fewer sessions than this: no decision (default 100)
    DRIFT_DATA_SOURCE          label stored with each window, e.g. "live" or "drift-replay" (default "live")
    DRIFT_SHARE_THRESHOLD      share of drifted features that counts as drift (default 0.3)
    MONITOR_INTERVAL_MINUTES   schedule of --serve (default 5)
    RETRAIN_COOLDOWN_MINUTES   minimum time between two retraining requests (default 60)
    DRIFT_RETRAIN              "false" turns retraining requests off (default "true")
"""

import argparse
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    inspect,
    select,
)

ROOT = Path(__file__).resolve().parents[1]
# drift.py and training_flow.py are in src/, the shared schema in notebooks/
for _path in (ROOT / "src", ROOT / "notebooks"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from drift import NotEnoughDataError, compute_drift, load_reference  # noqa: E402

FLOW_NAME = "drift-monitoring"
# Written by the API (api/db.py, component D). Its columns are read from the database, so this
# module does not import the api package, which the training image does not contain.
PREDICTIONS_TABLE = "predictions"

metadata = MetaData()

# Component G's read contract (monitoring/postgres/monitoring.sql creates it in PostgreSQL first;
# create_all only adds it where it does not exist yet, e.g. a local SQLite file)
monitoring_metrics = Table(
    "monitoring_metrics",
    metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
    Column("window_start", DateTime(timezone=True), nullable=False),
    Column("window_end", DateTime(timezone=True), nullable=False),
    Column("dataset_drift", Boolean, nullable=False),
    Column("drift_share", Float, nullable=False),
    Column("drift_threshold", Float, nullable=False),
    Column("sample_count", Integer, nullable=False),
    Column("n_reference", Integer),
    Column("n_drifted", Integer),
    Column("engine", Text, nullable=False),
    Column("accuracy", Float),  # left empty: the API logs have no purchase labels
    Column("f1", Float),
    Column("model_version", Text),
    Column("data_source", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

# One row per monitoring run
drift_runs = Table(
    "drift_runs",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_at", DateTime(timezone=True), nullable=False, index=True),
    Column("status", String(16), nullable=False),  # "drift", "no_drift" or "not_enough_data"
    Column("window_start", DateTime(timezone=True)),  # time bounds of the checked window
    Column("window_end", DateTime(timezone=True)),
    Column("n_reference", Integer),
    Column("n_current", Integer, nullable=False),
    Column("n_features", Integer),
    Column("n_drifted", Integer),
    Column("share_drifted", Float),
    Column("threshold", Float, nullable=False),
    Column("drift_detected", Boolean, nullable=False),
    Column("engine", String(16)),  # "evidently" or "scipy" (see src/drift.py)
    Column("retrain_requested", Boolean, nullable=False),
    Column("retrain_run", String(128)),  # name of the Prefect flow run that was started
    Column("detail", Text),
)

# One row per feature and run: the test used, its score, and whether the feature drifted
drift_features = Table(
    "drift_features",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", Integer, ForeignKey("drift_runs.id"), nullable=False, index=True),
    Column("run_at", DateTime(timezone=True), nullable=False),
    Column("feature", String(64), nullable=False),
    Column("column_type", String(8)),
    Column("stattest", String(64)),
    Column("score", Float),
    Column("drifted", Boolean),
)


@dataclass(frozen=True)
class MonitorSettings:
    database_url: str
    window_minutes: float
    max_rows: int
    min_rows: int
    threshold: float
    interval_minutes: float
    cooldown_minutes: float
    retrain: bool
    data_source: str = "live"


def get_settings() -> MonitorSettings:
    return MonitorSettings(
        database_url=os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'predictions.db'}"),
        window_minutes=float(os.getenv("DRIFT_WINDOW_MINUTES", "10")),
        max_rows=int(os.getenv("DRIFT_MAX_ROWS", "500")),
        min_rows=int(os.getenv("DRIFT_MIN_ROWS", "100")),
        threshold=float(os.getenv("DRIFT_SHARE_THRESHOLD", "0.3")),
        interval_minutes=float(os.getenv("MONITOR_INTERVAL_MINUTES", "5")),
        cooldown_minutes=float(os.getenv("RETRAIN_COOLDOWN_MINUTES", "60")),
        retrain=os.getenv("DRIFT_RETRAIN", "true").strip().lower() not in ("false", "0", "no"),
        data_source=os.getenv("DRIFT_DATA_SOURCE", "live"),
    )


def _utc(value) -> datetime | None:
    """SQLite gives naive datetimes, PostgreSQL aware ones: make both aware (UTC)."""
    if value is None or pd.isna(value):
        return None
    value = pd.Timestamp(value).to_pydatetime()
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


class DriftStore:
    """Reads the API's predictions and keeps the monitoring results, in one database."""

    def __init__(self, database_url: str):
        # pool_pre_ping: reconnect quietly if Postgres was restarted
        self.engine = create_engine(database_url, pool_pre_ping=True)

    def create_tables(self) -> None:
        metadata.create_all(self.engine)

    def load_window(self, start: datetime, end: datetime, max_rows: int) -> pd.DataFrame:
        """Sessions scored in [start, end), at most the newest `max_rows`, oldest first.

        Empty if the API has not written any yet.
        """
        if not inspect(self.engine).has_table(PREDICTIONS_TABLE):
            return pd.DataFrame(columns=["id", "created_at", "model_version"])
        predictions = Table(PREDICTIONS_TABLE, MetaData(), autoload_with=self.engine)
        query = (
            select(predictions)
            .where(predictions.c.created_at >= start, predictions.c.created_at < end)
            .order_by(predictions.c.id.desc())
            .limit(max_rows)
        )
        with self.engine.connect() as conn:
            df = pd.read_sql(query, conn)
        return df.sort_values("id").reset_index(drop=True)

    def last_retrain_at(self) -> datetime | None:
        query = select(func.max(drift_runs.c.run_at)).where(drift_runs.c.retrain_requested.is_(True))
        with self.engine.connect() as conn:
            return _utc(conn.execute(query).scalar())

    def save(self, run: dict, features: list[dict], window_result: dict | None) -> int:
        """Insert the run, its feature rows and the window result (for Grafana) in one transaction."""
        with self.engine.begin() as conn:
            run_id = conn.execute(drift_runs.insert().values(**run)).inserted_primary_key[0]
            if features:
                conn.execute(drift_features.insert(), [{**f, "run_id": run_id} for f in features])
            if window_result:
                conn.execute(monitoring_metrics.insert().values(**window_result))
        return int(run_id)


def request_retraining(reason: str = "drift"):
    """Start the training flow's "retrain" deployment (component C). Needs PREFECT_API_URL."""
    from training_flow import request_retraining as start_retraining_run

    return start_retraining_run(reason)


def run_check(
    store,
    reference: pd.DataFrame,
    settings: MonitorSettings,
    retrain_fn: Callable[[str], object] = request_retraining,
    now: datetime | None = None,
) -> dict:
    """One monitoring run without Prefect: check, decide on retraining, store. Returns a summary."""
    now = now or datetime.now(timezone.utc)
    start = now - timedelta(minutes=settings.window_minutes)
    store.create_tables()
    current = store.load_window(start, now, settings.max_rows)
    run = {
        "run_at": now,
        "window_start": start,
        "window_end": now,
        "n_current": len(current),
        "threshold": settings.threshold,
        "drift_detected": False,
        "retrain_requested": False,
    }

    try:
        result = compute_drift(reference, current, threshold=settings.threshold, min_rows=settings.min_rows)
    except NotEnoughDataError as e:
        run.update(status="not_enough_data", detail=str(e))
        run_id = store.save(run, [], None)
        return {"run_id": run_id, "status": "not_enough_data", "drift_detected": False,
                "drifted_features": [], "retrain_requested": False, "message": str(e)}

    details = [result.note] if result.note else []
    run.update(
        status="drift" if result.drift_detected else "no_drift",
        n_reference=result.n_reference,
        n_features=result.n_columns,
        n_drifted=result.n_drifted,
        share_drifted=result.share_drifted,
        drift_detected=result.drift_detected,
        engine=result.engine,
    )

    if result.drift_detected and not settings.retrain:
        details.append("Retraining requests are turned off (dry run or DRIFT_RETRAIN=false).")
    elif result.drift_detected:
        last = store.last_retrain_at()
        cooldown = timedelta(minutes=settings.cooldown_minutes)
        if last is not None and now - last < cooldown:
            details.append(f"Retraining was already requested at {last.isoformat()}; "
                           f"cooldown of {settings.cooldown_minutes:g} minutes.")
        else:
            try:
                flow_run = retrain_fn("drift")
            except Exception as e:  # noqa: BLE001 - e.g. Prefect server not reachable: keep the check result
                details.append(f"Retraining request failed: {e}")
            else:
                run.update(retrain_requested=True, retrain_run=str(getattr(flow_run, "name", flow_run))[:128])

    run["detail"] = " ".join(details) or None
    features = [
        {"run_at": now, "feature": c.column, "column_type": c.column_type, "stattest": c.stattest,
         "score": c.score, "drifted": c.drifted}
        for c in result.columns.values()
    ]
    versions = sorted({str(v) for v in current["model_version"].dropna()})
    window_result = {
        "window_start": start,
        "window_end": now,
        "dataset_drift": result.drift_detected,
        "drift_share": float(result.share_drifted),
        "drift_threshold": float(result.threshold),
        "sample_count": result.n_current,
        "n_reference": result.n_reference,
        "n_drifted": result.n_drifted,
        "engine": result.engine,
        "model_version": ",".join(versions) or None,
        "data_source": settings.data_source,
    }
    run_id = store.save(run, features, window_result)
    message = result.summary()
    if run["retrain_requested"]:
        message += f" Retraining requested ({run['retrain_run']})."
    elif run["detail"]:
        message += f" {run['detail']}"
    return {"run_id": run_id, "status": run["status"], "drift_detected": result.drift_detected,
            "share_drifted": result.share_drifted, "drifted_features": result.drifted_columns(),
            "retrain_requested": run["retrain_requested"], "message": message}


# NO_CACHE: inputs are DataFrames and a database store, and every run must really check again
@task(cache_policy=NO_CACHE)
def load_reference_data() -> pd.DataFrame:
    return load_reference()


@task(cache_policy=NO_CACHE)
def check_and_store(store, reference, settings, retrain_fn) -> dict:
    return run_check(store, reference, settings, retrain_fn)


@flow(name=FLOW_NAME, log_prints=True)
def drift_monitoring(retrain: bool = True, window_minutes: float | None = None) -> dict:
    """Compare the recently scored sessions with the training data; ask for retraining on drift."""
    settings = get_settings()
    overrides = {"retrain": settings.retrain and retrain}
    if window_minutes:
        overrides["window_minutes"] = window_minutes
    settings = replace(settings, **overrides)
    store = DriftStore(settings.database_url)
    reference = load_reference_data()
    summary = check_and_store(store, reference, settings, request_retraining)
    print(summary["message"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drift monitoring flow (component F).")
    parser.add_argument("--serve", action="store_true", help="run on a schedule (MONITOR_INTERVAL_MINUTES)")
    parser.add_argument("--dry-run", action="store_true", help="check and store, never ask for retraining")
    parser.add_argument("--window-minutes", type=float, help="length of the checked window (default 10)")
    args = parser.parse_args()
    params = {"retrain": not args.dry_run, "window_minutes": args.window_minutes}
    if args.serve:
        minutes = get_settings().interval_minutes
        drift_monitoring.serve(
            name=f"every-{minutes:g}-minutes", interval=timedelta(minutes=minutes), parameters=params
        )
    else:
        drift_monitoring(**params)
