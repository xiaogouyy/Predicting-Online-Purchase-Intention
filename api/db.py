"""Write every prediction to the database, one row per scored session.

The drift monitor (component F) reads this table, so each of the 17 input features is its
own column: Evidently can compare it with the training data without unpacking JSON.
Works with PostgreSQL in docker-compose and with SQLite on a laptop or in unit tests.
"""

import uuid
from collections.abc import Iterable
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
)

from api.schemas import FEATURE_COLUMNS

_INT = [
    "Administrative",
    "Informational",
    "ProductRelated",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]
_STR = ["Month", "VisitorType"]
_BOOL = ["Weekend"]


def _feature_column(name: str) -> Column:
    if name in _INT:
        return Column(name, Integer, nullable=False)
    if name in _STR:
        return Column(name, String(32), nullable=False)
    if name in _BOOL:
        return Column(name, Boolean, nullable=False)
    return Column(name, Float, nullable=False)


metadata = MetaData()

predictions = Table(
    "predictions",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("request_id", String(36), nullable=False, index=True),
    Column("model_version", String(32)),
    *[_feature_column(name) for name in FEATURE_COLUMNS],
    Column("probability", Float, nullable=False),
    Column("threshold", Float, nullable=False),
    Column("will_purchase", Boolean, nullable=False),
)


class PredictionStore:
    """Thin wrapper around one SQLAlchemy engine."""

    def __init__(self, database_url: str):
        # pool_pre_ping: reconnect quietly if Postgres was restarted
        self.engine = create_engine(database_url, pool_pre_ping=True)

    def create_tables(self) -> None:
        metadata.create_all(self.engine)

    def write(
        self,
        sessions: Iterable[dict],
        probabilities: Iterable[float],
        threshold: float,
        model_version: str | None,
    ) -> str:
        """Insert one row per session in a single transaction and return the request id."""
        request_id = str(uuid.uuid4())
        created_at = datetime.now(timezone.utc)
        rows = [
            {
                **session,
                "created_at": created_at,
                "request_id": request_id,
                "model_version": model_version,
                "probability": float(p),
                "threshold": threshold,
                "will_purchase": bool(p >= threshold),
            }
            for session, p in zip(sessions, probabilities)
        ]
        with self.engine.begin() as conn:
            conn.execute(predictions.insert(), rows)
        return request_id
