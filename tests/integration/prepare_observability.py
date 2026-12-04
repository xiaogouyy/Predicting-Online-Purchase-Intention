"""Prepare the disposable CI PostgreSQL for Grafana's read-only datasource."""

import os
from pathlib import Path

from sqlalchemy import create_engine, text


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    engine = create_engine(os.environ["DATABASE_URL"])
    with engine.begin() as connection:
        connection.exec_driver_sql((root / "monitoring/postgres/monitoring.sql").read_text())
        # CI-only role; the password is provided by the job, not stored in project configs.
        connection.execute(text("CREATE ROLE grafana_reader LOGIN"))
        statement = connection.execute(text(
            "SELECT format('ALTER ROLE grafana_reader PASSWORD %L', CAST(:password AS text))"
        ), {"password": os.environ["GRAFANA_DB_PASSWORD"]}).scalar_one()
        connection.exec_driver_sql(statement)
        connection.exec_driver_sql("GRANT USAGE ON SCHEMA public TO grafana_reader")
        connection.exec_driver_sql("GRANT SELECT ON monitoring_metrics TO grafana_reader")
    engine.dispose()
