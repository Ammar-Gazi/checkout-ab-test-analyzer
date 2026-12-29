"""DuckDB database builder and SQL query runner.

Loads raw Parquet telemetry into an embedded DuckDB database and executes
transparent SQL transformations stored under `sql/`.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SQL_DIR = ROOT_DIR / "sql"
DEFAULT_DB_PATH = DATA_DIR / "ab_test.duckdb"


def build_duckdb(
    db_path: Path = DEFAULT_DB_PATH,
    primary_parquet: Path = RAW_DIR / "experiment_events.parquet",
    srm_parquet: Path = RAW_DIR / "srm_case_study.parquet",
) -> Path:
    """Create or refresh the DuckDB database from Parquet files using SQL scripts."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    try:
        primary_posix = primary_parquet.resolve().as_posix()
        srm_posix = srm_parquet.resolve().as_posix()

        schema_sql = (SQL_DIR / "01_schema_and_load.sql").read_text(encoding="utf-8")
        schema_sql = schema_sql.replace("{{PRIMARY_PARQUET}}", primary_posix)
        schema_sql = schema_sql.replace("{{SRM_PARQUET}}", srm_posix)
        con.execute(schema_sql)

        metrics_sql = (SQL_DIR / "03_experiment_metrics.sql").read_text(encoding="utf-8")
        con.execute(metrics_sql)
    finally:
        con.close()

    return db_path


def query_df(sql: str, db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Run a read-only SQL query against the project DuckDB database."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        return con.execute(sql).df()
    finally:
        con.close()


def ensure_database(db_path: Path = DEFAULT_DB_PATH) -> Path:
    """Build DuckDB automatically if it doesn't exist yet (useful on Streamlit Cloud)."""
    if not db_path.exists():
        build_duckdb(db_path=db_path)
    return db_path


if __name__ == "__main__":
    path = build_duckdb()
    print(f"DuckDB built at: {path}")
