"""Warehouse abstraction: run the same SQL on Snowflake (production) or DuckDB (local dev).

Backend is chosen with SPENDIQ_BACKEND=snowflake|duckdb (default: duckdb).
Snowflake credentials come from standard env vars:
  SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD (or SNOWFLAKE_PRIVATE_KEY_PATH),
  SNOWFLAKE_ROLE, SNOWFLAKE_WAREHOUSE, SNOWFLAKE_DATABASE, SNOWFLAKE_SCHEMA
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

from . import config as C

RAW_TABLES = [
    "campaigns", "ad_spend_daily", "users", "touchpoints", "conversions", "orders",
    "lift_study_users", "geo_experiment_daily", "ground_truth_incrementality",
]


def split_sql(text: str) -> list[str]:
    """Split a SQL file into statements (strips -- comments; no semicolons inside literals)."""
    text = re.sub(r"--[^\n]*", "", text)
    return [s.strip() for s in text.split(";") if s.strip()]


_LISTAGG = re.compile(
    r"LISTAGG\((?P<expr>[^,]+),\s*(?P<sep>'[^']*')\)\s*WITHIN GROUP\s*\(ORDER BY (?P<ord>[^)]+)\)",
    re.IGNORECASE,
)


def to_duckdb(sql: str) -> str:
    """Translate the few Snowflake-only constructs we use into DuckDB syntax.

    The SQL files are written for Snowflake; this shim keeps local runs working.
      LISTAGG(x, sep) WITHIN GROUP (ORDER BY y)  ->  STRING_AGG(x, sep ORDER BY y)
    """
    return _LISTAGG.sub(lambda m: f"STRING_AGG({m['expr']}, {m['sep']} ORDER BY {m['ord']})", sql)


class Warehouse:
    def __init__(self, backend: str | None = None, duckdb_path: str | None = None):
        """duckdb_path: override the DuckDB file; ':memory:' for a throwaway in-memory warehouse."""
        self.backend = (backend or os.getenv("SPENDIQ_BACKEND", "duckdb")).lower()
        if self.backend == "duckdb":
            import duckdb

            if duckdb_path is None:
                C.DATA_DIR.mkdir(parents=True, exist_ok=True)
                duckdb_path = str(C.DUCKDB_PATH)
            self.con = duckdb.connect(duckdb_path)
        elif self.backend == "snowflake":
            import snowflake.connector  # pip install snowflake-connector-python[pandas]

            self.con = snowflake.connector.connect(
                account=os.environ["SNOWFLAKE_ACCOUNT"],
                user=os.environ["SNOWFLAKE_USER"],
                password=os.getenv("SNOWFLAKE_PASSWORD"),
                private_key_file=os.getenv("SNOWFLAKE_PRIVATE_KEY_PATH"),
                role=os.getenv("SNOWFLAKE_ROLE"),
                warehouse=os.getenv("SNOWFLAKE_WAREHOUSE", "SPENDIQ_WH"),
                database=os.getenv("SNOWFLAKE_DATABASE", "SPENDIQ"),
                schema=os.getenv("SNOWFLAKE_SCHEMA", "ANALYTICS"),
            )
        else:
            raise ValueError(f"unknown backend {self.backend!r}")

    # ------------------------------------------------------------------ io
    def load_df(self, name: str, df: pd.DataFrame) -> None:
        if self.backend == "duckdb":
            self.con.register("_tmp_df", df)
            self.con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_df")
            self.con.unregister("_tmp_df")
        else:
            from snowflake.connector.pandas_tools import write_pandas

            out = df.copy()
            out.columns = [c.upper() for c in out.columns]
            write_pandas(self.con, out, name.upper(), auto_create_table=True, overwrite=True,
                         use_logical_type=True)

    def load_raw(self, raw_dir: Path = C.RAW_DIR) -> None:
        for t in RAW_TABLES:
            df = pd.read_csv(raw_dir / f"{t}.csv")
            for col in df.columns:
                if col.endswith("_ts"):
                    df[col] = pd.to_datetime(df[col])
                elif col in ("date", "first_seen_date"):
                    df[col] = pd.to_datetime(df[col]).dt.date
            self.load_df(t, df)

    def load_tables(self, tables: dict[str, pd.DataFrame]) -> None:
        """Load in-memory DataFrames (e.g. straight from generate_data.generate())."""
        for name, df in tables.items():
            self.load_df(name, df)

    def execute(self, sql: str) -> None:
        if self.backend == "duckdb":
            self.con.execute(to_duckdb(sql))
        else:
            self.con.cursor().execute(sql)

    def run_file(self, path: Path) -> None:
        for stmt in split_sql(path.read_text()):
            self.execute(stmt)

    def query(self, sql: str) -> pd.DataFrame:
        if self.backend == "duckdb":
            return self.con.execute(sql).df()
        cur = self.con.cursor()
        cur.execute(sql)
        df = cur.fetch_pandas_all()
        df.columns = [c.lower() for c in df.columns]
        return df

    def table(self, name: str) -> pd.DataFrame:
        return self.query(f"SELECT * FROM {name}")

    def close(self) -> None:
        self.con.close()
