"""Run the SQL data quality checks and gate the pipeline on them."""
from __future__ import annotations

import pandas as pd

from . import config as C


class DataQualityError(RuntimeError):
    """Raised when an error-severity check fails: downstream results would be wrong."""


def run_checks(wh, fail_on_error: bool = True) -> pd.DataFrame:
    wh.run_file(C.SQL_DIR / "40_data_quality.sql")
    dq = wh.table("dq_results")
    dq["failed_rows"] = dq.failed_rows.fillna(0).astype(int)
    dq["status"] = "pass"
    dq.loc[(dq.failed_rows > 0) & (dq.severity == "warning"), "status"] = "warn"
    dq.loc[(dq.failed_rows > 0) & (dq.severity == "error"), "status"] = "fail"
    dq["failed_pct"] = dq.failed_rows / dq.total_rows.where(dq.total_rows > 0)

    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dq.sort_values("check_name").to_csv(C.OUTPUT_DIR / "data_quality_report.csv", index=False)
    counts = dq.status.value_counts()
    print(f"  data quality: {counts.get('pass', 0)} pass, {counts.get('warn', 0)} warn, "
          f"{counts.get('fail', 0)} fail ({len(dq)} checks)")
    for _, r in dq[dq.status != "pass"].iterrows():
        print(f"    [{r.status}] {r.check_name}: {r.failed_rows:,} of {r.total_rows:,} rows")

    failed = dq[dq.status == "fail"]
    if fail_on_error and len(failed):
        raise DataQualityError("failed checks: " + ", ".join(failed.check_name))
    return dq
