"""Robustness (Monte Carlo) study: is the measurement stack right on average, or just lucky once?

One simulated H1 is one draw. This module re-simulates the full world under many random
seeds and, for each seed, reruns last-touch attribution (SQL) and every experiment. Across
seeds it reports, per channel and method:

  bias          mean (estimate / truth - 1); ~0 means unbiased
  MAPE          mean absolute % error
  coverage      share of 95% CIs that contain the truth; should be ~95%
  CI width      mean width of the 95% CI, in conversions
  power         share of runs with p < 0.05

and the distribution of last-touch over-credit vs. the true causal effect.

    python -m spendiq.robustness --seeds 30
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from . import config as C
from .experiments import run_all
from .export import stable_csv
from .generate_data import generate
from .warehouse import Warehouse


def run_seed(seed: int, n_users: int = C.N_USERS) -> pd.DataFrame:
    tables = generate(n_users=n_users, seed=seed)
    truth = tables["ground_truth_incrementality"].set_index("channel").true_incremental_conversions
    n_conv = len(tables["conversions"])

    wh = Warehouse("duckdb", duckdb_path=":memory:")
    wh.load_tables({k: v for k, v in tables.items() if k in ("campaigns", "touchpoints", "conversions", "orders")})
    wh.run_file(C.SQL_DIR / "01_staging.sql")
    wh.run_file(C.SQL_DIR / "10_attribution_models.sql")
    lt = wh.query("SELECT channel, SUM(credit) AS conv FROM attribution_credits "
                  "WHERE model = 'last_touch' GROUP BY 1").set_index("channel").conv
    wh.close()

    exp = run_all(tables["lift_study_users"], tables["geo_experiment_daily"], n_conv)
    rows = []
    for _, e in exp.iterrows():
        ch, t = e.channel, truth[e.channel]
        variants = [("geo_holdout" if e.design == "geo_holdout" else "user_holdout_cuped",
                     e.incremental_conversions, e.incremental_ci_low, e.incremental_ci_high, e.p_value)]
        if "raw_incremental_conversions" in e and pd.notna(e.raw_incremental_conversions):
            variants.append(("user_holdout_unadjusted", e.raw_incremental_conversions,
                             e.raw_incremental_ci_low, e.raw_incremental_ci_high, e.raw_p_value))
        for method, est, lo, hi, p in variants:
            rows.append(dict(seed=seed, channel=ch, method=method, truth=t, estimate=est,
                             ci_low=lo, ci_high=hi, p_value=p,
                             variance_reduction=e.get("cuped_variance_reduction", np.nan)
                             if method == "user_holdout_cuped" else np.nan))
        rows.append(dict(seed=seed, channel=ch, method="last_touch", truth=t, estimate=lt.get(ch, 0.0),
                         ci_low=np.nan, ci_high=np.nan, p_value=np.nan, variance_reduction=np.nan))
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    r = runs.assign(
        rel_error=runs.estimate / runs.truth - 1,
        covered=(runs.truth >= runs.ci_low) & (runs.truth <= runs.ci_high),
        ci_width=runs.ci_high - runs.ci_low,
        significant=runs.p_value < 0.05,
    )
    has_ci = r.ci_low.notna()
    g = r.groupby(["channel", "method"])
    out = pd.DataFrame(dict(
        n_seeds=g.seed.nunique(),
        bias=g.rel_error.mean(),
        mape=g.rel_error.apply(lambda s: s.abs().mean()),
        over_credit_x=g.apply(lambda d: (d.estimate / d.truth).mean(), include_groups=False),
        over_credit_x_sd=g.apply(lambda d: (d.estimate / d.truth).std(), include_groups=False),
        coverage=r[has_ci].groupby(["channel", "method"]).covered.mean(),
        mean_ci_width=r[has_ci].groupby(["channel", "method"]).ci_width.mean(),
        power=r[has_ci].groupby(["channel", "method"]).significant.mean(),
        mean_variance_reduction=g.variance_reduction.mean(),
    ))
    return out.reset_index()


def make_chart(summary: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .export import AQUA, BLUE, INK_2, ORANGE, _style

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    s = summary[summary.method != "last_touch"].copy()
    s["label"] = s.channel + "  ·  " + s.method.map({
        "user_holdout_unadjusted": "user holdout", "user_holdout_cuped": "user holdout + CUPED",
        "geo_holdout": "geo holdout"})
    s = s.sort_values(["channel", "method"], ascending=[False, True]).reset_index(drop=True)
    colors = s.method.map({"user_holdout_unadjusted": BLUE, "user_holdout_cuped": AQUA, "geo_holdout": ORANGE})
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
    ax.barh(y, s.coverage * 100, 0.6, color=colors, zorder=3)
    ax.axvline(95, color=INK_2, lw=1, ls="--", zorder=2)
    ax.text(94.5, -0.75, "95% target", fontsize=8.5, color=INK_2, va="center", ha="right")
    for yi, row in s.iterrows():
        ax.text(1.5, yi, f"bias {row.bias:+.1%}  ·  avg error {row.mape:.0%}", va="center", fontsize=8.5, color="white", zorder=4)
        ax.text(row.coverage * 100 - 1.5, yi, f"{row.coverage:.0%}", va="center", ha="right",
                fontsize=9, color="white", fontweight="bold", zorder=4)
    ax.set_yticks(y, s.label)
    ax.set_xlim(0, 102)
    ax.set_ylim(-1.2, len(s) - 0.5)
    ax.set_xlabel("Share of 95% confidence intervals that contain the true effect (%)", color=INK_2)
    n = int(s.n_seeds.max())
    _style(ax, f"Experiments stay unbiased across {n} simulated worlds",
           "95% CI coverage (bar), bias and average error per channel and method")
    fig.tight_layout()
    fig.savefig(C.IMG_DIR / "robustness_coverage.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Monte Carlo robustness study")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--users", type=int, default=C.N_USERS)
    a = ap.parse_args()
    t0 = time.time()
    runs = []
    for s in range(a.seeds):
        runs.append(run_seed(1000 + s, a.users))
        print(f"  seed {s + 1}/{a.seeds} done ({time.time() - t0:.0f}s)")
    runs = pd.concat(runs, ignore_index=True)
    summary = summarize(runs)
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stable_csv(runs, C.OUTPUT_DIR / "robustness_runs.csv")
    stable_csv(summary, C.OUTPUT_DIR / "robustness_summary.csv")
    make_chart(summary)
    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
