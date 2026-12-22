"""Tableau-ready extracts and static README charts."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

TABLEAU_TABLES = [
    "mart_channel_model_kpis",       # Dashboard 1: attribution model comparison
    "mart_campaign_model_kpis",      # Dashboard 1: campaign drill-down
    "mart_attribution_comparison",   # Dashboard 1: credit share swing vs. last touch
    "mart_path_diagnostics",         # Dashboard 1: journey length
    "mart_channel_weekly",           # Dashboard 2: spend & conversion trends
    "geo_experiment_daily",          # Dashboard 2: geo test time series
    "mart_reconciliation",           # Dashboard 3: attributed vs. incremental
    "mart_budget_recommendation",    # Dashboard 3: budget reallocation
    "mart_budget_plan_comparison",   # Dashboard 3: value of measurement
]

# validated categorical palette (light mode), fixed order
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def stable_csv(df: pd.DataFrame, path) -> None:
    """Write a CSV that is byte-identical across reruns: rows sorted, floats rounded.

    DuckDB aggregates in parallel, so row order and the last float digits can vary
    from run to run; without this, every rerun would show spurious diffs in git.
    """
    out = df.copy()
    floats = out.select_dtypes("float").columns
    out[floats] = out[floats].round(6)
    keys = [c for c in out.columns if c not in floats]
    if keys:
        out = out.sort_values(keys, kind="stable")
    out.to_csv(path, index=False)


def export_tableau(wh) -> None:
    C.TABLEAU_DIR.mkdir(parents=True, exist_ok=True)
    for t in TABLEAU_TABLES:
        stable_csv(wh.table(t), C.TABLEAU_DIR / f"{t}.csv")
    stable_csv(pd.read_csv(C.OUTPUT_DIR / "experiment_results.csv"), C.TABLEAU_DIR / "experiment_results.csv")


def _style(ax, title: str, subtitle: str | None = None) -> None:
    ax.set_title(title, loc="left", fontsize=13, color=INK, fontweight="bold", pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK_2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_charts(recon: pd.DataFrame, experiments: pd.DataFrame, plans: pd.DataFrame) -> None:
    C.IMG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    r = recon.sort_values("spend")
    ch = r.channel.tolist()
    y = np.arange(len(ch))

    # 1. attribution vs incrementality --------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
    h = 0.26
    ax.barh(y + h, r.conv_last_touch, h * 0.9, color=BLUE, label="Last-touch attribution")
    ax.barh(y, r.conv_markov, h * 0.9, color=ORANGE, label="Markov multi-touch")
    xerr = np.vstack([r.exp_incremental_conversions - r.exp_ci_low, r.exp_ci_high - r.exp_incremental_conversions])
    ax.barh(y - h, r.exp_incremental_conversions, h * 0.9, color=AQUA, label="Experiment (95% CI)",
            xerr=xerr, error_kw=dict(ecolor=INK_2, lw=1, capsize=2))
    ax.scatter(r.true_incremental_conversions, y - h, marker="|", s=260, color=INK, zorder=5,
               label="True incremental (simulation)")
    ax.set_yticks(y, ch)
    ax.set_xlabel("Conversions credited, Jan–Jun 2026", color=INK_2)
    _style(ax, "Last-touch over-credits Google Ads and Programmatic ~3x, under-credits TikTok",
           "Credited conversions by method vs. the true causal effect")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(C.IMG_DIR / "attribution_vs_incrementality.png")
    plt.close(fig)

    # 2. reported vs incremental CAC ------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=200)
    h = 0.36
    ax.barh(y + h / 2, r.cac_last_touch, h * 0.9, color=BLUE, label="Last-touch CAC")
    ax.barh(y - h / 2, r.cac_incremental, h * 0.9, color=AQUA, label="Incremental CAC (experiments)")
    for yi, (a, b) in enumerate(zip(r.cac_last_touch, r.cac_incremental)):
        ax.text(a + 3, yi + h / 2, f"${a:,.0f}", va="center", fontsize=8.5, color=INK)
        ax.text(b + 3, yi - h / 2, f"${b:,.0f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, ch)
    _style(ax, "Incremental CAC flips the channel ranking",
           "Programmatic looks cheap on last-touch but is the costliest per incremental customer; TikTok the reverse")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(C.IMG_DIR / "cac_reported_vs_incremental.png")
    plt.close(fig)

    # 3. experiment lift forest plot ------------------------------------------------------
    e = experiments.set_index("channel").loc[ch].reset_index()
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=200)
    ax.errorbar(e.relative_lift * 100, y, xerr=[(e.relative_lift - e.lift_ci_low) * 100, (e.lift_ci_high - e.relative_lift) * 100],
                fmt="o", color=BLUE, ecolor=BLUE, elinewidth=2, capsize=0, markersize=8)
    ax.axvline(0, color=INK_2, lw=1)
    for yi, row in e.iterrows():
        label = f"{row.relative_lift:+.1%}  (p={row.p_value:.3f}, {row.design.replace('_', ' ')})"
        ax.text(row.lift_ci_high * 100 + 1, yi, label, va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, ch)
    ax.set_xlim(min(-2, e.lift_ci_low.min() * 100 - 2), e.lift_ci_high.max() * 100 + 28)
    ax.set_xlabel("Relative lift in conversions, ads on vs. off (%)", color=INK_2)
    _style(ax, "Holdout experiments: measured lift with 95% confidence intervals")
    fig.tight_layout()
    fig.savefig(C.IMG_DIR / "experiment_lift.png")
    plt.close(fig)

    # 4. value of measurement -------------------------------------------------------------
    p = plans[plans.plan != "current"].copy()
    names = {"last_touch_guided": "Last-touch", "linear_mta_guided": "Linear MTA", "markov_mta_guided": "Markov MTA",
             "experiments_guided": "Experiments (SpendIQ)", "ground_truth_guided": "Ground truth (ceiling)"}
    p["label"] = p.plan.map(names)
    p = p.sort_values("vs_current_pct")
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=200)
    colors = [AQUA if "experiments" in pl else (INK_2 if "truth" in pl else BLUE) for pl in p.plan]
    yy = np.arange(len(p))
    ax.barh(yy, p.vs_current_pct * 100, 0.6, color=colors)
    for yi, v in zip(yy, p.vs_current_pct):
        ax.text(max(v, 0) * 100 + 0.05, yi, f"{v:+.1%}", va="center", ha="left", fontsize=9, color=INK)
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_yticks(yy, p.label)
    ax.set_xlabel("Change in incremental revenue at flat spend (%)", color=INK_2)
    _style(ax, "Budgets built on experiments beat budgets built on attribution",
           "Each plan optimized on its own signal, then scored on the TRUE response curves (simulation ground truth)")
    fig.tight_layout()
    fig.savefig(C.IMG_DIR / "budget_plan_comparison.png")
    plt.close(fig)
