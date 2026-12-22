"""End-to-end SpendIQ pipeline.

    python -m spendiq.pipeline              # generate data, run everything (DuckDB)
    python -m spendiq.pipeline --skip-generate --no-ai
    SPENDIQ_BACKEND=snowflake python -m spendiq.pipeline

Steps
  1. generate synthetic media + experiment data           (generate_data.py)
  2. load raw tables into the warehouse                     (warehouse.py)
  3. staging, data quality gate, rule-based attribution     (sql/01, sql/40, sql/10)
  4. Markov-chain data-driven attribution in Python         (markov.py) -> loaded back to warehouse
  5. channel KPI marts: CAC, ROAS, CVR, customer value      (sql/20, sql/30)
  6. incrementality experiments with SciPy                  (experiments.py)
  7. reconciliation, method scoring, budget optimization    (reconcile.py)
  8. Tableau extracts + README charts                       (export.py)
  9. AI budget memo with Claude                             (ai_insights.py)
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from . import config as C
from .experiments import run_all
from .markov import markov_attribution
from .reconcile import compare_plans, fit_elasticities, optimize_budget, reconcile, score_methods
from .export import stable_csv
from .warehouse import Warehouse


def run(skip_generate: bool = False, use_ai: bool = True) -> dict:
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not skip_generate:
        print("[1/9] generating synthetic data")
        from .generate_data import generate, write
        write(generate())

    print("[2/9] loading raw tables")
    wh = Warehouse()
    wh.load_raw()

    print("[3/9] SQL staging, data quality gate, rule-based attribution")
    wh.run_file(C.SQL_DIR / "01_staging.sql")
    from .data_quality import run_checks
    run_checks(wh)  # raises DataQualityError if any error-severity check fails
    wh.run_file(C.SQL_DIR / "10_attribution_models.sql")

    print("[4/9] Markov-chain attribution")
    mk = markov_attribution(wh.table("int_user_journeys"))
    tot = wh.query("""
        SELECT SUM(a.credit) AS c, SUM(a.revenue_credit) AS r,
               SUM(a.credit * v.revenue_180d) AS r180, SUM(a.credit * v.gross_profit_180d) AS gp
        FROM attribution_credits a JOIN stg_customer_value v ON v.conversion_id = a.conversion_id
        WHERE a.model = 'linear'""").iloc[0]
    wh.load_df("attribution_channel_markov", pd.DataFrame(dict(
        model="markov", channel=mk.channel,
        attributed_conversions=mk.credit_share * tot.c, attributed_revenue=mk.credit_share * tot.r,
        attributed_revenue_180d=mk.credit_share * tot.r180, attributed_gross_profit_180d=mk.credit_share * tot.gp,
    )))

    print("[5/9] channel KPI marts")
    wh.run_file(C.SQL_DIR / "20_channel_performance.sql")
    wh.run_file(C.SQL_DIR / "30_attribution_comparison.sql")
    kpis = wh.table("mart_channel_model_kpis")

    print("[6/9] incrementality experiments")
    conv = wh.table("stg_conversions")
    value = wh.table("stg_customer_value")
    experiments = run_all(wh.table("lift_study_users"), wh.table("geo_experiment_daily"), len(conv))

    print("[7/9] reconciliation + budget optimization")
    truth = wh.table("ground_truth_incrementality")
    aov, value_180d = round(float(conv.revenue.mean()), 6), round(float(value.revenue_180d.mean()), 6)
    # round inputs: parallel float sums vary in the ~1e-10 digits, and the optimizer's flat
    # optimum would otherwise turn that noise into run-to-run differences
    recon = reconcile(kpis, experiments, truth, aov=aov, value_180d_per_customer=value_180d).round(6)
    scores = score_methods(recon)
    weekly = wh.table("mart_channel_weekly")
    elast = fit_elasticities(weekly).round(6)
    n_weeks = (pd.Timestamp(C.END_DATE) - pd.Timestamp(C.START_DATE)).days / 7 + 1 / 7
    budget = optimize_budget(recon, elast.elasticity, n_weeks, value_180d)
    plans = compare_plans(recon, elast.elasticity, n_weeks, value_180d)

    for name, df in dict(reconciliation=recon, experiment_results=experiments, method_scores=scores,
                         budget_recommendation=budget, budget_plan_comparison=plans,
                         elasticities=elast.reset_index(), markov_removal_effects=mk).items():
        stable_csv(df, C.OUTPUT_DIR / f"{name}.csv")
        if name in ("reconciliation", "budget_recommendation", "budget_plan_comparison"):
            wh.load_df(f"mart_{name}", df)

    headline = dict(
        total_spend=float(recon.spend.sum()),
        new_customers=int(len(conv)),
        touchpoints=int(wh.query("SELECT COUNT(*) AS n FROM stg_touchpoints").n.iloc[0]),
        blended_cac=float(recon.spend.sum() / len(conv)),
        incremental_cac=float(recon.spend.sum() / recon.exp_incremental_conversions.sum()),
        experiments_truth_in_ci=f"{int(recon.true_in_exp_ci.sum())}/{len(recon)}",
        experiment_volume_mape=float(scores.set_index("method").loc["experiment", "volume_mape"]),
        best_mta_volume_mape=float(scores[scores.method != "experiment"].volume_mape.min()),
        lt_overcredit_x=recon.set_index("channel").lt_overcredit_x.round(2).to_dict(),
        budget_lift_experiment_guided=float(plans.set_index("plan").loc["experiments_guided", "vs_current_pct"]),
        budget_lift_last_touch_guided=float(plans.set_index("plan").loc["last_touch_guided", "vs_current_pct"]),
    )
    headline = {k: round(v, 4) if isinstance(v, float) else v for k, v in headline.items()}
    (C.OUTPUT_DIR / "headline_metrics.json").write_text(json.dumps(headline, indent=2))

    print("[8/9] Tableau extracts + charts")
    from .export import export_tableau, make_charts
    export_tableau(wh)
    make_charts(recon, experiments, plans)

    if use_ai:
        print("[9/9] AI budget memo (Claude)")
        from .ai_insights import write_memo
        write_memo(recon, experiments, scores, budget, plans, headline)
    else:
        print("[9/9] skipped AI memo (--no-ai)")

    wh.close()
    print(json.dumps(headline, indent=2))
    return headline


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the SpendIQ pipeline end to end")
    ap.add_argument("--skip-generate", action="store_true", help="reuse data/raw CSVs")
    ap.add_argument("--no-ai", action="store_true", help="skip the Claude memo")
    a = ap.parse_args()
    run(skip_generate=a.skip_generate, use_ai=not a.no_ai)


if __name__ == "__main__":
    main()
