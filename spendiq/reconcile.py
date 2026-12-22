"""Reconcile attribution with experiments, score every method, and recommend a budget.

Attribution answers "who touched the converter?"; experiments answer "who caused the
conversion?". The ratio between them (the incrementality factor) converts any attributed
metric into an incremental one:

    incremental CAC  = spend / experiment-measured incremental conversions
    iROAS            = incremental revenue / spend

The budget optimizer then fits a diminishing-returns response curve per channel,
anchored at the experiment-measured incremental volume, and solves a constrained
reallocation with SciPy (SLSQP) at flat total spend.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

MODELS = ["first_touch", "last_touch", "linear", "time_decay", "position_based", "markov"]


def reconcile(kpis: pd.DataFrame, experiments: pd.DataFrame, truth: pd.DataFrame | None = None,
              aov: float = 1.0, value_180d_per_customer: float = 1.0) -> pd.DataFrame:
    """One row per channel: attribution views vs. experiment-measured incrementality."""
    wide = kpis.pivot_table(index="channel", columns="model", values="attributed_conversions")
    wide.columns = [f"conv_{c}" for c in wide.columns]
    media = kpis.drop_duplicates("channel").set_index("channel")[["spend", "impressions", "clicks"]]
    exp = experiments.set_index("channel")[
        ["experiment_id", "design", "relative_lift", "p_value", "incremental_conversions",
         "incremental_ci_low", "incremental_ci_high"]
    ].rename(columns={"incremental_conversions": "exp_incremental_conversions",
                      "incremental_ci_low": "exp_ci_low", "incremental_ci_high": "exp_ci_high",
                      "relative_lift": "exp_relative_lift", "p_value": "exp_p_value"})
    r = media.join(wide).join(exp)

    r["incrementality_factor_lt"] = r.exp_incremental_conversions / r.conv_last_touch
    r["incrementality_factor_markov"] = r.exp_incremental_conversions / r.conv_markov
    r["cac_last_touch"] = r.spend / r.conv_last_touch
    r["cac_markov"] = r.spend / r.conv_markov
    r["cac_incremental"] = r.spend / r.exp_incremental_conversions
    r["roas_last_touch"] = r.conv_last_touch * aov / r.spend
    r["iroas"] = r.exp_incremental_conversions * aov / r.spend
    r["iroas_180d"] = r.exp_incremental_conversions * value_180d_per_customer / r.spend
    r["lt_overcredit_x"] = r.conv_last_touch / r.exp_incremental_conversions

    if truth is not None:
        r["true_incremental_conversions"] = truth.set_index("channel").true_incremental_conversions
        t = r.true_incremental_conversions
        r["true_in_exp_ci"] = (t >= r.exp_ci_low) & (t <= r.exp_ci_high)
        r["exp_error_pct"] = r.exp_incremental_conversions / t - 1
        r["lt_overcredit_vs_truth_x"] = r.conv_last_touch / t
    return r.sort_index().reset_index()  # deterministic channel order


def score_methods(recon: pd.DataFrame) -> pd.DataFrame:
    """How close is each method to the TRUE causal effect? (possible only with simulated truth)

    volume MAPE: error on incremental conversion counts per channel
    share MAE:   error on each channel's share of credit (what budget splits are based on)
    """
    t = recon.true_incremental_conversions
    t_share = t / t.sum()
    rows = []
    for m in [*MODELS, "experiment"]:
        col = "exp_incremental_conversions" if m == "experiment" else f"conv_{m}"
        est = recon[col]
        rows.append(dict(
            method=m,
            volume_mape=float(np.mean(np.abs(est / t - 1))),
            share_mae_pts=float(np.mean(np.abs(est / est.sum() - t_share)) * 100),
            total_vs_truth=float(est.sum() / t.sum()),
        ))
    return pd.DataFrame(rows).sort_values("volume_mape").reset_index(drop=True)


# --------------------------------------------------------------------------- budget optimizer
def adstock(x: np.ndarray, decay: float) -> np.ndarray:
    """Geometric adstock: today's effective spend carries over `decay` of yesterday's."""
    out = np.zeros(len(x))
    for i, v in enumerate(x):
        out[i] = v + (decay * out[i - 1] if i else 0.0)
    return out


def fit_elasticities(weekly: pd.DataFrame, decay: float = 0.5, prior_mean: float = 0.5,
                     prior_sd: float = 0.15, bounds=(0.15, 0.95)) -> pd.DataFrame:
    """Spend elasticity per channel from weekly data (the response-curve SHAPE).

    log(conversions_w) = a + b * log(adstock(spend)_w), fit by OLS (scipy.stats.linregress).
    26 weekly points give noisy slopes, so each estimate is shrunk toward an MMM-style
    prior (b ~ N(0.5, 0.15)) by precision weighting. The curve LEVEL is anchored to the
    experiment-measured incremental volume in optimize_budget(), never to attribution.
    """
    rows = []
    for ch, d in weekly.sort_values("week_start").groupby("channel"):
        d = d.iloc[1:-1]                       # drop partial first/last weeks
        x = adstock(d.spend.to_numpy(), decay)[3:]  # burn-in for carryover
        y = d.conv_linear.to_numpy()[3:]
        fit = stats.linregress(np.log(x), np.log(y))
        w_data, w_prior = 1 / fit.stderr ** 2, 1 / prior_sd ** 2
        post = (fit.slope * w_data + prior_mean * w_prior) / (w_data + w_prior)
        rows.append(dict(channel=ch, ols_elasticity=fit.slope, ols_se=fit.stderr, r2=fit.rvalue ** 2,
                         elasticity=float(np.clip(post, *bounds))))
    return pd.DataFrame(rows).set_index("channel")


def optimize_budget(recon: pd.DataFrame, elasticity: pd.Series, n_weeks: float,
                    value_per_conversion: float, max_shift: float = 0.3) -> pd.DataFrame:
    """Reallocate a flat weekly budget to maximize incremental revenue.

    Response curve per channel:  y(x) = y0 * (x / x0) ** b
        x0 = current weekly spend, y0 = experiment-measured weekly incremental conversions
    Guardrail: each channel stays within +/- max_shift of current spend.
    """
    r = recon.set_index("channel")
    ch = list(r.index)
    x0 = (r.spend / n_weeks).to_numpy()
    y0 = (r.exp_incremental_conversions / n_weeks).to_numpy()
    b = elasticity.reindex(ch).to_numpy()
    budget = x0.sum()

    def revenue(x):
        return float(np.sum(y0 * (x / x0) ** b) * value_per_conversion)

    # Solve in well-scaled units: w = x / x0 (1.0 = today's spend), objective relative to
    # today's revenue. With a tight tolerance the optimum is reproducible run to run.
    rev0 = revenue(x0)
    res = minimize(lambda w: -revenue(w * x0) / rev0, np.ones(len(x0)), method="SLSQP",
                   bounds=[(1 - max_shift, 1 + max_shift)] * len(x0),
                   constraints=[{"type": "eq", "fun": lambda w: (w * x0).sum() / budget - 1}],
                   options={"ftol": 1e-12, "maxiter": 1000})
    x1 = res.x * x0
    y1 = y0 * (x1 / x0) ** b
    marginal = lambda x: b * y0 * (x / x0) ** (b - 1) / x0 * value_per_conversion  # noqa: E731
    out = pd.DataFrame(dict(
        channel=ch, elasticity=b,
        current_weekly_spend=x0, recommended_weekly_spend=x1,
        spend_change_pct=x1 / x0 - 1,
        current_weekly_incr_conversions=y0, recommended_weekly_incr_conversions=y1,
        current_marginal_iroas=marginal(x0), recommended_marginal_iroas=marginal(x1),
    ))
    # report at business precision: SLSQP's last digits vary with thread scheduling
    money = [c for c in out.columns if c.endswith("_spend")]
    out[money] = out[money].round(2)
    rest = [c for c in out.columns if c not in money and c != "channel"]
    out[rest] = out[rest].round(4)
    out.attrs.update(
        converged=bool(res.success), weekly_budget=budget,
        current_weekly_incr_revenue=revenue(x0), recommended_weekly_incr_revenue=revenue(x1),
        incremental_revenue_lift=revenue(x1) / revenue(x0) - 1,
    )
    return out


def compare_plans(recon: pd.DataFrame, elasticity: pd.Series, n_weeks: float,
                  value_per_conversion: float, max_shift: float = 0.3) -> pd.DataFrame:
    """What is measurement worth? Build a budget plan from each signal, then score every
    plan on the SAME yardstick: the true incremental response curves (simulation ground
    truth; falls back to experiment-calibrated curves on real data).

    A plan optimized on last-touch conversions chases channels that look cheap but do
    not cause sales; this quantifies the cost of that mistake.
    """
    r = recon.set_index("channel")
    x0 = (r.spend / n_weeks).to_numpy()
    b = elasticity.reindex(r.index).to_numpy()
    # yardstick: true curves when simulated truth exists, else experiment-calibrated curves
    yard_col = "true_incremental_conversions" if "true_incremental_conversions" in r else "exp_incremental_conversions"
    y_ref = (r[yard_col] / n_weeks).to_numpy()

    def score(x):  # incremental revenue under the reference response curves
        return float(np.sum(y_ref * (x / x0) ** b) * value_per_conversion)

    signals = {"last_touch": "conv_last_touch", "linear_mta": "conv_linear",
               "markov_mta": "conv_markov", "experiments": "exp_incremental_conversions"}
    if "true_incremental_conversions" in r:
        signals["ground_truth"] = "true_incremental_conversions"
    rows = [dict(plan="current", weekly_incr_revenue=score(x0), **dict(zip(r.index, x0)))]
    for name, col in signals.items():
        # optimize as if this signal were the causal truth
        sig = pd.DataFrame({"spend": r.spend, "exp_incremental_conversions": r[col]})
        plan = optimize_budget(sig.reset_index(), elasticity, n_weeks, value_per_conversion, max_shift)
        x = plan.set_index("channel").recommended_weekly_spend.reindex(r.index).to_numpy()
        rows.append(dict(plan=f"{name}_guided", weekly_incr_revenue=score(x), **dict(zip(r.index, x))))
    out = pd.DataFrame(rows)
    out["vs_current_pct"] = out.weekly_incr_revenue / out.weekly_incr_revenue.iloc[0] - 1
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(2)
    out["vs_current_pct"] = (out.weekly_incr_revenue / out.weekly_incr_revenue.iloc[0] - 1).round(4)
    return out
