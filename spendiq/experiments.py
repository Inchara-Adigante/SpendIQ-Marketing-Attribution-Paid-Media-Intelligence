"""Incrementality measurement: randomized lift studies and geo holdout experiments (SciPy).

Two designs, mirroring how paid media is actually tested:

1. User-level conversion lift study (Meta / TikTok style)
   Users eligible for the channel are randomized into test (ads on) and control (ads withheld).
   - two-proportion z-test on conversion rate
   - delta-method CI on relative lift (log risk ratio)
   - Welch t-test on revenue per user
   - power analysis: minimum detectable effect at the realized sample size

2. Geo holdout (matched-market) experiment (Google Ads / Programmatic)
   Geos are randomized; the channel is switched off in holdout geos during the test window.
   - pre-period-adjusted difference-in-differences on geo-level log(test/pre) ratios
   - Welch t-test + 10,000-draw permutation test (robust with few geos)
   - geo bootstrap CI on lift
   - power analysis: minimum detectable lift given geo-level variance
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
POWER = 0.80
Z_A = stats.norm.ppf(1 - ALPHA / 2)
Z_B = stats.norm.ppf(POWER)


# --------------------------------------------------------------------------- CUPED
def cuped_adjust(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    """CUPED (Deng et al., 2013): y_adj = y - theta * (x - mean(x)), theta = cov(x, y) / var(x).

    x must be a pre-period covariate unaffected by treatment. The adjustment removes the
    part of y's variance that x predicts, so the treatment effect estimate stays unbiased
    while its standard error shrinks.
    """
    theta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    return y - theta * (x - x.mean()), float(theta)


def cuped_lift(df: pd.DataFrame, covariate: str = "pre_period_sessions") -> dict:
    """CUPED-adjusted conversion lift for one user-level study."""
    y = df.converted.to_numpy(float)
    x = df[covariate].to_numpy(float)
    y_adj, theta = cuped_adjust(y, x)
    is_t = (df.arm == "test").to_numpy()
    yt, yc = y_adj[is_t], y_adj[~is_t]
    p_c = y[~is_t].mean()                      # unadjusted control rate = lift denominator
    diff = yt.mean() - yc.mean()
    se = np.sqrt(yt.var(ddof=1) / len(yt) + yc.var(ddof=1) / len(yc))
    se_raw = np.sqrt(y[is_t].var(ddof=1) / is_t.sum() + y[~is_t].var(ddof=1) / (~is_t).sum())
    n_all = len(y)
    return dict(
        cuped_theta=theta,
        cuped_relative_lift=diff / p_c,
        cuped_lift_ci_low=(diff - Z_A * se) / p_c,
        cuped_lift_ci_high=(diff + Z_A * se) / p_c,
        cuped_p_value=2 * stats.norm.sf(abs(diff / se)),
        cuped_incremental_conversions=diff * n_all,
        cuped_incremental_ci_low=(diff - Z_A * se) * n_all,
        cuped_incremental_ci_high=(diff + Z_A * se) * n_all,
        cuped_variance_reduction=1 - (se / se_raw) ** 2,
        cuped_mde_relative=(Z_A + Z_B) * se / p_c,
        unadjusted_mde_relative=(Z_A + Z_B) * se_raw / p_c,  # same formula, for a like-for-like comparison
    )


# --------------------------------------------------------------------------- user-level lift
def analyze_lift_study(df: pd.DataFrame, total_conversions: int | None = None) -> dict:
    """df: one study's rows with columns arm (test|control), converted (0/1), revenue."""
    t = df[df.arm == "test"]
    c = df[df.arm == "control"]
    n_t, n_c = len(t), len(c)
    x_t, x_c = int(t.converted.sum()), int(c.converted.sum())
    p_t, p_c = x_t / n_t, x_c / n_c

    # two-proportion z-test (pooled SE under H0)
    p_pool = (x_t + x_c) / (n_t + n_c)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c))
    z = (p_t - p_c) / se_pool
    p_value = 2 * stats.norm.sf(abs(z))

    # relative lift CI via delta method on log(p_t / p_c)
    rel_lift = p_t / p_c - 1
    se_log_rr = np.sqrt((1 - p_t) / x_t + (1 - p_c) / x_c)
    lo, hi = np.exp(np.log(p_t / p_c) + np.array([-1, 1]) * Z_A * se_log_rr) - 1

    # revenue per user: Welch's t-test (unequal variances)
    rev_t, rev_c = t.revenue.mean(), c.revenue.mean()
    welch = stats.ttest_ind(t.revenue, c.revenue, equal_var=False)

    # incremental conversions if the whole eligible audience receives ads
    n_all = n_t + n_c
    abs_diff = p_t - p_c
    se_diff = np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    inc_conv = abs_diff * n_all
    inc_lo, inc_hi = (abs_diff + np.array([-1, 1]) * Z_A * se_diff) * n_all

    # power: minimum detectable absolute & relative effect at this sample size
    mde_abs = (Z_A + Z_B) * np.sqrt(p_c * (1 - p_c) * (1 / n_t + 1 / n_c))

    return dict(
        design="user_level_holdout", n_test=n_t, n_control=n_c, conv_test=x_t, conv_control=x_c,
        cr_test=p_t, cr_control=p_c, relative_lift=rel_lift, lift_ci_low=lo, lift_ci_high=hi,
        z_stat=z, p_value=p_value, rpu_test=rev_t, rpu_control=rev_c, rpu_welch_t=welch.statistic,
        rpu_p_value=welch.pvalue, incremental_conversions=inc_conv, incremental_ci_low=inc_lo,
        incremental_ci_high=inc_hi, incremental_share=inc_conv / (p_t * n_all),
        mde_relative=mde_abs / p_c,
    )


def required_sample_per_arm(p_baseline: float, relative_mde: float) -> int:
    """Users needed per arm to detect `relative_mde` lift at 5% alpha / 80% power."""
    p2 = p_baseline * (1 + relative_mde)
    pbar = (p_baseline + p2) / 2
    num = (Z_A * np.sqrt(2 * pbar * (1 - pbar)) + Z_B * np.sqrt(p_baseline * (1 - p_baseline) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / (p2 - p_baseline) ** 2))


# --------------------------------------------------------------------------- geo holdout
def _ratio_lift(g: pd.DataFrame) -> float:
    """Pre-period-adjusted DiD lift: (T_test/T_pre) / (H_test/H_pre) - 1 on group sums."""
    s = g.groupby(["group", "period"]).conv_per_day.sum()
    return (s["treatment", "test"] / s["treatment", "pre"]) / (s["holdout", "test"] / s["holdout", "pre"]) - 1


def analyze_geo_experiment(df: pd.DataFrame, n_perm: int = 10_000, n_boot: int = 5_000,
                           seed: int = 7) -> dict:
    """df: one experiment's daily geo panel (geo_id, group, period, conversions, revenue, channel_spend)."""
    rng = np.random.default_rng(seed)
    days = df.groupby("period").date.nunique()
    geo = (df.groupby(["geo_id", "group", "period"], as_index=False)
             .agg(conversions=("conversions", "sum"), revenue=("revenue", "sum"), spend=("channel_spend", "sum")))
    geo["conv_per_day"] = geo.conversions / geo.period.map(days)

    lift = _ratio_lift(geo)

    wide = geo.pivot_table(index=["geo_id", "group"], columns="period", values="conv_per_day").reset_index()
    wide["log_ratio"] = np.log(wide["test"] / wide["pre"])
    r_t = wide.loc[wide.group == "treatment", "log_ratio"].to_numpy()
    r_h = wide.loc[wide.group == "holdout", "log_ratio"].to_numpy()
    welch = stats.ttest_ind(r_t, r_h, equal_var=False)

    # permutation test on difference in mean log-ratios
    obs = r_t.mean() - r_h.mean()
    pooled = np.concatenate([r_t, r_h])
    idx = np.argsort(rng.random((n_perm, len(pooled))), axis=1)
    shuffled = pooled[idx]
    perm = shuffled[:, : len(r_t)].mean(1) - shuffled[:, len(r_t):].mean(1)
    perm_p = (np.sum(np.abs(perm) >= abs(obs)) + 1) / (n_perm + 1)

    # geo bootstrap (resample geos within each arm), vectorized
    t_pre, t_test = wide.loc[wide.group == "treatment", ["pre", "test"]].to_numpy().T
    h_pre, h_test = wide.loc[wide.group == "holdout", ["pre", "test"]].to_numpy().T
    it = rng.integers(0, len(t_pre), (n_boot, len(t_pre)))
    ih = rng.integers(0, len(h_pre), (n_boot, len(h_pre)))
    boots = (t_test[it].sum(1) / t_pre[it].sum(1)) / (h_test[ih].sum(1) / h_pre[ih].sum(1)) - 1
    lo, hi = np.percentile(boots, [2.5, 97.5])

    # power: minimum detectable lift given between-geo variance of log ratios
    sd = np.sqrt((r_t.var(ddof=1) + r_h.var(ddof=1)) / 2)
    mde = np.exp((Z_A + Z_B) * sd * np.sqrt(1 / len(r_t) + 1 / len(r_h))) - 1

    inc_share = lift / (1 + lift)  # share of treatment-market conversions caused by the channel
    return dict(
        design="geo_holdout", n_geos_treatment=len(r_t), n_geos_holdout=len(r_h),
        relative_lift=lift, lift_ci_low=lo, lift_ci_high=hi, welch_t=welch.statistic,
        p_value=welch.pvalue, permutation_p_value=perm_p, incremental_share=inc_share,
        incremental_share_ci_low=lo / (1 + lo), incremental_share_ci_high=hi / (1 + hi),
        mde_relative=mde,
    )


# --------------------------------------------------------------------------- orchestration
def run_all(lift_users: pd.DataFrame, geo_daily: pd.DataFrame, total_conversions: int,
            use_cuped: bool = True) -> pd.DataFrame:
    """Run every experiment and express each as incremental conversions for the full H1 period.

    With use_cuped (and a pre-period covariate present), user-level studies report the
    CUPED estimate as the primary result; the unadjusted estimate is kept in raw_* columns.
    """
    rows = []
    for (study, channel), d in lift_users.groupby(["study_id", "channel"]):
        r = analyze_lift_study(d)
        if use_cuped and "pre_period_sessions" in d:
            cu = cuped_lift(d)
            r.update({f"raw_{k}": r[k] for k in ("relative_lift", "lift_ci_low", "lift_ci_high", "p_value",
                                                  "incremental_conversions", "incremental_ci_low",
                                                  "incremental_ci_high")})
            r.update(cu)
            r["raw_mde_relative"] = cu["unadjusted_mde_relative"]
            r.update(relative_lift=cu["cuped_relative_lift"], lift_ci_low=cu["cuped_lift_ci_low"],
                     lift_ci_high=cu["cuped_lift_ci_high"], p_value=cu["cuped_p_value"],
                     incremental_conversions=cu["cuped_incremental_conversions"],
                     incremental_ci_low=cu["cuped_incremental_ci_low"],
                     incremental_ci_high=cu["cuped_incremental_ci_high"], mde_relative=cu["cuped_mde_relative"],
                     design="user_level_holdout_cuped")
        rows.append(dict(experiment_id=study, channel=channel, **r))
    for (exp, channel), d in geo_daily.groupby(["experiment_id", "channel"]):
        r = analyze_geo_experiment(d)
        r["incremental_conversions"] = r["incremental_share"] * total_conversions
        r["incremental_ci_low"] = r["incremental_share_ci_low"] * total_conversions
        r["incremental_ci_high"] = r["incremental_share_ci_high"] * total_conversions
        rows.append(dict(experiment_id=exp, channel=channel, **r))
    out = pd.DataFrame(rows)
    out["significant"] = out.p_value < ALPHA
    return out
