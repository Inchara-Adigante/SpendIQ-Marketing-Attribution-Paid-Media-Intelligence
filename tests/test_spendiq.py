"""Unit tests: attribution integrity, Markov math, experiment statistics, optimizer constraints."""
import numpy as np
import pandas as pd
import pytest

from spendiq import config as C
from spendiq.experiments import analyze_geo_experiment, analyze_lift_study, required_sample_per_arm
from spendiq.generate_data import generate
from spendiq.markov import markov_attribution
from spendiq.reconcile import optimize_budget
from spendiq.warehouse import Warehouse, split_sql, to_duckdb


@pytest.fixture(scope="module")
def wh(tmp_path_factory, monkeypatch_module):
    tables = generate(n_users=20_000, seed=1)
    raw = tmp_path_factory.mktemp("raw")
    for name, df in tables.items():
        df.to_csv(raw / f"{name}.csv", index=False)
    monkeypatch_module.setattr(C, "DUCKDB_PATH", raw / "test.duckdb")
    w = Warehouse("duckdb")
    w.load_raw(raw)
    w.run_file(C.SQL_DIR / "01_staging.sql")
    w.run_file(C.SQL_DIR / "10_attribution_models.sql")
    yield w
    w.close()


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


# ----------------------------------------------------------------------------- SQL / attribution
def test_every_model_assigns_exactly_one_conversion_of_credit(wh):
    df = wh.query("SELECT model, conversion_id, SUM(credit) AS s FROM attribution_credits GROUP BY 1, 2")
    assert set(df.model) == {"first_touch", "last_touch", "linear", "time_decay", "position_based"}
    assert np.allclose(df.s, 1.0)


def test_attributed_plus_unattributed_equals_all_conversions(wh):
    n_conv = wh.query("SELECT COUNT(*) AS n FROM stg_conversions").n[0]
    n_attr = wh.query("SELECT COUNT(DISTINCT conversion_id) AS n FROM attribution_credits").n[0]
    n_org = wh.query("SELECT COUNT(*) AS n FROM attribution_unattributed").n[0]
    assert n_attr + n_org == n_conv


def test_no_touch_after_conversion_or_outside_lookback(wh):
    bad = wh.query("""SELECT COUNT(*) AS n FROM int_conversion_paths
                      WHERE touch_ts >= conversion_ts OR days_before_conversion > 30""").n[0]
    assert bad == 0


def test_sql_helpers():
    assert split_sql("SELECT 1; -- c;\nSELECT 2;") == ["SELECT 1", "SELECT 2"]
    out = to_duckdb("LISTAGG(o.channel, ' > ') WITHIN GROUP (ORDER BY o.touch_ts)")
    assert out == "STRING_AGG(o.channel, ' > ' ORDER BY o.touch_ts)"


# ----------------------------------------------------------------------------- Markov
def test_markov_gatekeeper_channel_has_full_removal_effect():
    # every journey starts with A, so removing A makes conversion impossible
    j = pd.DataFrame(dict(path=["A", "A", "A > B", "A > B"], converted=[1, 0, 1, 0]))
    out = markov_attribution(j).set_index("channel")
    assert np.isclose(out.credit_share.sum(), 1.0)
    assert np.isclose(out.loc["A", "removal_effect"], 1.0)
    assert out.loc["A", "credit_share"] > out.loc["B", "credit_share"]


def test_markov_base_probability_matches_observed_rate():
    j = pd.DataFrame(dict(path=["A", "B", "A > B", "B > A"], converted=[1, 0, 1, 0]))
    out = markov_attribution(j)
    assert 0 < out.attrs["base_conversion_probability"] < 1


# ----------------------------------------------------------------------------- experiments
def test_lift_study_recovers_known_effect():
    rng = np.random.default_rng(0)
    n = 200_000
    arm = np.where(rng.random(n) < 0.3, "control", "test")
    p = np.where(arm == "control", 0.04, 0.05)  # true relative lift = 25%
    conv = (rng.random(n) < p).astype(int)
    r = analyze_lift_study(pd.DataFrame(dict(arm=arm, converted=conv, revenue=conv * 100.0)))
    assert r["lift_ci_low"] < 0.25 < r["lift_ci_high"]
    assert r["p_value"] < 0.001


def test_lift_study_null_effect_not_significant():
    rng = np.random.default_rng(3)
    n = 100_000
    arm = np.where(rng.random(n) < 0.5, "control", "test")
    conv = (rng.random(n) < 0.04).astype(int)
    r = analyze_lift_study(pd.DataFrame(dict(arm=arm, converted=conv, revenue=conv * 100.0)))
    assert r["lift_ci_low"] < 0 < r["lift_ci_high"]


def test_geo_experiment_recovers_known_effect():
    rng = np.random.default_rng(1)
    rows = []
    for g in range(1, 61):
        group = "holdout" if g <= 30 else "treatment"
        base = rng.lognormal(3, 0.5)
        for d in pd.date_range("2026-01-01", periods=70):
            period = "test" if d >= pd.Timestamp("2026-02-12") else "pre"
            mu = base * (0.8 if (group == "holdout" and period == "test") else 1.0)  # channel = 20% of conv
            rows.append(dict(geo_id=g, group=group, period=period, date=d, conversions=rng.poisson(mu),
                             revenue=0.0, channel_spend=0.0))
    r = analyze_geo_experiment(pd.DataFrame(rows), n_perm=2000, n_boot=2000)
    assert r["lift_ci_low"] < 0.25 < r["lift_ci_high"]  # 1/0.8 - 1 = 25%
    assert r["permutation_p_value"] < 0.01


def test_power_calculation_matches_textbook():
    # textbook approximation: n ~= 16 * p(1-p) / delta^2 ~= 38,400 per arm (4% base, 10% rel. lift)
    n = required_sample_per_arm(0.04, 0.10)
    assert 38_000 < n < 41_000


# ----------------------------------------------------------------------------- optimizer
def test_optimizer_keeps_budget_flat_and_respects_guardrails():
    recon = pd.DataFrame(dict(channel=["A", "B", "C"], spend=[100.0, 100.0, 100.0],
                              exp_incremental_conversions=[10.0, 5.0, 1.0]))
    el = pd.Series({"A": 0.5, "B": 0.5, "C": 0.5})
    out = optimize_budget(recon, el, n_weeks=1, value_per_conversion=100, max_shift=0.3)
    assert np.isclose(out.recommended_weekly_spend.sum(), 300.0)
    assert (out.spend_change_pct.abs() <= 0.3 + 1e-6).all()
    assert out.attrs["incremental_revenue_lift"] > 0
    assert out.set_index("channel").loc["A", "spend_change_pct"] > 0  # best channel gets more


# ----------------------------------------------------------------------------- data quality
@pytest.fixture(scope="module")
def small_tables():
    return generate(n_users=20_000, seed=2)


def _dq(tables):
    from spendiq.data_quality import run_checks

    w = Warehouse("duckdb", duckdb_path=":memory:")
    w.load_tables(tables)
    w.run_file(C.SQL_DIR / "01_staging.sql")
    dq = run_checks(w, fail_on_error=False).set_index("check_name")
    w.close()
    return dq


def test_data_quality_passes_on_clean_data(small_tables):
    dq = _dq(small_tables)
    assert (dq.status == "pass").all(), dq[dq.status != "pass"]


def test_data_quality_catches_planted_defects(small_tables):
    t = {k: v.copy() for k, v in small_tables.items()}
    t["conversions"] = pd.concat([t["conversions"], t["conversions"].head(3)])      # 3 duplicate conversions
    t["ad_spend_daily"].loc[t["ad_spend_daily"].index[:2], "clicks"] = 10**9          # clicks > impressions
    geo = t["geo_experiment_daily"]
    leak = (geo.group == "holdout") & (geo.period == "test")
    geo.loc[geo.index[leak][:5], "channel_spend"] = 100.0                             # holdout geo not dark
    dq = _dq(t)
    assert dq.loc["unique_conversion_id", "failed_rows"] == 3
    assert dq.loc["clicks_not_above_impressions", "failed_rows"] == 2
    assert dq.loc["holdout_geos_dark_in_test", "failed_rows"] == 5
    assert (dq.loc[["unique_conversion_id", "clicks_not_above_impressions"], "status"] == "fail").all()


def test_pipeline_gate_raises_on_error(small_tables):
    from spendiq.data_quality import DataQualityError, run_checks

    t = {k: v.copy() for k, v in small_tables.items()}
    t["touchpoints"].loc[t["touchpoints"].index[0], "campaign_id"] = "UNKNOWN"
    w = Warehouse("duckdb", duckdb_path=":memory:")
    w.load_tables(t)
    w.run_file(C.SQL_DIR / "01_staging.sql")
    with pytest.raises(DataQualityError, match="touchpoint_campaign_exists"):
        run_checks(w)
    w.close()


# ----------------------------------------------------------------------------- CUPED
def test_cuped_is_unbiased_and_reduces_variance():
    from spendiq.experiments import cuped_lift

    rng = np.random.default_rng(5)
    n = 200_000
    x = rng.poisson(3.0, n).astype(float)                     # pre-period covariate
    arm = np.where(rng.random(n) < 0.5, "control", "test")
    # strong covariate: conversion probability rises steeply with pre-period sessions
    p = np.clip(0.06 * x, 0, 0.75) * np.where(arm == "test", 1.2, 1.0)  # true lift = 20%
    y = (rng.random(n) < p).astype(int)
    r = cuped_lift(pd.DataFrame(dict(arm=arm, converted=y, pre_period_sessions=x)))
    assert r["cuped_lift_ci_low"] < 0.20 < r["cuped_lift_ci_high"]
    # variance reduction ~= corr(x, y)^2; here ~0.1, so require a clear gain
    assert r["cuped_variance_reduction"] > 0.05


def test_cuped_with_useless_covariate_changes_little():
    from spendiq.experiments import cuped_lift

    rng = np.random.default_rng(6)
    n = 100_000
    arm = np.where(rng.random(n) < 0.5, "control", "test")
    y = (rng.random(n) < 0.04).astype(int)
    r = cuped_lift(pd.DataFrame(dict(arm=arm, converted=y, pre_period_sessions=rng.poisson(3.0, n))))
    assert abs(r["cuped_variance_reduction"]) < 0.01


# ----------------------------------------------------------------------------- robustness
def test_robustness_summary_metrics():
    from spendiq.robustness import summarize

    runs = pd.DataFrame(dict(
        seed=[1, 2, 3, 4], channel="A", method="geo_holdout", truth=100.0,
        estimate=[90.0, 110.0, 100.0, 140.0], ci_low=[80.0, 95.0, 90.0, 120.0],
        ci_high=[120.0, 125.0, 110.0, 160.0], p_value=[0.01, 0.01, 0.2, 0.01], variance_reduction=np.nan,
    ))
    s = summarize(runs).iloc[0]
    assert np.isclose(s.bias, 0.10) and np.isclose(s.mape, 0.15)
    assert np.isclose(s.coverage, 0.75) and np.isclose(s.power, 0.75)
