"""Synthetic-but-realistic paid media data generator.

Produces the raw tables a marketing data team would land in a warehouse:

  campaigns            campaign dimension (Meta, TikTok, Google Ads, Programmatic)
  ad_spend_daily       spend / impressions / clicks per campaign per day
  touchpoints          user-level ad exposures & clicks (the MTA log)
  conversions          first purchases (new-customer acquisitions)
  orders               all orders incl. repeat purchases (for customer value / LTV)
  lift_study_users     user-level randomized holdout results (Meta, TikTok)
  geo_experiment_daily matched-market geo holdout results (Google Ads, Programmatic)
  ground_truth_incrementality   the TRUE causal effect per channel (validation only)

The simulation deliberately builds in the classic attribution trap: brand search and
retargeting are targeted at users who were already likely to buy (selection on intent),
so click-based attribution over-credits them, while upper-funnel channels (TikTok, CTV)
drive real lift that last-touch barely sees. Because the causal truth is known, every
measurement method in this repo can be scored against it.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config as C


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n_users: int = C.N_USERS, seed: int = C.SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(C.START_DATE, C.END_DATE, freq="D")
    n_days = len(dates)
    camps = C.CAMPAIGNS
    camp_idx = {c.campaign_id: i for i, c in enumerate(camps)}
    chan_of = np.array([c.channel for c in camps])

    # ---------------- campaigns dim ----------------
    campaigns = pd.DataFrame(
        [
            dict(campaign_id=c.campaign_id, channel=c.channel, campaign_name=c.campaign_name,
                 objective=c.objective, platform_cpm_target=c.cpm)
            for c in camps
        ]
    )

    # ---------------- daily spend with flighting ----------------
    spend = np.zeros((len(camps), n_days))
    dow = dates.day_of_week.values
    weekly = np.where(dow >= 5, 0.88, 1.0)
    season = 1 + 0.12 * np.sin(np.arange(n_days) / n_days * 2 * np.pi)  # gentle H1 seasonality
    for i, c in enumerate(camps):
        n_blocks = int(np.ceil(n_days / 14))
        flights = np.repeat(rng.lognormal(0, 0.28, n_blocks), 14)[:n_days]  # 2-week budget flights
        noise = rng.lognormal(0, 0.08, n_days)
        spend[i] = c.base_daily_spend * weekly * season * flights * noise

    rows = []
    for i, c in enumerate(camps):
        imps = spend[i] / c.cpm * 1000
        clicks = rng.binomial(imps.astype(np.int64), c.ctr) if c.ctr > 0 else np.zeros(n_days, int)
        rows.append(pd.DataFrame(dict(
            date=dates.date, campaign_id=c.campaign_id, spend=spend[i].round(2),
            impressions=imps.round().astype(np.int64), clicks=clicks,
        )))
    ad_spend = pd.concat(rows, ignore_index=True)

    # ---------------- users ----------------
    intent = rng.normal(0, 1, n_users)                 # latent purchase intent
    arrival = rng.integers(0, n_days, n_users)         # day the user comes in-market
    leave = np.minimum(arrival + C.USER_WINDOW_DAYS - 1, n_days - 1)
    geo = rng.integers(1, C.N_GEOS + 1, n_users)

    # users active on each day (precompute index lists)
    order = np.argsort(arrival)
    arr_sorted = arrival[order]

    # ---------------- touchpoints ----------------
    t_user, t_camp, t_day, t_sec, t_click = [], [], [], [], []
    for d in range(n_days):
        lo = np.searchsorted(arr_sorted, d - C.USER_WINDOW_DAYS + 1, "left")
        hi = np.searchsorted(arr_sorted, d, "right")
        active = order[lo:hi]
        active = active[leave[active] >= d]
        if len(active) == 0:
            continue
        for i, c in enumerate(camps):
            # diminishing returns: tracked reach grows sub-linearly with spend
            lam = c.base_touches * (spend[i, d] / c.base_daily_spend) ** 0.7
            k = rng.poisson(lam)
            if k == 0:
                continue
            progress = (d - arrival[active]) / (C.USER_WINDOW_DAYS - 1)  # 0 = just in-market, 1 = end
            w = np.exp(c.intent_gamma * intent[active] + c.stage_slope * progress)
            chosen = rng.choice(active, size=k, replace=True, p=w / w.sum())
            t_user.append(chosen)
            t_camp.append(np.full(k, i))
            t_day.append(np.full(k, d))
            t_sec.append(rng.integers(6 * 3600, 24 * 3600, k))
            t_click.append(rng.random(k) < c.click_share)
    t_user = np.concatenate(t_user)
    t_camp = np.concatenate(t_camp)
    t_day = np.concatenate(t_day)
    t_sec = np.concatenate(t_sec)
    t_click = np.concatenate(t_click)
    t_ts = dates.values[t_day] + t_sec.astype("timedelta64[s]")

    # per-user touch counts by campaign
    counts = np.zeros((n_users, len(camps)))
    np.add.at(counts, (t_user, t_camp), 1)
    betas = np.array([c.beta for c in camps])
    contrib = np.log1p(counts) * betas  # (users, camps)

    ALPHA, INTENT_COEF = -4.35, 1.0
    base_logit = ALPHA + INTENT_COEF * intent
    p_full = _sigmoid(base_logit + contrib.sum(1))

    # ---------------- ground truth: counterfactual per channel ----------------
    truth_rows = []
    p_without = {}
    for ch in C.CHANNELS:
        mask = chan_of == ch
        p_wo = _sigmoid(base_logit + contrib[:, ~mask].sum(1))
        p_without[ch] = p_wo
        truth_rows.append(dict(channel=ch, true_incremental_conversions=float((p_full - p_wo).sum())))

    # ---------------- conversions ----------------
    converted = rng.random(n_users) < p_full
    last_touch_ts = pd.Series(t_ts).groupby(t_user).max()
    conv_users = np.where(converted)[0]
    window_end = dates.values[leave] + np.timedelta64(86399, "s")
    conv_ts = np.empty(len(conv_users), dtype="datetime64[ns]")
    for j, u in enumerate(conv_users):
        if u in last_touch_ts.index:
            lag = np.timedelta64(int(rng.exponential(1.5 * 86400)) + 600, "s")
            ts = last_touch_ts[u] + lag
        else:
            span = (leave[u] - arrival[u] + 1) * 86400
            ts = dates.values[arrival[u]] + np.timedelta64(int(rng.integers(0, span)), "s")
        conv_ts[j] = min(ts, window_end[u] + np.timedelta64(2 * 86400, "s"))
    # navigational brand-search clicks right before purchase (no causal effect on p_full)
    brand_i = camp_idx["GADS_BRAND"]
    nav = rng.random(len(conv_users)) < C.NAVIGATIONAL_BRAND_SEARCH_RATE
    nav_ts = conv_ts[nav] - (rng.integers(60, 3600, nav.sum())).astype("timedelta64[s]")
    t_user = np.concatenate([t_user, conv_users[nav]])
    t_camp = np.concatenate([t_camp, np.full(nav.sum(), brand_i)])
    t_ts = np.concatenate([t_ts, nav_ts.astype(t_ts.dtype)])
    t_click = np.concatenate([t_click, np.ones(nav.sum(), bool)])

    first_rev = rng.lognormal(np.log(128), 0.45, len(conv_users)).round(2)

    conversions = pd.DataFrame(dict(
        conversion_id=[f"C{u:07d}" for u in conv_users],
        user_id=[f"U{u:07d}" for u in conv_users],
        conversion_ts=pd.to_datetime(conv_ts),
        revenue=first_rev,
        is_new_customer=True,
    ))

    # ---------------- orders (repeat purchases => customer value) ----------------
    o_rows = [conversions.assign(order_id=lambda d: "O" + d.conversion_id.str[1:] + "-0",
                                 order_ts=lambda d: d.conversion_ts, order_number=1)]
    lam = 0.55 * np.exp(0.35 * intent[conv_users])
    n_repeat = rng.poisson(lam)
    rep_u, rep_n, rep_ts, rep_rev = [], [], [], []
    for j, u in enumerate(conv_users):
        for r in range(n_repeat[j]):
            rep_u.append(u)
            rep_n.append(r + 2)
            rep_ts.append(conv_ts[j] + np.timedelta64(int(rng.uniform(7, 180) * 86400), "s"))
            rep_rev.append(round(float(rng.lognormal(np.log(96), 0.4)), 2))
    repeats = pd.DataFrame(dict(
        order_id=[f"O{u:07d}-{n - 1}" for u, n in zip(rep_u, rep_n)],
        user_id=[f"U{u:07d}" for u in rep_u],
        order_ts=pd.to_datetime(rep_ts), revenue=rep_rev, order_number=rep_n,
    ))
    orders = pd.concat(
        [o_rows[0][["order_id", "user_id", "order_ts", "revenue", "order_number"]], repeats],
        ignore_index=True,
    ).sort_values("order_ts")

    touchpoints = pd.DataFrame(dict(
        touch_id=np.arange(1, len(t_user) + 1),
        user_id=[f"U{u:07d}" for u in t_user],
        campaign_id=[camps[i].campaign_id for i in t_camp],
        touch_ts=pd.to_datetime(t_ts),
        touch_type=np.where(t_click, "click", "view"),
    )).sort_values(["user_id", "touch_ts"]).reset_index(drop=True)

    users = pd.DataFrame(dict(user_id=[f"U{u:07d}" for u in range(n_users)],
                              geo_id=geo, first_seen_date=dates.date[arrival]))

    aov = float(first_rev.mean())
    truth = pd.DataFrame(truth_rows)
    truth["true_incremental_revenue"] = truth.true_incremental_conversions * aov

    # ---------------- experiment 1: user-level conversion lift studies ----------------
    # Pre-period covariate for CUPED: site sessions in the 90 days before the study.
    # Driven by latent intent, unaffected by treatment. Drawn from a separate RNG stream
    # so adding it leaves every other simulated value unchanged.
    rng_cov = np.random.default_rng(seed + 1000)
    pre_sessions = rng_cov.poisson(C.PRE_SESSIONS_BASE * np.exp(C.PRE_SESSIONS_INTENT_COEF * intent))
    ls_rows = []
    for ch in C.LIFT_STUDY_CHANNELS:
        exposed = np.where(counts[:, chan_of == ch].sum(1) > 0)[0]
        ctrl = rng.random(len(exposed)) < C.LIFT_STUDY_CONTROL_SHARE
        p = np.where(ctrl, p_without[ch][exposed], p_full[exposed])
        conv = rng.random(len(exposed)) < p
        rev = np.where(conv, rng.lognormal(np.log(128), 0.45, len(exposed)), 0.0).round(2)
        ls_rows.append(pd.DataFrame(dict(
            study_id=f"LIFT_{ch.upper()}_H1", channel=ch,
            user_id=[f"U{u:07d}" for u in exposed],
            arm=np.where(ctrl, "control", "test"), converted=conv.astype(int), revenue=rev,
            pre_period_sessions=pre_sessions[exposed],
        )))
    lift_users = pd.concat(ls_rows, ignore_index=True)

    # ---------------- experiment 2: geo holdouts ----------------
    total_conv = converted.sum()
    geo_dates = pd.date_range(C.GEO_PRE_START, C.GEO_TEST_END, freq="D")
    test_start = pd.Timestamp(C.GEO_TEST_START)
    geo_weight = rng.lognormal(0, 0.6, C.N_GEOS)
    geo_weight /= geo_weight.sum()
    daily_rate = total_conv / n_days
    pools = np.array_split(rng.permutation(np.arange(1, C.N_GEOS + 1)), len(C.GEO_TEST_CHANNELS))
    g_rows = []
    for ch, pool in zip(C.GEO_TEST_CHANNELS, pools):
        inc_share = truth.set_index("channel").loc[ch, "true_incremental_conversions"] / total_conv
        holdout = set(rng.choice(pool, size=len(pool) // 2, replace=False))
        ch_spend = ad_spend.merge(campaigns, on="campaign_id").query("channel == @ch")
        ch_daily_spend = ch_spend.groupby("date").spend.sum()
        for g in pool:
            is_hold = g in holdout
            for d in geo_dates:
                in_test = d >= test_start
                mu = daily_rate * geo_weight[g - 1] * len(C.GEO_TEST_CHANNELS) * (0.9 if d.day_of_week >= 5 else 1.0)
                mu *= 1 + 0.08 * np.sin(d.day_of_year / 9)
                if is_hold and in_test:
                    mu *= 1 - inc_share
                y = rng.poisson(mu * C.GEO_PANEL_SCALE)
                s = 0.0 if (is_hold and in_test) else ch_daily_spend.get(d.date(), 0) * geo_weight[g - 1] * len(C.GEO_TEST_CHANNELS)
                g_rows.append(dict(
                    experiment_id=f"GEO_{ch.upper().replace(' ', '_')}_Q2", channel=ch, geo_id=int(g),
                    date=d.date(), group="holdout" if is_hold else "treatment",
                    period="test" if in_test else "pre", conversions=int(y),
                    revenue=round(float(y * aov * rng.lognormal(0, 0.05)), 2), channel_spend=round(float(s), 2),
                ))
    geo_exp = pd.DataFrame(g_rows)

    return dict(
        campaigns=campaigns, ad_spend_daily=ad_spend, users=users, touchpoints=touchpoints,
        conversions=conversions, orders=orders, lift_study_users=lift_users,
        geo_experiment_daily=geo_exp, ground_truth_incrementality=truth,
    )


def write(tables: dict[str, pd.DataFrame]) -> None:
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(C.RAW_DIR / f"{name}.csv", index=False)
        print(f"  wrote {name:<30} {len(df):>9,} rows")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic paid media datasets")
    ap.add_argument("--users", type=int, default=C.N_USERS)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()
    write(generate(a.users, a.seed))


if __name__ == "__main__":
    main()
