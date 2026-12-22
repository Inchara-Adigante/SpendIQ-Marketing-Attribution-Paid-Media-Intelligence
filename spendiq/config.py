"""Central configuration: paths, simulation parameters, campaign definitions."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = ROOT / "output"
TABLEAU_DIR = OUTPUT_DIR / "tableau"
SQL_DIR = ROOT / "sql"
IMG_DIR = ROOT / "docs" / "img"
DUCKDB_PATH = DATA_DIR / "adpulse.duckdb"

SEED = 42
START_DATE = "2026-01-01"
END_DATE = "2026-06-30"
N_USERS = 200_000
USER_WINDOW_DAYS = 21          # days a prospect stays "in market"
LOOKBACK_DAYS = 30             # attribution lookback window
GROSS_MARGIN = 0.55
TIME_DECAY_HALF_LIFE_DAYS = 7  # used by the time-decay MTA model

CHANNELS = ["Meta", "TikTok", "Google Ads", "Programmatic"]


@dataclass(frozen=True)
class Campaign:
    campaign_id: str
    channel: str
    campaign_name: str
    objective: str
    base_daily_spend: float
    cpm: float                # cost per 1,000 impressions
    ctr: float                # click-through rate on impressions
    click_share: float        # share of logged touchpoints that are clicks (rest are views)
    base_touches: int         # tracked user touches/day at base spend
    beta: float               # TRUE causal log-odds lift per (log1p) touch -- hidden ground truth
    intent_gamma: float       # how strongly targeting selects already-high-intent users
    stage_slope: float        # funnel timing: <0 reaches users early in their journey, >0 late


# beta = real causal effect; intent_gamma = selection bias. High-gamma / low-beta campaigns
# (brand search, retargeting) are the ones last-touch attribution over-credits.
CAMPAIGNS: list[Campaign] = [
    Campaign("META_PROSP", "Meta", "Meta | Advantage+ Prospecting", "prospecting", 500, 11.0, 0.009, 0.30, 416, 0.32, 0.20, -1.5),
    Campaign("META_RTG", "Meta", "Meta | DPA Retargeting", "retargeting", 210, 14.0, 0.012, 0.35, 352, 0.08, 1.30, 2.5),
    Campaign("TT_PROSP", "TikTok", "TikTok | In-Feed Prospecting", "prospecting", 330, 8.0, 0.007, 0.20, 384, 0.38, 0.00, -2.5),
    Campaign("TT_SPARK", "TikTok", "TikTok | Spark Ads Creators", "prospecting", 125, 9.0, 0.010, 0.25, 176, 0.30, 0.10, -2.0),
    Campaign("GADS_BRAND", "Google Ads", "Google | Search Brand", "brand", 165, 60.0, 0.080, 0.95, 320, 0.04, 1.70, 3.0),
    Campaign("GADS_NONBRAND", "Google Ads", "Google | Search Non-Brand", "prospecting", 375, 40.0, 0.040, 0.90, 336, 0.42, 0.50, 0.0),
    Campaign("GADS_PMAX", "Google Ads", "Google | Performance Max", "conversion", 250, 20.0, 0.020, 0.70, 320, 0.22, 0.80, 1.0),
    Campaign("PROG_DISPLAY", "Programmatic", "DSP | Display Retargeting", "retargeting", 210, 4.0, 0.0015, 0.10, 416, 0.06, 0.90, 2.5),
    Campaign("PROG_CTV", "Programmatic", "DSP | Connected TV", "awareness", 290, 30.0, 0.0, 0.0, 320, 0.30, 0.00, -2.5),
]

# Share of converters who search the brand name and click a brand ad minutes before buying.
# Pure navigation: it has ZERO causal effect but wins the last click.
NAVIGATIONAL_BRAND_SEARCH_RATE = 0.30

# Experiment design
LIFT_STUDY_CHANNELS = ["Meta", "TikTok"]          # user-level randomized holdouts (platform conversion-lift style)
GEO_TEST_CHANNELS = ["Google Ads", "Programmatic"]  # matched-market geo holdouts
PRE_SESSIONS_BASE = 1.5          # CUPED covariate: pre-period sessions ~ Poisson(base * e^(coef * intent))
PRE_SESSIONS_INTENT_COEF = 0.9
LIFT_STUDY_CONTROL_SHARE = 0.30   # sized with experiments.required_sample_per_arm
N_GEOS = 120                      # split into two disjoint pools, one per geo test
GEO_PRE_START, GEO_PRE_END = "2026-03-02", "2026-04-26"
GEO_TEST_START, GEO_TEST_END = "2026-04-27", "2026-06-07"   # 6-week test
GEO_PANEL_SCALE = 8                # geo panel = full customer file (sim user panel is a sample)

# Claude model used for the AI analyst memo
CLAUDE_MODEL = "claude-opus-5-5"
