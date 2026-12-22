# SpendIQ: Marketing Attribution & Paid Media Intelligence

**Which ad dollars actually cause new customers?** SpendIQ compares what attribution models *credit*
with what holdout experiments *prove*, then turns the gap into a budget recommendation.

`Python` · `SQL` · `Snowflake` · `Tableau` · `SciPy` · `Claude` · `Snowflake Cortex` · `DuckDB` (local dev)

![Attribution vs incrementality](docs/img/attribution_vs_incrementality.png)

## Key findings

H1 2026, 4 channels, 9 campaigns, $421K spend, 529K touchpoints, 6,786 new customers.

| | Finding |
|---|---|
| **Attribution is biased** | Last-touch over-credits Google Ads **3.1x** and Programmatic **2.3x**, and under-credits TikTok by **48%**, compared with the true causal effect. |
| **CAC is understated** | Blended CAC is **$62**; incremental CAC measured by experiments is **$136** (2.2x). |
| **The channel ranking flips** | Last-touch makes Programmatic look cheap ($75 CAC) and TikTok expensive ($204). Experiments show the reverse: Programmatic $235, TikTok $123. |
| **Experiments are accurate** | All 4 experiments' 95% CIs contain the true effect. Average error is **12%**, against **100%+** for every attribution model (including Markov). |
| **...and it isn't luck** | Re-simulated under 50 random seeds, the experiments are unbiased (−3% to +0.5%) and their 95% CIs cover the truth 88–98% of the time. Last-touch over-credit is just as stable: Google Ads 3.0x ± 0.08 in every world. |
| **Measurement pays** | At flat spend, a budget plan built on experiments gains **+1.6%** incremental revenue, 94% of the best possible +1.7%. A plan built on last-touch *loses* 0.4%. |

<p>
<img src="docs/img/cac_reported_vs_incremental.png" width="49%">
<img src="docs/img/budget_plan_comparison.png" width="49%">
</p>

## Why this project is different

Most attribution projects compare first-touch with last-touch and stop. The problem is that real
data has no answer key, so nobody can say which model is *right*.

SpendIQ simulates a realistic paid media program with **known causal ground truth**. Every
method can then be scored against the truth. The simulation includes the mechanisms that make
attribution fail in practice:

- **Selection on intent:** retargeting and brand search target users who were already likely to buy.
- **Navigational brand search:** 30% of buyers click a brand ad minutes before purchasing. That click wins last-touch credit but causes nothing.
- **Funnel timing:** TikTok and CTV reach people early in their journey, so last-touch rarely sees them.
- **Diminishing returns:** reach grows with spend^0.7, and 2-week budget flights create the spend variation needed to estimate response curves.

## Architecture

```
generate_data.py ─► raw tables ─► Snowflake / DuckDB
                                     │
          sql/01_staging.sql         │  typed staging, 30-day lookback conversion paths, 180-day customer value
          sql/40_data_quality.sql    │  24 checks; the pipeline stops if any error-level check fails
          sql/10_attribution_models  │  first-touch, last-touch, linear, time-decay, position-based
          markov.py                  │  data-driven Markov-chain removal-effect attribution
          sql/20_channel_performance │  CAC, ROAS, CVR, CTR, CPM, 180-day ROAS, LTV:CAC by channel × model
          sql/30_attribution_comp.   │  credit-share swing vs. last-touch, path-length diagnostics
                                     ▼
          experiments.py   user-level holdouts with CUPED (Meta, TikTok) + geo holdouts (Google Ads, Programmatic)
          reconcile.py     incrementality factors, incremental CAC / iROAS, method scoring, budget optimizer
          export.py        Tableau extracts (output/tableau/) + charts
          ai_insights.py   Claude drafts a CMO budget memo from the computed results
          sql/snowflake/90 Cortex COMPLETE: per-channel commentary, weekly anomaly notes, budget summary

          robustness.py    Monte Carlo study: the whole simulation re-run under 50 seeds
```

## Methods

**Attribution (SQL).** Rule-based models are computed in SQL over a 30-day lookback window.
Every model gives each conversion exactly 1.0 of credit, which the tests check.
- Time-decay weights touches by `0.5^(days_before / 7)`.
- Position-based is U-shaped: 40% first touch, 40% last, 20% split across the middle.
- The **Markov chain** model (Python) builds a transition matrix from 167K user journeys, converters and non-converters. It solves the absorbing-chain system for each channel's *removal effect*.

**Incrementality experiments (SciPy).**

| Design | Channels | Statistics |
|---|---|---|
| User-level randomized holdout (30% control) | Meta, TikTok | **CUPED** variance reduction, two-proportion z-test, delta-method CI on lift, Welch's t-test on revenue per user, minimum detectable effect |
| Geo holdout (120 geos, 8-week pre + 6-week test) | Google Ads, Programmatic | pre-period-adjusted difference-in-differences, Welch's t-test, 10,000-draw permutation test, geo bootstrap CI, minimum detectable effect |

The control-group size was chosen with `required_sample_per_arm()`. An earlier design with a 15%
control group was underpowered.

![Experiment lift](docs/img/experiment_lift.png)

The Programmatic geo test is **not significant** (p = 0.065). Its true lift (~7%) sits below the
test's 10.5% minimum detectable effect. The report says so instead of hiding it, and a
longer test is the recommended next step.

**CUPED.** User-level results are CUPED-adjusted (Deng et al., 2013). Each user's outcome is
adjusted by their pre-period site sessions, a covariate that treatment can't affect, using
`y − θ(x − x̄)` with `θ = cov(x, y) / var(x)`. The estimate stays unbiased while its variance falls.
Here the gain is modest: variance drops **4–6%**, and the minimum detectable lift falls from 10.3% to
10.0% (Meta) and from 12.3% to 11.9% (TikTok). That's realistic: a rare yes/no purchase is only weakly
predicted by past sessions (correlation 0.24), and CUPED's gain is roughly the squared correlation.
The unadjusted estimates are kept alongside in `raw_*` columns.

**Reconciliation.** Each channel gets an incrementality factor: experiment-measured incremental
conversions divided by attributed conversions. That factor converts attributed CAC and ROAS into
incremental CAC and iROAS (first-order and 180-day).

**Budget optimization.**
1. Fit each channel's spend elasticity by log-log regression on adstocked weekly spend. The 26 noisy weekly estimates are shrunk toward an MMM-style prior, N(0.5, 0.15).
2. Anchor each channel's curve level to the experiment-measured incremental volume.
3. Reallocate a flat budget with SciPy SLSQP, keeping every channel within ±30% of current spend.
4. Optimize a separate plan from each signal (last-touch, linear, Markov, experiments) and score all of them on the true response curves.

## Results

| Channel | Spend | Last-touch conv | Markov conv | Experiment incr. conv (95% CI) | True incr. conv | LT CAC | Incr. CAC | 180-day iROAS |
|---|---|---|---|---|---|---|---|---|
| Google Ads | $135K | 3,849 | 2,336 | 1,330 (1,020–1,593) | 1,253 | $35 | $102 | 2.26 |
| Meta | $123K | 1,174 | 1,565 | 765 (510–1,019) | 767 | $105 | $161 | 1.43 |
| Programmatic | $83K | 1,116 | 1,480 | 356 (85–620) | 491 | $75 | $235 | 0.98 |
| TikTok | $79K | 387 | 1,146 | 643 (428–858) | 744 | $204 | $123 | 1.87 |

**Recommended weekly reallocation:** Google Ads +30%, TikTok +13%, Meta −21%, Programmatic −30%.
Full detail is in `output/budget_recommendation.csv` and `output/ai_budget_memo.md`.

> **What the multi-touch models still miss.** Multi-touch models fix *where* credit goes (Markov's
> credit-share error is 4.0 points vs. 11.2 for last-touch), but every model still credits about
> **2x** the conversions ads actually cause. Re-splitting the credit can't fix that; only
> experiments measure what the ads caused.

## Robustness: is it right on average, or right once?

One simulated half-year is a single draw. `spendiq/robustness.py` re-simulates the entire world
under 50 random seeds. Each time, it reruns last-touch attribution in SQL and every experiment, then
compares each against that world's ground truth.

![Robustness](docs/img/robustness_coverage.png)

| Channel | Method | Bias | Avg error | 95% CI coverage | Power |
|---|---|---|---|---|---|
| Google Ads | geo holdout | +0.5% | 7% | 94% | 100% |
| Programmatic | geo holdout | −3.2% | 20% | 98% | 84% |
| Meta | user holdout + CUPED | −2.8% | 15% | 88% | 100% |
| TikTok | user holdout + CUPED | −1.2% | 11% | 98% | 100% |

- **Unbiased:** every experiment's average error across worlds is within ±3.2% of zero.
- **Calibrated, with one caveat:** coverage is 94–98%, except Meta at 88%. Meta's interval is slightly too narrow, likely because it doesn't account for randomness in the counterfactual audience. With 50 seeds, coverage is itself uncertain by about ±3 points.
- **Power:** the Programmatic geo test detects its small (~7%) effect only 84% of the time. This confirms the single-run result above: that test needs to run longer.
- **CUPED** narrows the user-level CIs by 3% on average with no added bias.
- **Last-touch is consistently wrong, not unlucky:** across worlds it over-credits Google Ads 3.0x (sd 0.08), Programmatic 2.1x and Meta 1.5x, and under-credits TikTok by 50%.

Full per-seed results: `output/robustness_runs.csv`; summary: `output/robustness_summary.csv`.

## Data quality

`sql/40_data_quality.sql` runs **24 checks** between staging and attribution, and writes
`output/data_quality_report.csv`. Any failed *error*-level check stops the pipeline
(`DataQualityError`) before bad data reaches a model. *Warning*-level checks are reported only.

| Category | Checks |
|---|---|
| Uniqueness | conversion, touch, order IDs; one spend row per campaign-day; one first purchase per user |
| Completeness | key columns not null; no missing spend days |
| Validity | revenue > 0; spend, impressions, clicks ≥ 0; clicks ≤ impressions; valid touch types |
| Referential integrity | every touch and spend row maps to a known campaign; every conversion to a known user |
| Business logic | attribution paths precede conversion within the 30-day window; no repeat orders before the first purchase |
| Experiment integrity | each user in exactly one arm; each geo in one group; holdout geos have zero spend during the test; the two geo tests use separate geos |

The tests plant defects (duplicate conversions, clicks above impressions, spend leaking into
holdout geos, unknown campaigns) and confirm each one is caught.

Outputs are also **deterministic**: rerunning the pipeline produces byte-identical files, so Git
only shows real changes.

## AI-assisted analysis

- **Claude** (`spendiq/ai_insights.py`) receives only aggregated, computed results. It drafts a
  CMO memo: the bottom line, where attribution and experiments disagree, the budget call, and caveats.
  It is told to use only numbers given to it and to flag non-significant tests. Without credentials,
  the pipeline writes a deterministic template memo instead.
- **Snowflake Cortex** (`sql/snowflake/90_cortex_insights.sql`) runs `SNOWFLAKE.CORTEX.COMPLETE`
  inside the warehouse. It writes per-channel commentary, explanations for weeks where CAC moved
  more than 25% week over week, and a budget summary.

## Tableau

`output/tableau/` holds 10 extracts. [`tableau/README.md`](tableau/README.md) specifies 3 dashboards
(attribution model comparison, experiment results, budget reallocation), with their calculated fields.

## Run it

```bash
pip install -r requirements.txt
make all          # generate data, run SQL + checks + models + experiments, write outputs (~10s on DuckDB)
make test         # 17 unit tests
make robustness   # 50-seed Monte Carlo study (~4 min)
```

Claude memo: run `ant auth login` (or set `ANTHROPIC_API_KEY`).

**On Snowflake:** run `sql/snowflake/00_setup.sql`, set the `SNOWFLAKE_*` environment variables, then:

```bash
SPENDIQ_BACKEND=snowflake python -m spendiq.pipeline
```

After that, run `sql/snowflake/90_cortex_insights.sql`. The SQL files are written in Snowflake
dialect; a small shim (`warehouse.to_duckdb`) translates `LISTAGG` for local DuckDB runs.

## Repository layout

```
spendiq/        generate_data · warehouse · data_quality · markov · experiments · reconcile · robustness · export · ai_insights · pipeline
sql/            01_staging · 10_attribution_models · 20_channel_performance · 30_attribution_comparison · 40_data_quality
sql/snowflake/  00_setup · 90_cortex_insights
tableau/        dashboard specification
output/         results CSVs, headline_metrics.json, AI memo, Tableau extracts
docs/img/       charts
tests/          unit tests (pytest)
```

## Data note

All data is **synthetic**, generated by `spendiq/generate_data.py` with a fixed seed. It is modeled
on how Meta, TikTok, Google Ads and programmatic campaigns behave, not taken from them. Synthetic
data is what makes the ground-truth validation possible. On real data, the same pipeline runs
without the `ground_truth_incrementality` table, and the experiments become the yardstick.
