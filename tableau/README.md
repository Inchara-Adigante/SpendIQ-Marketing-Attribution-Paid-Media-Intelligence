# Tableau dashboards

Data source: the CSV extracts in `output/tableau/` (or connect Tableau directly to the Snowflake
`SPENDIQ.ANALYTICS` schema; the table names are the same). Publish to Tableau Public for a shareable link.

## Dashboard 1: Attribution model comparison
**Sources:** `mart_channel_model_kpis`, `mart_campaign_model_kpis`, `mart_attribution_comparison`, `mart_path_diagnostics`

| Sheet | Build |
|---|---|
| Credit by model | Bars: `channel` × `attributed_conversions`, color = `model`. Model filter as a parameter. |
| Share swing vs. last-touch | Diverging bars: `share_delta_vs_last_touch` by channel, one row per model. |
| KPI table | `spend`, `cac`, `roas`, `roas_180d`, `ltv_to_cac`, `click_conversion_rate` for the selected model. |
| Campaign drill-down | `mart_campaign_model_kpis`: CAC vs. ROAS scatter, size = spend. |
| Journey length | `mart_path_diagnostics`: conversions by touches in path. |

## Dashboard 2: Incrementality experiments
**Sources:** `experiment_results`, `geo_experiment_daily`

| Sheet | Build |
|---|---|
| Lift forest plot | `relative_lift` with `lift_ci_low`/`lift_ci_high` as a reference band, per channel. |
| Geo test time series | Daily `conversions` by `group`, faceted by `experiment_id`, with a reference line at the test start (2026-04-27). |
| Test health | `p_value`, `mde_relative`, `n_test` / `n_geos_*`, `significant` flag. |

## Dashboard 3: Budget reallocation
**Sources:** `mart_reconciliation`, `mart_budget_recommendation`, `mart_budget_plan_comparison`

| Sheet | Build |
|---|---|
| Attributed vs. incremental | Bars: `conv_last_touch`, `conv_markov`, `exp_incremental_conversions` per channel. |
| CAC reality check | `cac_last_touch` vs. `cac_incremental`. |
| Reallocation | `current_weekly_spend` vs. `recommended_weekly_spend`, labelled with `spend_change_pct`. |
| Value of measurement | `vs_current_pct` by plan. |

## Calculated fields

```
// Incrementality factor
SUM([exp_incremental_conversions]) / SUM([conv_last_touch])

// Incremental CAC
SUM([spend]) / SUM([exp_incremental_conversions])

// Over-credit label
IF [lt_overcredit_x] > 1 THEN "Over-credited " + STR(ROUND([lt_overcredit_x], 1)) + "x"
ELSE "Under-credited " + STR(ROUND((1 - [lt_overcredit_x]) * 100)) + "%" END

// Significant?
IF [p_value] < 0.05 THEN "Significant" ELSE "Not significant: extend test" END
```
