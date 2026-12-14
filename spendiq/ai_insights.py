"""AI-assisted analysis: Claude turns the reconciliation output into a CMO-ready budget memo.

The model only sees aggregated, computed results (no user-level data). Every number it may
cite is passed in the prompt, and it is instructed not to invent figures. When no Anthropic
credentials are configured, a deterministic template memo is written instead so the
pipeline always completes.

Auth: `ant auth login` (or set ANTHROPIC_API_KEY).
"""
from __future__ import annotations

import json

import pandas as pd

from . import config as C

SYSTEM_PROMPT = """You are a senior marketing science analyst writing for a CMO and a head of paid media.
You will receive results from an attribution + incrementality study. Write a concise budget memo in Markdown:

1. **Bottom line** (3 bullets max): what to change and why.
2. **Where attribution and experiments disagree**: per channel, explain the gap between last-touch
   credit and experiment-measured incremental conversions, and the likely mechanism
   (e.g. retargeting/brand search capturing existing demand; upper-funnel under-credited).
3. **Budget recommendation**: the reallocation, expected impact, and guardrails.
4. **Confidence & caveats**: statistical significance, CI widths, what to test next.

Rules: use only numbers present in the data; round sensibly; state uncertainty plainly;
flag any experiment that is not statistically significant. Under 450 words."""


def _context(recon, experiments, scores, budget, plans, headline) -> str:
    cols = ["channel", "spend", "conv_last_touch", "conv_markov", "exp_incremental_conversions",
            "exp_ci_low", "exp_ci_high", "cac_last_touch", "cac_incremental", "roas_last_touch",
            "iroas", "iroas_180d", "lt_overcredit_x"]
    payload = dict(
        headline=headline,
        channels=recon[cols].round(2).to_dict("records"),
        experiments=experiments[["experiment_id", "channel", "design", "relative_lift", "lift_ci_low",
                                 "lift_ci_high", "p_value", "mde_relative"]].round(4).to_dict("records"),
        method_accuracy_vs_ground_truth=scores.round(3).to_dict("records"),
        budget_recommendation=budget[["channel", "current_weekly_spend", "recommended_weekly_spend",
                                      "spend_change_pct", "elasticity"]].round(3).to_dict("records"),
        plan_comparison=plans[["plan", "weekly_incr_revenue", "vs_current_pct"]].round(4).to_dict("records"),
    )
    return json.dumps(payload, indent=1, default=float)


def ask_claude(context: str) -> str:
    import anthropic

    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=C.CLAUDE_MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if the request is declined, the API retries on a fallback model
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Study results (JSON):\n{context}"}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined the request")
    return "".join(b.text for b in response.content if b.type == "text")


def template_memo(recon: pd.DataFrame, budget: pd.DataFrame, plans: pd.DataFrame, headline: dict) -> str:
    """Deterministic fallback memo (no LLM) so the pipeline runs without credentials."""
    lines = ["# SpendIQ Budget Memo (template, generated without Claude)", "",
             f"- Blended CAC is ${headline['blended_cac']:.0f}, but incremental CAC is "
             f"${headline['incremental_cac']:.0f} ({headline['incremental_cac'] / headline['blended_cac']:.1f}x).",
             f"- An experiment-guided reallocation is projected at "
             f"{headline['budget_lift_experiment_guided']:+.1%} incremental revenue at flat spend, vs "
             f"{headline['budget_lift_last_touch_guided']:+.1%} for a last-touch-guided plan.", "",
             "| Channel | Last-touch conv | Incremental conv (experiment) | Last-touch ÷ experiment | iROAS (180d) | Spend change |",
             "|---|---|---|---|---|---|"]
    b = budget.set_index("channel")
    for _, r in recon.iterrows():
        lines.append(f"| {r.channel} | {r.conv_last_touch:,.0f} | {r.exp_incremental_conversions:,.0f} | "
                     f"{r.lt_overcredit_x:.2f}x | {r.iroas_180d:.2f} | {b.loc[r.channel, 'spend_change_pct']:+.0%} |")
    return "\n".join(lines) + "\n"


def write_memo(recon, experiments, scores, budget, plans, headline) -> str:
    try:
        memo = ask_claude(_context(recon, experiments, scores, budget, plans, headline))
        memo = "# SpendIQ Budget Memo (drafted by Claude from computed results)\n\n" + memo
    except Exception as exc:  # no SDK, no credentials, network or API error -> deterministic memo
        print(f"  Claude unavailable ({type(exc).__name__}: {exc}); writing template memo")
        memo = template_memo(recon, budget, plans, headline)
    path = C.OUTPUT_DIR / "ai_budget_memo.md"
    path.write_text(memo)
    return memo
