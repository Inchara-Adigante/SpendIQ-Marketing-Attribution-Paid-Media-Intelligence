"""Data-driven multi-touch attribution with a first-order Markov chain (removal effect).

Each user journey is a path  START > ch_1 > ... > ch_k > (CONVERSION | NULL).
We estimate the transition matrix, compute P(conversion) from START by solving the
absorbing-chain linear system, then for each channel compute the *removal effect*:
the relative drop in conversion probability when that channel is removed (its inbound
transitions are redirected to NULL). Credit is allocated proportionally to removal effects.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

START, CONV, NULL = "(start)", "(conversion)", "(null)"


def _transition_counts(paths: pd.Series, converted: pd.Series) -> Counter:
    counts: Counter = Counter()
    for path, conv in zip(paths, converted):
        states = [START, *path.split(" > "), CONV if conv else NULL]
        for a, b in zip(states[:-1], states[1:]):
            counts[(a, b)] += 1
    return counts


def _conversion_probability(counts: Counter, channels: list[str], removed: str | None = None) -> float:
    transient = [START, *channels]
    idx = {s: i for i, s in enumerate(transient)}
    n = len(transient)
    Q = np.zeros((n, n))
    R = np.zeros(n)  # transition to CONV
    out_tot = Counter()
    for (a, _), c in counts.items():
        out_tot[a] += c
    for (a, b), c in counts.items():
        if a == removed:
            continue
        p = c / out_tot[a]
        if b == CONV:
            R[idx[a]] += p
        elif b == NULL or b == removed:
            continue  # removed channel acts as NULL (absorbs without conversion)
        else:
            Q[idx[a], idx[b]] += p
    # absorption probability into CONV: x = Q x + R  =>  (I - Q) x = R
    x = np.linalg.solve(np.eye(n) - Q, R)
    return float(x[idx[START]])


def markov_attribution(journeys: pd.DataFrame) -> pd.DataFrame:
    """journeys: columns [path, converted]. Returns channel, removal_effect, credit_share."""
    counts = _transition_counts(journeys["path"], journeys["converted"].astype(bool))
    channels = sorted({s for k in counts for s in k} - {START, CONV, NULL})
    base = _conversion_probability(counts, channels)
    rows = []
    for ch in channels:
        p_wo = _conversion_probability(counts, channels, removed=ch)
        rows.append(dict(channel=ch, removal_effect=1 - p_wo / base))
    out = pd.DataFrame(rows)
    out["credit_share"] = out.removal_effect / out.removal_effect.sum()
    out.attrs["base_conversion_probability"] = base
    return out
