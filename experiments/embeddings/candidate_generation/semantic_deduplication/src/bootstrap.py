"""Paired family-level bootstrap. Frozen seed and resample count. MATCH families only."""

from __future__ import annotations

import random
from typing import Sequence

from .policy import BOOTSTRAP_CI, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    index = int(q * (len(sorted_values) - 1))
    return float(sorted_values[index])


def paired_bootstrap_delta(
    candidate: Sequence[float],
    baseline: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    if len(candidate) != len(baseline):
        raise ValueError("paired bootstrap requires equal family counts")
    n = len(candidate)
    observed = (sum(candidate) / n if n else 0.0) - (sum(baseline) / n if n else 0.0)
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(resamples):
        total_c = 0.0
        total_b = 0.0
        for _i in range(n):
            idx = rng.randrange(n)
            total_c += candidate[idx]
            total_b += baseline[idx]
        deltas.append((total_c / n) - (total_b / n))
    deltas.sort()
    alpha = (1.0 - BOOTSTRAP_CI) / 2.0
    return {
        "observed_delta": observed,
        "ci_low": _percentile(deltas, alpha),
        "ci_high": _percentile(deltas, 1.0 - alpha),
        "resamples": float(resamples),
        "seed": float(seed),
    }
