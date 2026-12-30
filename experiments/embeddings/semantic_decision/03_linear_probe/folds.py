"""Deterministic English-root fold assignment for embedding-v3.

Standard library only. Persisted before any logistic fit.
"""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Mapping, Sequence

try:  # pragma: no cover
    from .policy import FOLD_COUNT, FOLD_RANDOM_STATE, family_stratum
except ImportError:  # pragma: no cover
    from policy import FOLD_COUNT, FOLD_RANDOM_STATE, family_stratum


def assign_folds(
    families: Sequence[Mapping[str, object]],
    *,
    n_splits: int = FOLD_COUNT,
    random_state: int = FOLD_RANDOM_STATE,
) -> dict[str, int]:
    """Return family_id -> fold index in {0, ..., n_splits-1}."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    grouped: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for row in families:
        family_id = str(row["scenario_family_id"])
        if family_id in seen:
            raise ValueError(f"family {family_id} assigned twice")
        seen.add(family_id)
        positives = list(row.get("expected_acts") or [])
        grouped[family_stratum(positives)].append(family_id)
    rng = random.Random(random_state)
    assigned: dict[str, int] = {}
    for stratum in sorted(grouped):
        ordered = sorted(grouped[stratum])
        rng.shuffle(ordered)
        if len(ordered) < n_splits:
            raise ValueError(
                f"stratum {stratum} has {len(ordered)} families; cannot fill {n_splits} folds"
            )
        for index, family_id in enumerate(ordered):
            assigned[family_id] = index % n_splits
    return assigned


def assert_no_family_crossing_folds(assignment: Mapping[str, int]) -> None:
    if any(fold < 0 for fold in assignment.values()):
        raise ValueError("negative fold index")
    if len(assignment) != len(set(assignment)):
        raise ValueError("duplicate family fold keys")
