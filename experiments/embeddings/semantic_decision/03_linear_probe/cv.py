"""Out-of-fold split helpers for embedding-v3.

Standard library only. Confirmation is never loaded. Fitting is not performed here.
"""

from __future__ import annotations

from typing import Iterator, Mapping, Sequence

try:  # pragma: no cover
    from .embedding_core import load_json, refuse_confirmation_for_training
    from .folds import assign_folds
    from .policy import FOLD_COUNT
except ImportError:  # pragma: no cover
    from embedding_core import load_json, refuse_confirmation_for_training
    from folds import assign_folds
    from policy import FOLD_COUNT


def load_persisted_assignment(folds_path) -> dict[str, int]:
    payload = load_json(folds_path)
    assignment = {str(key): int(value) for key, value in payload["assignment"].items()}
    if len(set(assignment.values())) != int(payload.get("n_splits") or FOLD_COUNT):
        raise ValueError("persisted fold count mismatch")
    return assignment


def oof_splits(
    rows: Sequence[Mapping[str, object]],
    assignment: Mapping[str, int],
) -> Iterator[tuple[int, list[dict], list[dict]]]:
    refuse_confirmation_for_training(rows)
    families = [str(row["scenario_family_id"]) for row in rows]
    if len(families) != len(set(families)):
        raise ValueError("family crossing folds: duplicate family in development rows")
    missing = [family for family in families if family not in assignment]
    if missing:
        raise ValueError(f"families missing from persisted assignment: {missing[:5]}")
    extra = sorted(set(assignment) - set(families))
    if extra:
        raise ValueError(f"assignment has families not in development rows: {extra[:5]}")
    folds = sorted(set(assignment.values()))
    for held in folds:
        train = [dict(row) for row in rows if assignment[str(row["scenario_family_id"])] != held]
        val = [dict(row) for row in rows if assignment[str(row["scenario_family_id"])] == held]
        if not val:
            raise ValueError(f"fold {held} is empty")
        yield held, train, val


def assert_assignment_matches_rows(
    rows: Sequence[Mapping[str, object]],
    assignment: Mapping[str, int],
) -> None:
    rebuilt = assign_folds(rows)
    if rebuilt != dict(assignment):
        raise ValueError("persisted folds do not match the frozen assignment algorithm")
