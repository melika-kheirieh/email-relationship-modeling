"""Deterministic family-level CV folds for embedding-v3."""

from __future__ import annotations

from tests.helpers.embeddings.semantic_decision import load_sd_module, SD03

_v3_cv = load_sd_module('sd03_linear_probe', 'cv')
assert_assignment_matches_rows = _v3_cv.assert_assignment_matches_rows
oof_splits = _v3_cv.oof_splits

_v3_folds = load_sd_module('sd03_linear_probe', 'folds')
assign_folds = _v3_folds.assign_folds
assert_no_family_crossing_folds = _v3_folds.assert_no_family_crossing_folds

_v3_policy = load_sd_module('sd03_linear_probe', 'policy')
FOLD_COUNT = _v3_policy.FOLD_COUNT
FOLD_RANDOM_STATE = _v3_policy.FOLD_RANDOM_STATE
family_stratum = _v3_policy.family_stratum


import json

import pytest

# loaded v3.cv via tests.helpers.embeddings.semantic_decision
# loaded v3.folds via tests.helpers.embeddings.semantic_decision
# loaded v3.policy via tests.helpers.embeddings.semantic_decision

DATA = SD03 / "data"


def _rows(families):
    rows = []
    for family, expected in families:
        rows.append(
            {
                "scenario_family_id": family,
                "example_id": family,
                "data_role": "development",
                "expected_acts": list(expected),
            }
        )
    return rows


def test_assign_folds_is_deterministic_and_family_scoped():
    rows = _rows(
        [(f"R{i}", ["REQUEST"]) for i in range(4)]
        + [(f"A{i}", ["APOLOGY"]) for i in range(4)]
        + [(f"O{i}", []) for i in range(4)]
    )
    first = assign_folds(rows)
    second = assign_folds(rows)
    assert first == second
    assert set(first.values()) == {0, 1, 2, 3}
    assert len(first) == len(rows)
    assert_no_family_crossing_folds(first)


def test_no_family_in_two_folds_and_oof_splits_disjoint():
    rows = _rows(
        [(f"R{i}", ["REQUEST"]) for i in range(4)]
        + [(f"A{i}", ["APOLOGY"]) for i in range(4)]
        + [(f"O{i}", ["FYI", "REQUEST"]) for i in range(4)]
    )
    assignment = assign_folds(rows)
    seen = {}
    for family, fold in assignment.items():
        assert family not in seen
        seen[family] = fold
    train_ids = []
    val_ids = []
    for held, train, val in oof_splits(rows, assignment):
        train_f = {row["scenario_family_id"] for row in train}
        val_f = {row["scenario_family_id"] for row in val}
        assert train_f.isdisjoint(val_f)
        assert val_f == {family for family, fold in assignment.items() if fold == held}
        train_ids.append(train_f)
        val_ids.append(val_f)
    assert len(val_ids) == FOLD_COUNT
    assert set().union(*val_ids) == {row["scenario_family_id"] for row in rows}


def test_stratum_too_small_fails_prospectively():
    rows = _rows([(f"R{i}", ["REQUEST"]) for i in range(3)])
    with pytest.raises(ValueError, match="cannot fill 4 folds"):
        assign_folds(rows)


def test_confirmation_cannot_enter_oof_splits():
    rows = _rows([(f"R{i}", ["REQUEST"]) for i in range(4)])
    for row in rows:
        row["data_role"] = "confirmation"
        row["v3_split"] = "confirmation"
    assignment = {row["scenario_family_id"]: i % 4 for i, row in enumerate(rows)}
    with pytest.raises(ValueError, match="unavailable to training/CV"):
        next(oof_splits(rows, assignment))


def test_persisted_folds_match_algorithm_and_seed():
    development = [
        json.loads(line)
        for line in (DATA / "development.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    payload = json.loads((DATA / "folds.json").read_text(encoding="utf-8"))
    assert payload["n_splits"] == FOLD_COUNT
    assert payload["random_state"] == FOLD_RANDOM_STATE
    assert payload["persisted_before_fit"] is True
    assignment = {key: int(value) for key, value in payload["assignment"].items()}
    assert_assignment_matches_rows(development, assignment)
    assert len(assignment) == len(development) == 66
    rebuilt = assign_folds(development)
    assert rebuilt == assignment
    for row in development:
        assert payload["stratum_by_family"][row["scenario_family_id"]] == family_stratum(
            row.get("expected_acts") or []
        )
