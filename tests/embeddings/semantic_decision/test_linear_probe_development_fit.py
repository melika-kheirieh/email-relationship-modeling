"""Schema and isolation tests for the authorised embedding-v3 development OOF fit."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from tests.helpers.embeddings.semantic_decision import SD03, skip_unless_optional_local_runs

EXPERIMENT = SD03
DATA = EXPERIMENT / "data"
OOF = EXPERIMENT / "runs" / "development_oof"
ACTS = ("REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL")
C_GRID = (0.1, 1.0, 10.0)
PRE_FIT_CONFIG_HASH = "91e133a6178ad5dcf7be3bb975227bccfb117f471a1240d535166bf54c08a33c"
CONFIRMATION_SHA = "f316f96c8a7e49b1339e2cdfdbe914562da75e17daaf20ab938ae70f79131457"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_pre_fit_freeze_untouched_and_confirmation_sealed():
    freeze = _load(EXPERIMENT / "freeze_manifest.json")
    assert freeze["config_hash"] == PRE_FIT_CONFIG_HASH
    assert freeze["confirmation_status"] == "SEALED_UNOPENED"
    assert freeze["confirmation_encode_authorised"] is False
    assert freeze["confirmation_sha256"] == CONFIRMATION_SHA
    # Historical pre-fit freeze remains SEALED_UNOPENED even after the one-time opening.


def test_development_fit_seal_schema():
    seal = _load(EXPERIMENT / "freeze_manifest.development_fit.json")
    selected = _load(EXPERIMENT / "selected_C.json")
    thresholds = _load(EXPERIMENT / "thresholds.json")
    ready = _load(EXPERIMENT / "ready_for_confirmation.json")
    assert seal["pre_fit_config_hash"] == PRE_FIT_CONFIG_HASH
    assert seal["confirmation_status"] == "SEALED_UNOPENED"
    assert seal["confirmation_accessed"] is False
    assert seal["confirmation_encoded"] is False
    assert seal["confirmation_scored"] is False
    assert seal["confirmation_sha256_file_integrity_only"] == CONFIRMATION_SHA
    assert seal["status"] in {"READY_FOR_CONFIRMATION", "STOP_V3"}
    assert seal["status"] == ready["status"]
    assert selected["selected_C"] in C_GRID
    assert selected["selected_C"] == seal["selected_C"]
    assert selected["confirmation_accessed"] is False
    assert set(thresholds["acts"]) == set(ACTS)
    assert thresholds["C"] == selected["selected_C"]
    assert seal["sklearn_version"] == "1.6.1"


def test_oof_predictions_one_per_family_act_c_and_no_family_crossing():
    development = _jsonl(DATA / "development.jsonl")
    folds = _load(DATA / "folds.json")["assignment"]
    assert {row["scenario_family_id"] for row in development} == set(folds)
    skip_unless_optional_local_runs(OOF / "oof_predictions.jsonl")
    scores = _jsonl(OOF / "oof_predictions.jsonl")
    assert len(scores) == 66 * 7 * 3
    counts = Counter((row["scenario_family_id"], row["act"], row["C"]) for row in scores)
    assert set(counts.values()) == {1}
    for row in scores:
        assert row["data_role"] != "confirmation" if "data_role" in row else True
        assert row["fold"] == folds[row["scenario_family_id"]]
        assert row["C"] in C_GRID
        assert row["act"] in ACTS
        if row["gold_state"] == "AMBIGUOUS":
            assert row["excluded_from_threshold_metrics"] is True
        else:
            assert row["excluded_from_threshold_metrics"] is False
    by_family_fold = {}
    for row in scores:
        key = row["scenario_family_id"]
        if key in by_family_fold:
            assert by_family_fold[key] == row["fold"]
        by_family_fold[key] = row["fold"]
    assert by_family_fold == folds


def test_confirmation_unavailable_in_oof_scores():
    skip_unless_optional_local_runs(OOF / "oof_predictions.jsonl")
    scores = _jsonl(OOF / "oof_predictions.jsonl")
    confirmation = _jsonl(DATA / "confirmation.jsonl")
    conf_ids = {row["example_id"] for row in confirmation}
    conf_families = {row["scenario_family_id"] for row in confirmation}
    assert not conf_ids & {row["example_id"] for row in scores}
    assert not conf_families & {row["scenario_family_id"] for row in scores}


def test_selected_c_and_thresholds_use_frozen_grids_only():
    selected = _load(EXPERIMENT / "selected_C.json")
    thresholds = _load(EXPERIMENT / "thresholds.json")
    assert selected["selected_C"] in C_GRID
    assert list(selected["summaries"]) == ["0.1", "1.0", "10.0"]
    grid = (0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
    assert tuple(thresholds["threshold_grid"]) == grid
    for act, payload in thresholds["acts"].items():
        if payload["threshold"] is not None:
            assert payload["threshold"] in grid
        assert payload["selection_mode"] in {
            "PREFERRED_PRECISION_FLOOR",
            "PRECISION_FLOOR_NOT_MET",
            "THRESHOLD_INCONCLUSIVE",
        }
        assert payload["development_hash"] == "79287390cc23fbfeef3fe4e66e121ea429d8d93fbc323844da55ea5acc8dfc2d"
        assert payload["fold_assignment_hash"] == "9bca48792948193381323cfa05f830115fe6538cfed14017cee01cb6e25c96c2"


def test_definite_fp_fraction_uses_family_denominator():
    selected = _load(EXPERIMENT / "selected_C.json")
    winner = selected["summaries"][str(selected["selected_C"])]
    assert winner["definite_fp_denominator"] == 66
    assert winner["definite_fp_family_fraction"] == winner["definite_fp_family_count"] / 66
    seal = _load(EXPERIMENT / "freeze_manifest.development_fit.json")
    assert seal["definite_fp_denominator"] == 66
