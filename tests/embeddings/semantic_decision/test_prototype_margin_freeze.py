"""A5 freeze guards and family-level aggregation. No model download."""

from __future__ import annotations

from tests.helpers.embeddings.semantic_decision import load_sd_module, SD01

_v1_a5_freeze = load_sd_module('sd01_prototype_margin', 'a5_freeze')
EXPECTED_FINAL_FAMILIES = _v1_a5_freeze.EXPECTED_FINAL_FAMILIES
EXPECTED_FINAL_ROWS = _v1_a5_freeze.EXPECTED_FINAL_ROWS
FROZEN_BANK_FINGERPRINT = _v1_a5_freeze.FROZEN_BANK_FINGERPRINT
FROZEN_FINAL_SHA256 = _v1_a5_freeze.FROZEN_FINAL_SHA256
FROZEN_SCORING_SHA256 = _v1_a5_freeze.FROZEN_SCORING_SHA256
FROZEN_THRESHOLD = _v1_a5_freeze.FROZEN_THRESHOLD
HYBRID_DECISION = _v1_a5_freeze.HYBRID_DECISION
HYBRID_IMPLEMENTED = _v1_a5_freeze.HYBRID_IMPLEMENTED
classify_family = _v1_a5_freeze.classify_family
load_final_diagnostic_rows = _v1_a5_freeze.load_final_diagnostic_rows
mark_genuine_useful = _v1_a5_freeze.mark_genuine_useful
verify_frozen_inputs = _v1_a5_freeze.verify_frozen_inputs
verify_sha256 = _v1_a5_freeze.verify_sha256

_v1_embedding_core = load_sd_module('sd01_prototype_margin', 'embedding_core')
DATA_DIR = _v1_embedding_core.DATA_DIR
sha256_bytes = _v1_embedding_core.sha256_bytes

_v1_run_challenger = load_sd_module('sd01_prototype_margin', 'run_challenger')
load_challenger_rows = _v1_run_challenger.load_challenger_rows

_v1_semantic_challenger = load_sd_module('sd01_prototype_margin', 'semantic_challenger')
THRESHOLD_GRID = _v1_semantic_challenger.THRESHOLD_GRID


from pathlib import Path

import pytest

# loaded v1.a5_freeze via tests.helpers.embeddings.semantic_decision
# loaded v1.embedding_core via tests.helpers.embeddings.semantic_decision
# loaded v1.run_challenger via tests.helpers.embeddings.semantic_decision
# loaded v1.semantic_challenger via tests.helpers.embeddings.semantic_decision


EXPERIMENT = SD01


def _member(family: str, language: str, *, expected=None, forbidden=None, predicted=None, verdict="SCORED"):
    return {
        "example_id": f"{family}_{language}",
        "scenario_family_id": family,
        "language": language,
        "expected_verdict": verdict,
        "expected_acts": list(expected or []),
        "forbidden_acts": list(forbidden or []),
        "predicted_acts": list(predicted or []),
    }


def test_frozen_threshold_and_hybrid_decision_are_immutable():
    assert FROZEN_THRESHOLD == 0.04
    assert FROZEN_THRESHOLD in THRESHOLD_GRID
    assert HYBRID_IMPLEMENTED is False
    assert HYBRID_DECISION.startswith("NO HYBRID")


def test_a4_loader_still_refuses_confirmation_roles():
    rows = load_challenger_rows()
    assert all(row["data_role"] in {"prototype", "development"} for row in rows)
    assert all(not row["scenario_family_id"].startswith("FD") for row in rows)


def test_freeze_hashes_match_the_a4_challenger():
    hashes = verify_frozen_inputs()
    assert hashes["final_diagnostic.jsonl"] == FROZEN_FINAL_SHA256
    assert hashes["semantic_challenger.py"] == FROZEN_SCORING_SHA256
    scoring = (EXPERIMENT / "semantic_challenger.py").read_bytes()
    assert sha256_bytes(scoring) == FROZEN_SCORING_SHA256


def test_final_loader_verifies_shape_and_hash():
    rows = load_final_diagnostic_rows()
    assert len(rows) == EXPECTED_FINAL_ROWS
    families = {row["scenario_family_id"] for row in rows}
    assert len(families) == EXPECTED_FINAL_FAMILIES
    assert all(row["data_role"] == "final_diagnostic" for row in rows)
    assert verify_sha256(
        DATA_DIR / "final_diagnostic.jsonl", FROZEN_FINAL_SHA256, label="final diagnostic"
    ) == FROZEN_FINAL_SHA256


def test_family_classifier_does_not_treat_translations_as_independent():
    members = [
        _member("FD01_x", "en", expected=["REQUEST"], predicted=["REQUEST", "FYI"]),
        _member("FD01_x", "fr", expected=["REQUEST"], predicted=["REQUEST", "FYI"]),
        _member("FD01_x", "nl", expected=["REQUEST"], predicted=["REQUEST", "FYI"]),
    ]
    summary = classify_family(members)
    assert summary["examples"] == 3
    assert summary["primary_status"] == "useful_candidate"
    assert summary["cross_language_consistent"] is True


def test_forbidden_fire_is_over_prediction_not_a_useful_recovery():
    members = [
        _member("FD05_x", "en", forbidden=["APOLOGY"], predicted=["APOLOGY", "FYI"]),
        _member("FD05_x", "fr", forbidden=["APOLOGY"], predicted=["FYI"]),
        _member("FD05_x", "nl", forbidden=["APOLOGY"], predicted=["FYI"]),
    ]
    summary = classify_family(members)
    assert summary["primary_status"] == "over_predicted"
    assert "cross_language_inconsistent" in summary["tags"]


def test_fyi_default_is_not_counted_as_an_independent_win():
    families = []
    for i in range(5):
        expected = ["FYI"] if i == 0 else ["REQUEST"]
        predicted = ["FYI"]
        families.append(
            classify_family(
                [
                    _member(f"FD{i:02d}_x", lang, expected=expected, predicted=predicted)
                    for lang in ("en", "fr", "nl")
                ]
            )
        )
    marked = mark_genuine_useful(families)
    assert marked[0]["fyi_treated_as_default"] is True
    assert marked[0]["genuine_useful_recovery"] is False
    assert all(item["genuine_useful_recovery"] is False for item in marked)


def test_non_fyi_consistent_recovery_counts_as_useful():
    good = classify_family(
        [
            _member("FD17_x", lang, expected=["APOLOGY"], predicted=["APOLOGY"])
            for lang in ("en", "fr", "nl")
        ]
    )
    noise = classify_family(
        [
            _member("FD09_x", lang, expected=[], predicted=["FYI"])
            for lang in ("en", "fr", "nl")
        ]
    )
    marked = mark_genuine_useful([good, noise])
    assert marked[0]["genuine_useful_recovery"] is True
    assert marked[1]["genuine_useful_recovery"] is False


def test_a5_scripts_do_not_search_a_new_threshold():
    runner = (EXPERIMENT / "run_final_diagnostic.py").read_text(encoding="utf-8")
    assert "select_shared_threshold" not in runner
    assert "FROZEN_THRESHOLD" in runner
    assert "evaluate_threshold_grid" not in runner
    assert FROZEN_BANK_FINGERPRINT in (EXPERIMENT / "a5_freeze.py").read_text(encoding="utf-8")


def test_hash_mismatch_is_a_hard_failure(tmp_path):
    fake = tmp_path / "final_diagnostic.jsonl"
    fake.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        verify_sha256(fake, FROZEN_FINAL_SHA256, label="final diagnostic")
