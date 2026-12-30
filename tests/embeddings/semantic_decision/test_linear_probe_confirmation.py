"""One-time embedding-v3 confirmation artefacts. Ordinary pytest does not encode."""

from __future__ import annotations

import json
from pathlib import Path

from tests.helpers.embeddings.semantic_decision import ROOT, SD03, skip_unless_optional_local_runs

EXPERIMENT = SD03
DATA = EXPERIMENT / "data"
FIRST = EXPERIMENT / "runs" / "confirmation" / "first"
PRODUCTION_REQUIREMENTS = ROOT / "requirements.txt"
ACTS = ("REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL")
FROZEN_C = 1.0
FROZEN_THRESHOLDS = {
    "REQUEST": 0.55,
    "APPROVAL": 0.5,
    "FYI": 0.5,
    "APOLOGY": 0.5,
    "COMPLAINT": 0.55,
    "ESCALATION": 0.5,
    "SOCIAL": 0.5,
}
PRE_FIT_CONFIG_HASH = "91e133a6178ad5dcf7be3bb975227bccfb117f471a1240d535166bf54c08a33c"
DEVELOPMENT_FIT_SEAL_SHA = "c2252fcf4583929bfb826466f6efce22a34d01d3386623a571998e3d9f0ba0db"
FINAL_CANDIDATE_SEAL_SHA = "9bd9a63fb378a2cb3c5298c56ab238187d9a6f5f6e924abb10a6adf9394da3cd"
CONFIRMATION_SEAL_SHA = "c2b43faca26ee924cb2e4d09091fe006f464b773d9b00e5ecf3e473b52ebec2b"
CONFIRMATION_DATA_SHA = "f316f96c8a7e49b1339e2cdfdbe914562da75e17daaf20ab938ae70f79131457"
POLICY_SHA = "4e9538d5484e645094ba8a4df819e934823b7ccf83d3456b76d8b13561c7d971"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_historical_seals_unchanged_after_confirmation():
    assert _sha(EXPERIMENT / "freeze_manifest.json") == "3b4f04e4357357ba7c0ccd61319b99220a40d7f619335c695bbffd0c763150ea"
    assert _sha(EXPERIMENT / "freeze_manifest.development_fit.json") == DEVELOPMENT_FIT_SEAL_SHA
    assert _sha(EXPERIMENT / "freeze_manifest.final_candidate.json") == FINAL_CANDIDATE_SEAL_SHA
    freeze = _load(EXPERIMENT / "freeze_manifest.json")
    final = _load(EXPERIMENT / "freeze_manifest.final_candidate.json")
    selected = _load(EXPERIMENT / "selected_C.json")
    thresholds = _load(EXPERIMENT / "thresholds.json")
    assert freeze["config_hash"] == PRE_FIT_CONFIG_HASH
    assert freeze["confirmation_status"] == "SEALED_UNOPENED"
    assert freeze["confirmation_encode_authorised"] is False
    assert final["confirmation_accessed"] is False
    assert final["final_candidate_status"] == "FROZEN_FOR_CONFIRMATION"
    assert selected["selected_C"] == FROZEN_C
    assert thresholds["C"] == FROZEN_C
    for act in ACTS:
        assert thresholds["acts"][act]["threshold"] == FROZEN_THRESHOLDS[act]
        assert final["heads"][act]["C"] == FROZEN_C


def test_confirmation_seal_opened_once_without_retuning():
    seal = _load(EXPERIMENT / "freeze_manifest.confirmation.json")
    assert _sha(EXPERIMENT / "freeze_manifest.confirmation.json") == CONFIRMATION_SEAL_SHA
    assert seal["confirmation_status"] == "OPENED_AND_SCORED_ONCE"
    assert seal["confirmation_accessed"] is True
    assert seal["confirmation_encoded"] is True
    assert seal["confirmation_scored"] is True
    assert seal["first_confirmation_access"] is True
    assert seal["selected_C"] == FROZEN_C
    assert seal["thresholds"] == FROZEN_THRESHOLDS
    assert seal["C_changed_after_confirmation"] is False
    assert seal["thresholds_changed_after_confirmation"] is False
    assert seal["models_retrained_after_confirmation"] is False
    assert seal["final_status"] in {"CONFIRMED_USEFUL", "INCONCLUSIVE", "REJECT"}
    assert seal["final_candidate_seal_hash"] == FINAL_CANDIDATE_SEAL_SHA
    assert seal["confirmation_data_hash"] == CONFIRMATION_DATA_SHA
    assert seal["decision_policy_hash"] == POLICY_SHA
    assert seal["cache_hits"] == 0
    assert seal["production_integration"] is False


def test_first_confirmation_evidence_preserved():
    confirmation = _jsonl(DATA / "confirmation.jsonl")
    policy = _load(EXPERIMENT / "confirmation_decision_policy.json")
    assert len(confirmation) == 25
    assert not (DATA / "confirmation_vectors.jsonl").exists()
    assert policy["authored_before_confirmation_encode"] is True
    assert _sha(EXPERIMENT / "confirmation_decision_policy.json") == POLICY_SHA
    assert policy["selected_C"] == FROZEN_C
    assert policy["thresholds"] == FROZEN_THRESHOLDS
    skip_unless_optional_local_runs(
        FIRST / "encoded_items.jsonl",
        FIRST / "predictions.jsonl",
        FIRST / "encode_report.json",
    )
    encoded = _jsonl(FIRST / "encoded_items.jsonl")
    predictions = _jsonl(FIRST / "predictions.jsonl")
    encode_report = _load(FIRST / "encode_report.json")
    assert len(encoded) == len(predictions) == len(confirmation) == 25
    assert encode_report["first_confirmation_access"] is True
    assert encode_report["cache_hits"] == 0
    assert encode_report["truncated_count"] == 0
    assert encode_report["embedding_dimensionality"] == 1024
    assert encode_report["fr_nl_included"] is False
    assert {row["example_id"] for row in encoded} == {row["example_id"] for row in confirmation}
    assert all(item["cache_hit"] is False for item in encoded)
    assert all(len(item["vector"]) == 1024 for item in encoded)
    assert list((EXPERIMENT / "runs" / "confirmation").glob("**/encoded_items.jsonl")) == [
        FIRST / "encoded_items.jsonl"
    ]


def test_frozen_json_scoring_and_no_second_encode():
    skip_unless_optional_local_runs(FIRST / "predictions.jsonl", FIRST / "metrics.json")
    predictions = _jsonl(FIRST / "predictions.jsonl")
    metrics = _load(FIRST / "metrics.json")
    assert all(row["C"] == FROZEN_C for row in predictions)
    assert all(row["scorer"] == "transparent_json_coef_intercept" for row in predictions)
    assert metrics["C"] == FROZEN_C
    assert metrics["thresholds"] == FROZEN_THRESHOLDS
    assert metrics["ambiguous_label_count"] == 0
    assert metrics["final_status"]["status"] in {"CONFIRMED_USEFUL", "INCONCLUSIVE", "REJECT"}
    assert metrics["final_status"]["production_integration_authorised"] is False
    families = {row["scenario_family_id"] for row in predictions}
    confirmation = {row["scenario_family_id"] for row in _jsonl(DATA / "confirmation.jsonl")}
    assert families == confirmation


def test_production_isolation_after_confirmation():
    assert PRODUCTION_REQUIREMENTS.read_text(encoding="utf-8").strip() == "pytest==9.1.1"
    submission = ROOT / "submission" / "src"
    assert submission.is_dir()
    seal = _load(EXPERIMENT / "freeze_manifest.confirmation.json")
    assert seal["production_integration"] is False
    skip_unless_optional_local_runs(FIRST / "text_only_comparator.json")
    comparator = _load(FIRST / "text_only_comparator.json")
    assert comparator["analysis_only"] is True
    assert comparator["does_not_change_v3_status"] is True
    assert comparator["v3_status_already_fixed"] == seal["final_status"]
