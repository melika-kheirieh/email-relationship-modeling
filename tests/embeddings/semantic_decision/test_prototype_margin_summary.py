"""Structure guards for the embedding-v1 Track A machine-readable summary."""

from __future__ import annotations

import json
from pathlib import Path

from tests.helpers.embeddings.semantic_decision import DOCS_SD, SD01

SUMMARY = SD01 / "experiment_summary.json"
CANONICAL = DOCS_SD / "01_prototype_margin" / "EXPERIMENT.md"
SEAL = SD01 / "data" / "FINAL_DIAGNOSTIC_SHA256.txt"

REQUIRED_TOP = {
    "experiment_id",
    "track",
    "status",
    "decision",
    "decision_scope",
    "track_b",
    "hybrid_implemented",
    "baseline_commit",
    "model",
    "classifier",
    "data",
    "development_metrics",
    "final_metrics",
    "aligned_deterministic_final",
    "family_level",
    "production_guard",
    "decision_reason_ids",
    "limitations",
}


def test_summary_records_reject_without_overgeneralising():
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert set(REQUIRED_TOP) <= set(payload)
    assert payload["experiment_id"] == "embedding-v1"
    assert payload["track"] == "A"
    assert payload["status"] == "COMPLETE"
    assert payload["decision"] == "REJECT"
    assert payload["integration_decision"] == "REJECT"
    assert payload["representation_conclusion"] == "INCONCLUSIVE"
    assert payload["decision_scope"] == "tested_candidate_not_embeddings_in_general"
    assert "not embeddings as a general technique" in payload["decision_wording"]
    assert "representation-level conclusions remain inconclusive" in payload["decision_wording"]
    assert payload["track_b"] == "NOT_STARTED"
    assert payload["hybrid_implemented"] is False
    assert payload["family_level"]["genuine_useful_recoveries"] == 0
    assert payload["family_level"]["fyi_predicted_family_count"] == 19
    assert len(payload["family_level"]["forbidden_control_failure_families"]) == 3
    assert payload["classifier"]["shared_threshold"] == 0.04
    assert payload["classifier"]["score_is_probability"] is False
    assert payload["data"]["lockbox_is_fresh_holdout"] is False
    assert payload["data"]["translations_independently_reviewed"] is False
    assert payload["final_metrics"]["not_comparable_to_public_acts_macro_f1"] is True
    assert (
        payload["data"]["final_diagnostic_sha256"]
        == "413d134fa0770f37b39c4b0d14bb6521edb468831b3fc518a52991d1de22b7ae"
    )
    assert payload["production_guard"]["acts_macro_f1"] == 0.9362


def test_canonical_report_exists_and_states_reject_scope():
    text = CANONICAL.read_text(encoding="utf-8")
    assert "COMPLETE — REJECT" in text
    assert "NOT STARTED" in text
    assert "not embeddings as a general technique" in text
    assert "representation-level conclusions remain inconclusive" in text
    assert "Integration decision: REJECT" in text
    assert "Representation-level conclusion: INCONCLUSIVE" in text
    assert "genuinely useful" in text.lower()
    assert "0.9362" in text
    assert "not the same sample" in text


def test_summary_hash_matches_recorded_final_seal():
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    seal = SEAL.read_text(encoding="utf-8")
    assert payload["data"]["final_diagnostic_sha256"] in seal
