"""Family-level embedding closeout must agree with sealed artefacts. No model download."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tests.helpers.embeddings.semantic_decision import (
    DOCS,
    DOCS_SD,
    HISTORICAL_SD_FINAL_SHA256,
    SD01,
    SD02,
    SD03,
    SD_FINAL_JSON,
    SD_FINAL_MD,
    UMBRELLA_FINAL_JSON,
    UMBRELLA_FINAL_MD,
)

V1_SUMMARY = SD01 / "experiment_summary.json"
V2_PHASE_C = SD02 / "freeze_manifest.phase_c.json"
V2_FREEZE = SD02 / "freeze_manifest.json"
V3 = SD03
FAMILY_README = DOCS / "README.md"
SD_README = DOCS_SD / "README.md"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_historical_and_umbrella_final_json_are_distinct_files():
    assert SD_FINAL_JSON.is_file()
    assert UMBRELLA_FINAL_JSON.is_file()
    assert SD_FINAL_JSON.resolve() != UMBRELLA_FINAL_JSON.resolve()
    assert _sha(SD_FINAL_JSON) == HISTORICAL_SD_FINAL_SHA256
    assert _sha(UMBRELLA_FINAL_JSON) != HISTORICAL_SD_FINAL_SHA256
    umbrella = _load(UMBRELLA_FINAL_JSON)
    historical = _load(SD_FINAL_JSON)
    assert umbrella["program"] == "embedding_evaluation"
    assert "overall_status" not in umbrella
    assert historical["overall_status"] == "CLOSED_NO_INTEGRATION"


def test_umbrella_program_state():
    payload = _load(UMBRELLA_FINAL_JSON)
    assert payload["semantic_decision"]["status"] == "CLOSED_NO_INTEGRATION"
    assert payload["semantic_decision"]["canonical_closeout"] == "semantic_decision/FINAL.json"
    proto = payload["semantic_decision"]["prototype_margin"]
    assert proto["historical_version"] == "v1"
    assert proto["decision"] == "REJECT"
    assert proto["representation_conclusion"] == "INCONCLUSIVE"
    enc = payload["semantic_decision"]["encoder_comparison"]
    assert enc["historical_version"] == "v2"
    assert enc["e5_small"] == enc["e5_base"] == enc["qwen3_06b"] == "DROP"
    probe = payload["semantic_decision"]["linear_probe"]
    assert probe["historical_version"] == "v3"
    assert probe["development_status"] == "READY_FOR_CONFIRMATION"
    assert probe["confirmation_status"] == "OPENED_AND_SCORED_ONCE"
    assert probe["final_decision"] == "REJECT"
    cand = payload["candidate_generation"]
    assert cand["semantic_linking"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert cand["semantic_deduplication"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert cand["further_experiments_planned"] is False
    assert cand["evidence_retrieval"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert cand["status"] == "CLOSED_NO_INTEGRATION"
    assert payload["program_status"] == "CLOSED_NO_INTEGRATION"
    hybrid = payload["hybrid_verification"]
    assert hybrid["status"] == "CLOSED_NO_INTEGRATION"
    vsd = hybrid["verified_semantic_deduplication"]
    assert vsd["status"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert vsd["decision"] == "REJECT_HYBRID"
    assert vsd["final_status"] == "SEALED_UNOPENED"
    assert vsd["final_opened"] is False
    assert vsd["canonical_closeout"] == "hybrid/verified_semantic_deduplication/FINAL.json"
    assert vsd["canonical_closeout_sha256"] == (
        "dc640c837a9fc2827e7893b1ede5388e1b2c4aabb3823a1f030799a025741a8e"
    )
    gih = hybrid["graph_identity_verified_retrieval"]
    assert gih["status"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert gih["decision"] == "REJECT_GRAPH_IDENTITY_HYBRID"
    assert gih["final_status"] == "SEALED_UNOPENED"
    assert gih["final_opened"] is False
    assert gih["canonical_closeout"] == "hybrid/graph_identity_verified_retrieval/FINAL.json"
    assert gih["canonical_closeout_sha256"] == (
        "83f7f903eced715d5316523a38338a6436fa9722e47242f767f7279f2951b722"
    )
    assert payload["canonical_documents"]["hybrid_graph_identity_verified_retrieval"] == (
        "docs/embeddings/hybrid/graph_identity_verified_retrieval/FINAL.md"
    )
    assert payload["canonical_seals"]["hybrid_graph_identity_verified_retrieval_final_json_sha256"] == (
        gih["canonical_closeout_sha256"]
    )
    assert hybrid["further_experiments_planned"] is False
    assert payload["production_changed"] is False


def test_historical_closeout_matches_experiment_summary():
    payload = _load(SD_FINAL_JSON)
    summary = _load(V1_SUMMARY)
    v1 = payload["experiments"]["v1"]
    assert v1["candidate_decision"] == summary["decision"] == "REJECT"
    assert v1["representation_conclusion"] == summary["representation_conclusion"] == "INCONCLUSIVE"
    assert summary["integration_decision"] == "REJECT"
    seals = payload["canonical_seals"]["v1"]
    assert _sha(V1_SUMMARY) == seals["experiment_summary_sha256"]
    assert summary["data"]["final_diagnostic_sha256"] == seals["final_diagnostic_sha256"]


def test_historical_closeout_matches_phase_c():
    payload = _load(SD_FINAL_JSON)
    phase_c = _load(V2_PHASE_C)
    v2 = payload["experiments"]["v2"]
    assert v2["e5_small"] == phase_c["candidate_status"]["e5_small"] == "DROP"
    assert v2["e5_base"] == phase_c["candidate_status"]["e5_base"] == "DROP"
    assert v2["qwen3_06b"] == phase_c["candidate_status"]["qwen3_06b"] == "DROP"
    assert v2["model_screen_status"] == phase_c["model_screen_status"] == "OPENED_AND_SCORED_ONCE"
    assert phase_c["no_production_integration"] is True
    seals = payload["canonical_seals"]["v2"]
    assert _sha(V2_PHASE_C) == seals["phase_c_seal_sha256"]
    assert _sha(V2_FREEZE) == seals["original_protocol_freeze_sha256"]


def test_historical_closeout_matches_confirmation_seal():
    payload = _load(SD_FINAL_JSON)
    confirmation = _load(V3 / "freeze_manifest.confirmation.json")
    ready = _load(V3 / "ready_for_confirmation.json")
    v3 = payload["experiments"]["v3"]
    assert v3["development_status"] == ready["status"] == "READY_FOR_CONFIRMATION"
    assert v3["confirmation_status"] == confirmation["confirmation_status"] == "OPENED_AND_SCORED_ONCE"
    assert v3["final_status"] == confirmation["final_status"] == "REJECT"
    assert confirmation["production_integration"] is False
    assert confirmation["C_changed_after_confirmation"] is False
    assert confirmation["thresholds_changed_after_confirmation"] is False
    assert confirmation["models_retrained_after_confirmation"] is False
    seals = payload["canonical_seals"]["v3"]
    assert confirmation["pre_fit_v3_freeze_hash"] == seals["pre_fit_config_hash"]
    assert _sha(V3 / "freeze_manifest.development_fit.json") == seals["development_fit_seal_sha256"]
    assert _sha(V3 / "freeze_manifest.final_candidate.json") == seals["final_candidate_seal_sha256"]
    assert _sha(V3 / "freeze_manifest.confirmation.json") == seals["confirmation_seal_sha256"]
    assert _sha(V3 / "data" / "confirmation.jsonl") == seals["confirmation_data_sha256"]


def test_final_docs_do_not_describe_v3_as_confirmed_useful():
    for path in (UMBRELLA_FINAL_MD, SD_FINAL_MD, FAMILY_README, SD_README, UMBRELLA_FINAL_JSON, SD_FINAL_JSON):
        text = path.read_text(encoding="utf-8")
        assert "CONFIRMED_USEFUL" not in text
    synthesis = UMBRELLA_FINAL_MD.read_text(encoding="utf-8")
    historical = SD_FINAL_MD.read_text(encoding="utf-8")
    v3_final = (DOCS_SD / "03_linear_probe" / "FINAL.md").read_text(encoding="utf-8")
    assert "REJECT" in synthesis and "REJECT" in historical
    assert "REJECT FOR INTEGRATION" in v3_final
    assert "CLOSED_NO_INTEGRATION" in SD_FINAL_JSON.read_text(encoding="utf-8")
    assert "KEEP_DETERMINISTIC_ACT_PATH" in SD_FINAL_JSON.read_text(encoding="utf-8")
    umbrella_text = UMBRELLA_FINAL_JSON.read_text(encoding="utf-8")
    assert "CLOSED_NO_INTEGRATION" in umbrella_text
    assert "DEVELOPMENT" in umbrella_text or "NOT_STARTED" in umbrella_text
    assert "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED" in UMBRELLA_FINAL_JSON.read_text(
        encoding="utf-8"
    )
    assert "candidate generation proven" not in synthesis.lower()
    assert "CONFIRMED_USEFUL" not in v3_final
