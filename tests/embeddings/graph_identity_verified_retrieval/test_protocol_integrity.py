"""Protocol integrity tests for Graph Identity Hybrid v1. No model execution."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from tests.helpers import ROOT
from tests.helpers.embeddings.graph_identity_hybrid import (
    BLUEPRINT_JSON,
    BLUEPRINT_SHA256_TXT,
    DOCS,
    EXPERIMENT,
    PRIOR_HYBRID,
    PRODUCTION_OUTPUT,
    PRODUCTION_SRC,
    PROGRAM_SYNTHESIS,
    PROTOCOL_JSON,
    PROTOCOL_SHA256_TXT,
    activate_src,
)

activate_src()
from src import MODEL_EXECUTION_AUTHORIZED

INSTRUCTION = (
    "Represent this professional knowledge record for identifying another "
    "record that describes the same underlying event, decision, commitment, or fact."
)
INSTRUCTION_SHA256 = "64c6fa496e3a8af60fb63cd3f5488cc8df96fc61308b3ad04ac6a8493fd8d051"
EXPECTED_PARENT = "35a1ec28e7b01b9de333857e1ab3a4864c115026"
PRIOR_HYBRID_FINAL_JSON_SHA256 = (
    "dc640c837a9fc2827e7893b1ede5388e1b2c4aabb3823a1f030799a025741a8e"
)


def _load_protocol() -> dict:
    return json.loads(PROTOCOL_JSON.read_text(encoding="utf-8"))


def _load_blueprint() -> dict:
    return json.loads(BLUEPRINT_JSON.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_experiment_id_and_lifecycle() -> None:
    proto = _load_protocol()
    assert proto["experiment_id"] == "graph_identity_verified_retrieval_v1"
    assert proto["protocol_status"] == "PROTOCOL_FROZEN_IMPLEMENTATION_NOT_STARTED"
    assert proto["benchmark_status"] == "BLUEPRINT_FROZEN_TEXT_NOT_AUTHORED"
    assert proto["development_status"] == "NOT_SCORED"
    assert proto["final_status"] == "SEALED_UNOPENED"
    assert proto["final_opened"] is False
    assert proto["final_rows_authored"] is False
    assert proto["model_executed"] is False
    assert proto["bm25_executed_on_new_benchmark"] is False
    assert proto["benchmark_rows_authored"] is False
    assert proto["implementation_authorised_in_checkpoint_1"] is False
    assert proto["model_download_authorised"] is False
    assert proto["final_evaluation_authorised"] is False
    assert proto["production_integration_authorised"] is False
    assert proto["base_head"] == EXPECTED_PARENT
    assert proto["branch"] == "experiment/graph-identity-hybrid-v1"


def test_inspection_k_and_systems() -> None:
    proto = _load_protocol()
    assert proto["inspection"]["inspection_k"] == 3
    assert proto["inspection"]["same_max_inspections_for_all_systems"] is True
    codes = [system["code"] for system in proto["systems"]]
    assert codes == ["A", "B", "C", "D"]
    by_code = {system["code"]: system for system in proto["systems"]}
    assert by_code["A"]["id"] == "BASELINE_BM25_VERIFIED"
    assert by_code["B"]["id"] == "BASELINE_BM25_SEMANTIC_VERIFIED"
    assert by_code["C"]["id"] == "GRAPH_BM25_VERIFIED"
    assert by_code["D"]["id"] == "GRAPH_BM25_SEMANTIC_VERIFIED"
    for system in proto["systems"]:
        assert system["max_inspections"] == 3
    assert by_code["D"]["primary_system"] is True
    assert by_code["A"]["primary_reference"] is True
    assert proto["primary_comparison"]["system"] == "GRAPH_BM25_SEMANTIC_VERIFIED"
    assert proto["primary_comparison"]["reference"] == "BASELINE_BM25_VERIFIED"
    assert proto["rrf"]["used"] is False
    assert proto["hybrid_budget_policy"]["semantic_reserved_max"] == 1
    assert proto["hybrid_budget_policy"]["inspection_k"] == 3


def test_encoder_pin() -> None:
    proto = _load_protocol()
    rep = proto["representation"]
    assert rep["model_id"] == "Qwen/Qwen3-Embedding-0.6B"
    assert rep["model_revision"] == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert rep["tokenizer_revision"] == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert rep["instruction"] == INSTRUCTION
    assert hashlib.sha256(INSTRUCTION.encode("utf-8")).hexdigest() == INSTRUCTION_SHA256
    assert rep["instruction_sha256"] == INSTRUCTION_SHA256
    assert rep["checkpoint_1_model_execution_authorised"] is False
    assert proto["model_executed"] is False


def test_gate_definitions() -> None:
    proto = _load_protocol()
    gate = proto["development_gate"]
    assert gate["n_families"] == 28
    assert gate["n_match"] == 16
    assert gate["n_nomatch"] == 12
    assert gate["all_clauses_required"] is True
    assert len(gate["clauses"]) == 14
    assert gate["min_semantic_added_useful_rescues"] == 3
    assert gate["min_hard_semantic_categories_with_rescues"] == 2
    assert gate["plus_one_review_cannot_pass"] is True
    assert gate["on_fail_decision"] == "REJECT_GRAPH_IDENTITY_HYBRID"
    assert gate["on_fail_final"] == "SEALED_UNOPENED"
    burden = proto["review_burden_gate"]
    assert burden["max_review_burden_numerator"] == 8
    assert burden["max_review_burden_denominator"] == 28
    assert burden["min_useful_review_precision_if_any_review"] == 0.5
    assert burden["max_review_burden_delta_numerator"] == 4
    final = proto["final_gate"]
    assert final["n_families"] == 40
    assert final["n_match"] == 22
    assert final["n_nomatch"] == 18
    assert final["initial_status"] == "SEALED_UNOPENED"
    assert final["stricter_than_development"] is True
    assert final["min_D_vs_A_incremental_value"] == 4
    assert final["min_D_vs_C_semantic_incremental_value"] == 3
    assert final["open_only_if_every_development_gate_clause_passes"] is True


def test_review_and_accept_semantics() -> None:
    proto = _load_protocol()
    verifier = proto["verifier"]
    assert verifier["materially_different_from_hybrid_v1"] is True
    assert verifier["hybrid_v1_material_pair_accept_survives"] is False
    assert verifier["material_never_auto_accept"] is True
    assert verifier["family_outputs"] == ["ACCEPT", "REVIEW", "ABSTAIN"]
    assert verifier["acceptance_rule"] == (
        "no HARD_CONTRADICTION AND entity_ids overlap AND at least one of E1-E4"
    )
    assert "cosine" in verifier["not_review_cues"]
    assert proto["inspection"]["review_is_trusted_duplicate_decision"] is False
    assert proto["inspection"]["on_review_worthy"] == "record_and_continue_walking"
    assert proto["inspection"]["on_hard_contradiction"] == "reject_candidate_and_continue"


def test_final_default_sealed_unopened() -> None:
    proto = _load_protocol()
    blueprint = _load_blueprint()
    assert proto["final_status"] == "SEALED_UNOPENED"
    assert proto["final_opened"] is False
    assert blueprint["splits"]["final"]["initial_status"] == "SEALED_UNOPENED"
    assert blueprint["splits"]["final"]["final_opened"] is False
    assert blueprint["splits"]["final"]["rows_authored"] is False


def test_blueprint_counts_and_no_rows() -> None:
    blueprint = _load_blueprint()
    assert blueprint["experiment_id"] == "graph_identity_verified_retrieval_v1"
    assert blueprint["contains_scored_rows"] is False
    assert blueprint["contains_example_texts"] is False
    assert blueprint["pool_size"] == 12
    assert blueprint["inspection_k"] == 3
    assert blueprint["splits"]["development"] == {"families": 28, "match": 16, "no_match": 12}
    assert blueprint["splits"]["final"]["families"] == 40
    assert blueprint["splits"]["final"]["match"] == 22
    assert blueprint["splits"]["final"]["no_match"] == 18
    match_dev = sum(blueprint["development_allocation"]["match"].values())
    nomatch_dev = sum(blueprint["development_allocation"]["no_match"].values())
    match_fin = sum(blueprint["final_allocation"]["match"].values())
    nomatch_fin = sum(blueprint["final_allocation"]["no_match"].values())
    assert match_dev == 16
    assert nomatch_dev == 12
    assert match_fin == 22
    assert nomatch_fin == 18
    assert "families" not in blueprint
    data = EXPERIMENT / "data"
    assert (data / "development" / "runtime.jsonl").is_file()
    assert (data / "development" / "gold.jsonl").is_file()
    assert (data / "final" / "runtime.jsonl").is_file()
    assert (data / "final" / "gold.jsonl").is_file()


def test_benchmark_rows_exist_as_frozen_jsonl() -> None:
    names = {path.name for path in (EXPERIMENT / "data").rglob("*.jsonl") if path.is_file()}
    assert names == {"runtime.jsonl", "gold.jsonl"}


def test_model_execution_still_unauthorized() -> None:
    proto = _load_protocol()
    assert proto["representation"]["checkpoint_1_model_execution_authorised"] is False
    assert proto["model_executed"] is False
    assert MODEL_EXECUTION_AUTHORIZED is False


def test_production_paths_untouched() -> None:
    assert PRODUCTION_SRC.is_dir()
    assert PRODUCTION_OUTPUT.is_dir()
    proto = _load_protocol()
    assert proto["production_isolation"]["no_submission_src"] is True
    assert proto["production_isolation"]["no_dockerfile"] is True
    assert proto["production_isolation"]["no_run_full_sh"] is True
    assert proto["production_isolation"]["no_top_level_embedding_program_synthesis"] is True


def test_historical_hybrid_final_not_modified() -> None:
    prior_final = PRIOR_HYBRID / "FINAL.json"
    digest = _sha256(prior_final)
    assert digest == PRIOR_HYBRID_FINAL_JSON_SHA256
    prior_protocol = PRIOR_HYBRID / "protocol.json"
    listed = (PRIOR_HYBRID / "PROTOCOL_SHA256.txt").read_text(encoding="utf-8").split()[0]
    assert _sha256(prior_protocol) == listed


def test_program_synthesis_records_graph_identity_closeout() -> None:
    listed = json.loads(PROGRAM_SYNTHESIS.read_text(encoding="utf-8"))
    assert listed["program_status"] == "CLOSED_NO_INTEGRATION"
    assert listed["hybrid_verification"]["verified_semantic_deduplication"]["final_opened"] is False
    gih = listed["hybrid_verification"]["graph_identity_verified_retrieval"]
    assert gih["status"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert gih["decision"] == "REJECT_GRAPH_IDENTITY_HYBRID"
    assert gih["final_status"] == "SEALED_UNOPENED"
    assert gih["final_opened"] is False
    assert gih["canonical_closeout_sha256"] == _sha256(EXPERIMENT / "FINAL.json")
    assert listed["hybrid_verification"]["further_experiments_planned"] is False


def test_human_readable_docs_exist() -> None:
    assert (DOCS / "PROTOCOL.md").is_file()
    assert (DOCS / "BENCHMARK.md").is_file()
    assert (DOCS / "BENCHMARK_FREEZE.md").is_file()
    assert (DOCS / "ADVERSARIAL_BENCHMARK_REVIEW.md").is_file()
    assert (DOCS / "ADVERSARIAL_PROTOCOL_REVIEW.md").is_file()
    protocol_text = (DOCS / "PROTOCOL.md").read_text(encoding="utf-8")
    assert "graph_identity_verified_retrieval_v1" in protocol_text
    assert "inspection_k = 3" in protocol_text
    assert "REJECT_GRAPH_IDENTITY_HYBRID" in protocol_text


def test_protocol_hash_seal_matches_bytes() -> None:
    digest = _sha256(PROTOCOL_JSON)
    listed = PROTOCOL_SHA256_TXT.read_text(encoding="utf-8").split()[0]
    assert digest == listed
    assert len(listed) == 64


def test_blueprint_hash_seal_matches_bytes() -> None:
    digest = _sha256(BLUEPRINT_JSON)
    listed = BLUEPRINT_SHA256_TXT.read_text(encoding="utf-8").split()[0]
    assert digest == listed
    assert len(listed) == 64


def test_no_qwen_import_in_new_tests() -> None:
    test_dir = ROOT / "tests" / "embeddings" / "graph_identity_verified_retrieval"
    forbidden = {"torch", "transformers", "huggingface_hub", "sentence_transformers"}
    for path in test_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        assert names.isdisjoint(forbidden), path


def test_prior_experiment_not_reopened() -> None:
    proto = _load_protocol()
    prior = proto["prior_experiment"]
    assert prior["id"] == "verified_semantic_deduplication_v1"
    assert prior["reopen_forbidden"] is True
    assert prior["final_opened"] is False
    assert prior["decision"] == "REJECT_HYBRID"
