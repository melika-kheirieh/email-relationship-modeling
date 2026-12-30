"""Evaluation-only Hybrid VSD contract tests. Non-benchmark fixtures only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tests.helpers.embeddings.hybrid_vsd import EXPERIMENT, ROOT

EVAL = EXPERIMENT / "evaluation"
if str(EVAL) not in sys.path:
    sys.path.insert(0, str(EVAL))

from hashing import sha256_file, sha256_text  # noqa: E402
from schemas import (  # noqa: E402
    INSTRUCTION,
    INSTRUCTION_SHA256,
    MODEL_ID,
    MODEL_REVISION,
    PROTOCOL_SHA256,
    SMOKE_TEXT,
)
from semantic_encoder import (  # noqa: E402
    cache_key_for_text,
    cache_key_payload,
    format_document_input,
    format_query_input,
)


def test_instruction_sha_matches_frozen_protocol() -> None:
    assert sha256_text(INSTRUCTION) == INSTRUCTION_SHA256
    assert (
        sha256_file(EXPERIMENT / "protocol.json")
        == PROTOCOL_SHA256
        == "627b02c4791b9b33a6681d37b18eac3b71ff31fa90d320b4b39c865f0bce5135"
    )


def test_query_and_document_formatting_are_asymmetric() -> None:
    query = format_query_input(SMOKE_TEXT)
    document = format_document_input(SMOKE_TEXT)
    assert query == f"Instruct: {INSTRUCTION}\nQuery:{SMOKE_TEXT}"
    assert document == SMOKE_TEXT
    assert not document.startswith("Instruct:")
    assert "indigo millstone" in SMOKE_TEXT
    fixture_text = (Path(__file__).with_name("fixtures.py")).read_text(encoding="utf-8")
    assert SMOKE_TEXT not in fixture_text


def test_cache_key_includes_role_and_provenance() -> None:
    query_payload = cache_key_payload(SMOKE_TEXT, "query")
    document_payload = cache_key_payload(SMOKE_TEXT, "document")
    assert query_payload["model_id"] == MODEL_ID
    assert query_payload["model_revision"] == MODEL_REVISION
    assert query_payload["instruction_sha256"] == INSTRUCTION_SHA256
    assert query_payload["role"] == "query"
    assert document_payload["role"] == "document"
    assert document_payload["instruction_sha256"] is None
    assert cache_key_for_text(SMOKE_TEXT, "query") != cache_key_for_text(SMOKE_TEXT, "document")
    other = cache_key_payload(SMOKE_TEXT + " x", "query")
    assert other["text_sha256"] != query_payload["text_sha256"]


def test_evaluation_code_does_not_live_in_frozen_src() -> None:
    src_files = list((EXPERIMENT / "src").glob("*.py"))
    assert src_files
    for path in src_files:
        text = path.read_text(encoding="utf-8")
        assert "Qwen3-Embedding" not in text
        assert "huggingface" not in text.lower()


def test_no_final_scoring_artifacts_in_evaluation_dir() -> None:
    eval_names = {path.name for path in EVAL.iterdir() if path.is_file()}
    assert "final_rankings.jsonl" not in eval_names
    assert "final_decisions.jsonl" not in eval_names
    assert "final_metrics.json" not in eval_names
    assert "final_gate.json" not in eval_names
    assert not any(
        name.startswith("final_") and name.endswith((".json", ".jsonl"))
        for name in eval_names
    )


def test_closeout_exists_and_final_remains_sealed() -> None:
    docs = ROOT / "docs" / "embeddings" / "hybrid" / "verified_semantic_deduplication"
    closeout_md = docs / "FINAL.md"
    closeout_json = EXPERIMENT / "FINAL.json"
    result_seal = EXPERIMENT / "FINAL_RESULT_SHA256.txt"
    sealed_final = EXPERIMENT / "FINAL_SHA256.txt"
    assert closeout_md.is_file()
    assert closeout_json.is_file()
    assert result_seal.is_file()
    text = closeout_md.read_text(encoding="utf-8")
    assert "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED" in text
    assert "REJECT_HYBRID" in text
    assert "SEALED_UNOPENED" in text
    assert "never opened" in text.lower()
    payload = json.loads(closeout_json.read_text(encoding="utf-8"))
    assert payload["experiment_id"] == "verified_semantic_deduplication_v1"
    assert payload["final_status"] == "SEALED_UNOPENED"
    assert payload["final_opened"] is False
    assert payload["decision"] == "REJECT_HYBRID"
    assert payload["production_changed"] is False
    assert payload["retuning_after_development"] is False
    listed = {
        line.split()[-1]: line.split()[0]
        for line in result_seal.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    closeout_rel = closeout_json.relative_to(ROOT).as_posix()
    assert listed[closeout_rel] == sha256_file(closeout_json)
    sealed = {
        line.split()[-1]: line.split()[0]
        for line in sealed_final.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    for rel, expected in sealed.items():
        path = EXPERIMENT / rel
        assert path.is_file()
        assert sha256_file(path) == expected
        assert "final" in rel
        # Hash-only: do not json.loads sealed final content.


def test_metric_arithmetic_invariants_from_development_decisions() -> None:
    from metrics import N_DEVELOPMENT_FAMILIES, N_MATCH, N_NOMATCH, system_end_to_end

    decisions = [
        json.loads(line)
        for line in (EVAL / "development_decisions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(decisions) == N_DEVELOPMENT_FAMILIES
    assert sum(1 for row in decisions if row["label"] == "MATCH") == N_MATCH
    assert sum(1 for row in decisions if row["label"] == "NO_MATCH") == N_NOMATCH
    metrics_payload = json.loads((EVAL / "development_metrics.json").read_text(encoding="utf-8"))
    for code in ("A", "B", "C", "D"):
        computed = system_end_to_end(decisions, system=code)
        recorded = metrics_payload["end_to_end"][code]
        assert computed["true_accepts"] == recorded["true_accepts"] == 11
        assert computed["false_accepts"] == recorded["false_accepts"] == 1
        assert computed["accepts"] == recorded["accepts"] == 12
        assert computed["match_abstains"] == recorded["match_abstains"] == 1
        assert computed["nomatch_abstains"] == recorded["nomatch_abstains"] == 9
        assert computed["abstains"] == recorded["abstains"] == 10
        assert computed["false_rejects"] == recorded["false_rejects"] == 0
        assert computed["false_rejects_frozen_definition"] == 0
        assert computed["true_accepts"] + computed["false_accepts"] == computed["accepts"]
        assert computed["accepts"] + computed["abstains"] == N_DEVELOPMENT_FAMILIES
        assert computed["decision_coverage"] + computed["abstention_rate"] == 1.0
        assert recorded["decision_coverage"] + recorded["abstention_rate"] == 1.0
        assert recorded["accepted_precision"] == round(11 / 12, 6)
        assert recorded["accepted_recall"] == round(11 / 12, 6)
        assert recorded["coverage"] == recorded["accepted_recall"]
        assert recorded["coverage_legacy_alias_of"] == "accepted_recall"
        assert recorded["decision_coverage"] == round(12 / 22, 6)
        assert recorded["abstention_rate"] == round(10 / 22, 6)
    audit = metrics_payload["metric_audit"]
    assert audit["METRIC_AUDIT_AFTER_DEVELOPMENT"] is True
    assert audit["scientific_decisions_changed"] is False


def test_closeout_metric_audit_does_not_change_science() -> None:
    payload = json.loads((EXPERIMENT / "FINAL.json").read_text(encoding="utf-8"))
    assert payload["METRIC_AUDIT_AFTER_DEVELOPMENT"] is True
    assert payload["scientific_decisions_changed"] is False
    assert payload["decision"] == "REJECT_HYBRID"
    assert payload["final_status"] == "SEALED_UNOPENED"
    assert payload["final_opened"] is False
    gate = json.loads((EVAL / "development_gate.json").read_text(encoding="utf-8"))
    assert gate["passed"] is False
    assert gate["verdict"] == "DEVELOPMENT_GATE_FAILED_FINAL_REMAINS_SEALED"
    failed = {item["clause"] for item in gate["clauses"] if item["result"] == "FAIL"}
    assert "false_accepts = 0" in failed
    assert "dangerous_false_accepts = 0" in failed
    assert "accepted_precision = 1.00 and true_accepts >= 1" in failed
    assert "D has at least +2 net true accepts vs B" in failed
    assert ">= 3 genuine embedding_added_rescues" in failed
    assert "rescues span >= 2 HARD semantic categories" in failed
