"""Evidence Retrieval v1 contracts. Ordinary tests must not load or download models."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.embeddings.evidence_retrieval import CAND_DOCS, CAND_EXP, EXPERIMENT, ROOT, SD

from src.bm25 import BM25Index, tokenize
from src.cache import VectorCache
from src.data import (
    historical_semantic_decision_texts,
    load_corpus,
    load_families,
    load_queries,
    load_relevance,
    refuse_final_scoring,
    relevance_index,
    validate_benchmark,
)
from src.encode import resolve_vectors
from src.hashing import sha256_canonical, sha256_file, sha256_text
from src.metrics import family_outcome, genuine_win, ndcg_at_k, query_metrics, recall_at_k
from src.policy import (
    AMENDMENT_REASON,
    BM25_B,
    BM25_K1,
    DEVELOPMENT_OPENING_GATE,
    DOCUMENT_PROMPT,
    EXPECTED_DATASET_HASHES,
    EXPECTED_DIMENSION,
    FINAL_EVALUATION_AUTHORISED,
    FINAL_STATUS,
    FINAL_SUCCESS_GATE,
    FORBIDDEN_ACT_INSTRUCTION,
    MAX_INPUT_LENGTH,
    MODEL_ID,
    MODEL_REVISION,
    NORMALIZATION_STRATEGY,
    POOLING_STRATEGY,
    PRE_AMENDMENT_CONFIG_HASH,
    REQUIRED_CATEGORIES,
    RETRIEVAL_INSTRUCTION,
    RETRIEVAL_INSTRUCTION_SHA256,
    ROLE_DOCUMENT,
    ROLE_QUERY,
    RRF_K,
    RRF_WEIGHTS,
    TOKENIZER_PADDING_SIDE,
    TOKENIZER_REVISION,
    TRUNCATION_POLICY,
)
from src.ranking import cosine, rank_by_cosine
from src.representation import (
    cache_key_for_text,
    cache_key_payload,
    format_document_input,
    format_qwen_input,
    representation_spec,
)
from src.rrf import fuse_rankings


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_schema_and_sizes():
    summary = validate_benchmark()
    assert 90 <= summary["corpus"] <= 130
    assert 8 <= summary["development"] <= 10
    assert 16 <= summary["final"] <= 20
    assert 24 <= summary["development"] + summary["final"] <= 30
    for row in load_corpus():
        assert row["doc_id"] and row["text"]
        assert row["authored_before_scoring"] is True
    for split in ("development", "final"):
        for row in load_queries(split):
            assert row["split"] == split
            assert row["category"] in REQUIRED_CATEGORIES
            assert row["authored_before_scoring"] is True


def test_relevance_contract():
    rel = load_relevance()
    assert {row["label"] for row in rel} <= {"RELEVANT", "IRRELEVANT", "AMBIGUOUS"}
    assert "AMBIGUOUS" in {row["label"] for row in rel}
    idx = relevance_index(rel)
    for split in ("development", "final"):
        for row in load_queries(split):
            assert idx[row["query_id"]]["RELEVANT"]
            assert idx[row["query_id"]]["HARD_NEGATIVE"]
            for doc_id in idx[row["query_id"]]["HARD_NEGATIVE"]:
                assert doc_id not in idx[row["query_id"]]["RELEVANT"]


def test_family_independence_and_no_root_leakage():
    families = load_families()
    audit = families["audit"]
    assert audit["no_dev_final_root_overlap"] is True
    assert audit["no_templated_duplicates"] is True
    assert audit["shared_corpus"] is True
    rows = families["families"]
    roots = [row["root_id"] for row in rows]
    assert len(roots) == len(set(roots))
    dev_roots = {row["root_id"] for row in rows if row["split"] == "development"}
    final_roots = {row["root_id"] for row in rows if row["split"] == "final"}
    assert not (dev_roots & final_roots)
    assert len({row["query_id"] for row in rows}) == len(rows)
    assert len({row["family_id"] for row in rows}) == len(rows)


def test_final_is_sealed_unopened():
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    assert freeze["final_status"] == FINAL_STATUS == "SEALED_UNOPENED"
    assert freeze["final_evaluation_authorised"] is False
    assert FINAL_EVALUATION_AUTHORISED is False
    assert freeze["final_rankings_inspected"] is False
    with pytest.raises(ValueError, match="SEALED_UNOPENED"):
        refuse_final_scoring("final")


def test_no_semantic_decision_holdout_reuse():
    historical = historical_semantic_decision_texts()
    authored = [row["text"] for row in load_corpus()]
    authored += [row["text"] for row in load_queries("development") + load_queries("final")]
    assert not any(text in historical for text in authored)
    data_dir = EXPERIMENT / "data"
    assert not (data_dir / "final_diagnostic.jsonl").exists()
    assert "lockbox" not in str(data_dir)
    assert "semantic_decision" not in str(data_dir)


def test_exact_qwen_pin_and_instruction_hash():
    spec = representation_spec()
    assert spec["model_id"] == MODEL_ID == "Qwen/Qwen3-Embedding-0.6B"
    assert spec["model_revision"] == MODEL_REVISION == TOKENIZER_REVISION
    assert MODEL_REVISION == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert spec["pooling_strategy"] == POOLING_STRATEGY == "last_token"
    assert spec["normalization_strategy"] == NORMALIZATION_STRATEGY == "l2"
    assert spec["tokenizer_padding_side"] == TOKENIZER_PADDING_SIDE == "left"
    assert spec["max_input_length"] == MAX_INPUT_LENGTH == 8192
    assert spec["truncation_policy"] == TRUNCATION_POLICY == "reject_overlength"
    assert spec["device"] == "cpu"
    assert spec["trust_remote_code"] is False
    assert spec["expected_dimension"] == EXPECTED_DIMENSION == 1024
    assert RETRIEVAL_INSTRUCTION != FORBIDDEN_ACT_INSTRUCTION
    assert sha256_text(RETRIEVAL_INSTRUCTION) == RETRIEVAL_INSTRUCTION_SHA256
    formatted = format_qwen_input("Need the kiln numbers.")
    assert formatted.startswith("Instruct: " + RETRIEVAL_INSTRUCTION)
    assert formatted.endswith("Query:Need the kiln numbers.")
    assert format_document_input("Need the kiln numbers.") == "Need the kiln numbers."
    assert not format_document_input("Need the kiln numbers.").startswith("Instruct:")
    spec = representation_spec()
    assert spec["query_and_corpus_share_contract"] is False
    assert spec["asymmetric_retrieval"] is True
    assert spec["document_prompt"] == DOCUMENT_PROMPT == "NONE"
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    assert freeze["instruction_sha256"] == RETRIEVAL_INSTRUCTION_SHA256
    assert freeze["model"]["model_revision"] == MODEL_REVISION
    assert freeze["final_status"] == "SEALED_UNOPENED"


def test_deterministic_bm25():
    docs = [("a", "invoice northwind po 4412 unpaid"), ("b", "unrelated cafeteria menu")]
    index = BM25Index(docs, k1=BM25_K1, b=BM25_B)
    assert index.score("northwind po 4412") == index.score("northwind po 4412")
    assert index.score("northwind po 4412")[0][0] == "a"
    assert tokenize("PO-4412") == ["po", "4412"]
    assert BM25_K1 == 1.5 and BM25_B == 0.75


def test_cosine_ranking_descending():
    ranked = rank_by_cosine([1.0, 0.0], [("near", [0.9, 0.1]), ("far", [0.0, 1.0]), ("mid", [0.5, 0.5])])
    assert [doc for doc, _ in ranked] == ["near", "mid", "far"]
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_deterministic_rrf():
    bm25 = [("d1", 3.0), ("d2", 2.0), ("d3", 1.0)]
    emb = [("d2", 0.9), ("d1", 0.8), ("d3", 0.1)]
    fused = fuse_rankings({"bm25": bm25, "embedding": emb}, k=RRF_K)
    assert fused == fuse_rankings({"bm25": bm25, "embedding": emb}, k=RRF_K)
    assert RRF_K == 60
    assert RRF_WEIGHTS == {"bm25": 1.0, "embedding": 1.0}
    scores = {doc: score for doc, score in fused}
    assert scores["d1"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["d2"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0][0] == "d1"


def test_metric_correctness_and_genuine_win_rule():
    metrics = query_metrics(["hn", "rel", "other"], {"rel"}, {"hn"}, corpus_size=10)
    assert metrics["recall_at_1"] == 0.0
    assert metrics["recall_at_3"] == 1.0
    assert metrics["mrr"] == 0.5
    assert metrics["first_relevant_rank"] == 2
    assert metrics["hard_negative_above_all_relevant"] is True
    assert recall_at_k(["rel", "x"], {"a", "rel"}, 1) == 0.5
    assert ndcg_at_k(["rel1", "rel2"], {"rel1", "rel2"}, 5) == pytest.approx(1.0)
    assert genuine_win(2, 3) is False
    assert genuine_win(2, 4) is False
    assert genuine_win(1, 4) is True
    assert genuine_win(1, 5) is True
    assert genuine_win(2, None) is True
    assert genuine_win(6, 20) is False
    assert family_outcome(1, 1, 1) == "TIE"
    assert family_outcome(None, None, None) == "ALL_FAIL"
    assert family_outcome(8, 1, 2) == "EMBEDDING_WIN"
    assert family_outcome(1, 8, 2) == "LEXICAL_WIN"
    assert family_outcome(8, 7, 1) == "HYBRID_WIN"


def test_cache_key_completeness():
    payload = cache_key_payload("hello", ROLE_QUERY)
    for key in (
        "role",
        "model_id",
        "model_revision",
        "tokenizer_revision",
        "instruction_sha256",
        "prompt",
        "pooling_strategy",
        "normalization_strategy",
        "max_input_length",
        "truncation_policy",
        "text_sha256",
    ):
        assert key in payload
    assert payload["role"] == ROLE_QUERY
    assert payload["instruction_sha256"] == RETRIEVAL_INSTRUCTION_SHA256
    assert payload["text_sha256"] == sha256_text("hello")
    document = cache_key_payload("hello", ROLE_DOCUMENT)
    assert document["role"] == ROLE_DOCUMENT
    assert document["instruction_sha256"] is None
    assert document["prompt"] == "NONE"
    assert sha256_canonical(payload) != sha256_canonical(document)
    other = dict(payload)
    other["instruction_sha256"] = "0" * 64
    assert sha256_canonical(payload) != sha256_canonical(other)
    assert cache_key_for_text("hello", ROLE_QUERY) != cache_key_for_text("hello!", ROLE_QUERY)
    assert cache_key_for_text("hello", ROLE_QUERY) != cache_key_for_text("hello", ROLE_DOCUMENT)


def test_full_cache_hit_does_not_call_model_load(tmp_path):
    cache = VectorCache(tmp_path / "vectors")
    text = "Need the kiln numbers."
    cache.store_vector(text, [0.1, 0.2, 0.3], role=ROLE_QUERY)

    def boom():
        raise AssertionError("model should not load on 100% cache hit")

    result = resolve_vectors([text], role=ROLE_QUERY, cache=cache, model_loader=boom)
    assert result.model_loaded is False
    assert result.cache_hits == 1
    assert result.cache_misses == 0
    assert result.lookup_before_model_load is True
    assert result.vectors[text] == [0.1, 0.2, 0.3]


def test_document_cache_does_not_reuse_query_prefixed_vectors(tmp_path):
    cache = VectorCache(tmp_path / "vectors")
    text = "Need the kiln numbers."
    cache.store_vector(text, [9.0, 9.0], role=ROLE_QUERY)

    def boom():
        raise AssertionError("document miss must not silently reuse query vectors")

    hits, missing, legacy = cache.lookup_texts([text], role=ROLE_DOCUMENT)
    assert missing == [text]
    assert hits == {}
    assert legacy == 0
    with pytest.raises(AssertionError, match="document miss"):
        resolve_vectors([text], role=ROLE_DOCUMENT, cache=cache, model_loader=boom)


def test_no_candidate_generation_keep_or_final_open_yet():
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    assert freeze["final_status"] == "SEALED_UNOPENED"
    assert freeze["production_integration_authorised"] is False
    assert freeze["final_success_gate"]["embedding_keep_name"] == "KEEP_FOR_CANDIDATE_GENERATION"
    for path in (
        EXPERIMENT / "README.md",
        CAND_EXP / "README.md",
        CAND_DOCS / "README.md",
    ):
        text = path.read_text(encoding="utf-8")
        assert "KEEP_FOR_CANDIDATE_GENERATION**" not in text
        assert "final KEEP" not in text.lower()


def test_production_isolation():
    assert (ROOT / "requirements.txt").read_text(encoding="utf-8").strip() == "pytest==9.1.1"
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "Qwen" not in dockerfile
    assert "torch" not in dockerfile
    for path in (ROOT / "submission" / "src").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "evidence_retrieval" not in source
        assert "candidate_generation" not in source
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("experiments.embeddings")
    assert "torch" in (EXPERIMENT / "requirements.txt").read_text(encoding="utf-8")
    for path in (EXPERIMENT / "src").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("submission")
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("submission")
                assert not node.module.startswith("experiments.embeddings.semantic_decision")


def test_ordinary_sources_do_not_import_torch_at_module_level():
    for name in (
        "policy.py",
        "bm25.py",
        "ranking.py",
        "rrf.py",
        "metrics.py",
        "cache.py",
        "representation.py",
        "data.py",
        "hashing.py",
        "encode.py",
        "evaluate.py",
        "freeze.py",
    ):
        tree = ast.parse((EXPERIMENT / "src" / name).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in {"torch", "transformers"}
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("torch")
                assert not node.module.startswith("transformers")


def test_evaluate_refuses_final_split():
    denied = subprocess.run(
        [sys.executable, str(EXPERIMENT / "run_development.py"), "--split", "final"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert denied.returncode != 0
    assert "SEALED_UNOPENED" in (denied.stderr + denied.stdout)


def test_freeze_hashes_match_files():
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    mapping = {
        "corpus": EXPERIMENT / "data" / "corpus.jsonl",
        "development": EXPERIMENT / "data" / "development.jsonl",
        "final": EXPERIMENT / "data" / "final.jsonl",
        "relevance": EXPERIMENT / "data" / "relevance.jsonl",
        "families": EXPERIMENT / "data" / "families.json",
        "config": EXPERIMENT / "config.json",
    }
    for key, path in mapping.items():
        assert freeze["hashes"][key] == sha256_file(path)
    assert freeze["development_opening_gate"]["recall_at_5_min"] == DEVELOPMENT_OPENING_GATE["recall_at_5_min"]
    assert freeze["final_success_gate"]["recall_at_5_min"] == FINAL_SUCCESS_GATE["recall_at_5_min"]
    assert freeze["bm25"]["k1"] == 1.5
    assert freeze["rrf"]["k"] == 60


def test_required_categories_and_hard_negatives_present():
    rows = load_families()["families"]
    assert set(REQUIRED_CATEGORIES) <= {row["category"] for row in rows}
    for row in rows:
        assert len(row["hard_negative_doc_ids"]) >= 2
        assert len(row["relevant_doc_ids"]) >= 1


def test_shared_corpus_not_per_query():
    ids = {row["doc_id"] for row in load_corpus()}
    assert len(ids) >= 90
    for family in load_families()["families"]:
        for doc_id in family["relevant_doc_ids"] + family["hard_negative_doc_ids"]:
            assert doc_id in ids


def test_semantic_linking_started_and_closed():
    assert (CAND_EXP / "semantic_linking").is_dir()
    assert (CAND_DOCS / "semantic_linking").is_dir()


def test_development_results_keep_final_sealed():
    results = _json(EXPERIMENT / "development_results.json")
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    assert results["final_status"] == freeze["final_status"] == "SEALED_UNOPENED"
    assert results["final_scored"] is False
    assert results["final_rankings_inspected"] is False
    assert results["production_integration_authorised"] is False
    assert results["split"] == "development"
    assert results["cache"]["lookup_before_model_load"] is True
    assert not (EXPERIMENT / "runs" / "final").exists()
    pre = _json(EXPERIMENT / "development_pre_amendment.json")
    assert pre["final_scored"] is False
    assert pre["final_status"] == "SEALED_UNOPENED"
    assert (EXPERIMENT / "development_pre_amendment.json").is_file()
    docs = (ROOT / "docs" / "embeddings" / "candidate_generation" / "evidence_retrieval" / "DEVELOPMENT.md").read_text(
        encoding="utf-8"
    )
    assert "SEALED_UNOPENED" in docs


def test_freeze_unchanged_by_development_scoring():
    freeze = _json(EXPERIMENT / "freeze_manifest.json")
    assert freeze["hashes"]["corpus"] == sha256_file(EXPERIMENT / "data" / "corpus.jsonl")
    assert freeze["hashes"]["final"] == sha256_file(EXPERIMENT / "data" / "final.jsonl")
    for key, digest in EXPECTED_DATASET_HASHES.items():
        assert freeze["hashes"][key] == digest
    assert freeze["final_status"] == "SEALED_UNOPENED"
    assert freeze["final_rankings_inspected"] is False
    assert freeze["amendment"]["reason"] == AMENDMENT_REASON
    assert freeze["amendment"]["pre_amendment_config_hash"] == PRE_AMENDMENT_CONFIG_HASH
    assert freeze["development_opening_gate"]["recall_at_5_min"] == 0.75
    assert freeze["development_opening_gate"]["min_genuine_semantic_wins_over_bm25"] == 3
    pre = _json(EXPERIMENT / "freeze_manifest.pre_amendment.json")
    assert pre["config_hash"] == PRE_AMENDMENT_CONFIG_HASH
    assert freeze["config_hash"] != pre["config_hash"]


def test_does_not_modify_semantic_decision_tree():
    assert (SD / "FINAL.json").is_file()
    assert (SD / "01_prototype_margin").is_dir()
    src = (EXPERIMENT / "src" / "evaluate.py").read_text(encoding="utf-8")
    assert "final_diagnostic" not in src


def test_canonical_closeout_rejects_final_unopened():
    closeout = _json(EXPERIMENT / "FINAL.json")
    docs = (
        ROOT
        / "docs"
        / "embeddings"
        / "candidate_generation"
        / "evidence_retrieval"
        / "FINAL.md"
    ).read_text(encoding="utf-8")
    assert closeout["status"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert closeout["development_gate"] == "FAILED"
    assert closeout["final_status"] == "SEALED_UNOPENED"
    assert closeout["final_scored"] is False
    assert closeout["final_rankings_inspected"] is False
    assert closeout["production_integration_authorised"] is False
    assert closeout["pre_amendment_is_canonical"] is False
    assert closeout["genuine_semantic_wins"] == 1
    assert closeout["winning_categories"] == ["sparse_context"]
    assert closeout["canonical_result"] == "development_results.json"
    assert closeout["canonical_dev_metrics"]["bm25"]["recall_at_5"] == 0.75
    assert closeout["canonical_dev_metrics"]["qwen_corrected"]["recall_at_5"] == 0.75
    assert closeout["canonical_dev_metrics"]["rrf_corrected"]["recall_at_5"] == 0.75
    assert "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED" in docs
    assert "SEALED_UNOPENED" in docs
    assert "only one genuine" in docs.lower() or "Only one genuine" in docs
    for key, digest in EXPECTED_DATASET_HASHES.items():
        assert closeout["dataset_hashes"][key] == digest
    assert (EXPERIMENT / "development_pre_amendment.json").is_file()
    assert (EXPERIMENT / "config.pre_amendment.json").is_file()
    assert (EXPERIMENT / "freeze_manifest.pre_amendment.json").is_file()
    assert not (EXPERIMENT / "runs" / "final").exists()
    assert not (EXPERIMENT / "runs" / "final_rankings.json").exists()
    assert not (EXPERIMENT / "final_rankings.json").exists()
    assert not (EXPERIMENT / "final_results.json").exists()
    assert FINAL_EVALUATION_AUTHORISED is False
    assert FINAL_STATUS == "SEALED_UNOPENED"
