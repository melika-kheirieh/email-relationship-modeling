"""Write freeze_manifest.json from authored artifacts. No scoring."""

from __future__ import annotations

from typing import Any

from .hashing import canonical_json, sha256_canonical, sha256_file, sha256_text
from .policy import (
    AMENDMENT_ID,
    AMENDMENT_REASON,
    AMENDMENT_RECORD_PATH,
    BM25_B,
    BM25_K1,
    BM25_TOKENIZATION,
    CACHE_NAMESPACE,
    CONFIG_PATH,
    DATA_DIR,
    DEVELOPMENT_OPENING_GATE,
    DEVELOPMENT_STATUS,
    EVAL_CUTOFFS,
    EXPECTED_DATASET_HASHES,
    EXPECTED_DIMENSION,
    FINAL_STATUS,
    FINAL_SUCCESS_GATE,
    FORMAT_KIND,
    FREEZE_MANIFEST_PATH,
    GENUINE_WIN_RULE,
    HERE,
    MATERIAL_RANK_DELTA,
    MAX_INPUT_LENGTH,
    MODEL_ID,
    MODEL_REVISION,
    NDCG_TREATMENT,
    NORMALIZATION_STRATEGY,
    POOLING_STRATEGY,
    PRE_AMENDMENT_CONFIG_HASH,
    PROTOCOL_STATUS,
    RETRIEVAL_INSTRUCTION,
    RETRIEVAL_INSTRUCTION_SHA256,
    RRF_K,
    RRF_WEIGHTS,
    SCIENTIFIC_QUESTION,
    TOKENIZER_PADDING_SIDE,
    TOKENIZER_REVISION,
    TRUNCATION_POLICY,
    load_instruction,
)
from .representation import representation_spec


def amendment_record() -> dict[str, Any]:
    return {
        "id": AMENDMENT_ID,
        "reason": AMENDMENT_REASON,
        "kind": "representation_contract_correction",
        "performance_driven_tuning": False,
        "development_results_already_observed": True,
        "final_rankings_observed": False,
        "benchmark_or_gate_choices_changed_after_development": False,
        "pre_amendment_development_results": "development_pre_amendment.json",
        "pre_amendment_freeze_manifest": "freeze_manifest.pre_amendment.json",
        "pre_amendment_config": "config.pre_amendment.json",
        "pre_amendment_config_hash": PRE_AMENDMENT_CONFIG_HASH,
        "dataset_hashes_unchanged": True,
        "bm25_unchanged": True,
        "rrf_unchanged": True,
        "metric_definitions_unchanged": True,
        "development_gate_unchanged": True,
        "final_keep_gate_unchanged": True,
        "query_contract": "Instruct: {instruction}\\nQuery:{text}",
        "document_contract": "raw_text_no_prefix",
    }


def protocol_config() -> dict[str, Any]:
    instruction = load_instruction()
    spec = representation_spec()
    return {
        "experiment_id": "evidence_retrieval_v1",
        "scientific_question": SCIENTIFIC_QUESTION,
        "protocol_status": PROTOCOL_STATUS,
        "development_status": DEVELOPMENT_STATUS,
        "final_status": FINAL_STATUS,
        "final_evaluation_authorised": False,
        "production_integration_authorised": False,
        "cache_namespace": CACHE_NAMESPACE,
        "model": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "tokenizer_revision": TOKENIZER_REVISION,
        },
        "representation": spec,
        "instruction": instruction,
        "instruction_sha256": RETRIEVAL_INSTRUCTION_SHA256,
        "bm25": {
            "k1": BM25_K1,
            "b": BM25_B,
            "tokenization": BM25_TOKENIZATION,
        },
        "rrf": {
            "k": RRF_K,
            "weights": dict(RRF_WEIGHTS),
        },
        "metrics": {
            "cutoffs": list(EVAL_CUTOFFS),
            "ndcg_treatment": NDCG_TREATMENT,
            "genuine_win_rule": GENUINE_WIN_RULE,
            "material_rank_delta": MATERIAL_RANK_DELTA,
        },
        "development_opening_gate": DEVELOPMENT_OPENING_GATE,
        "final_success_gate": FINAL_SUCCESS_GATE,
        "candidates": ["bm25", "embedding", "rrf"],
        "pooling_strategy": POOLING_STRATEGY,
        "normalization_strategy": NORMALIZATION_STRATEGY,
        "max_input_length": MAX_INPUT_LENGTH,
        "truncation_policy": TRUNCATION_POLICY,
        "format_kind": FORMAT_KIND,
        "tokenizer_padding_side": TOKENIZER_PADDING_SIDE,
        "expected_dimension": EXPECTED_DIMENSION,
        "device": "cpu",
        "trust_remote_code": False,
        "amendment": amendment_record(),
        "development_metrics_already_observed_before_this_amendment": True,
        "final_rankings_inspected": False,
    }


def freeze_payload() -> dict[str, Any]:
    config = protocol_config()
    data_hashes = {
        "corpus.jsonl": sha256_file(DATA_DIR / "corpus.jsonl"),
        "development.jsonl": sha256_file(DATA_DIR / "development.jsonl"),
        "final.jsonl": sha256_file(DATA_DIR / "final.jsonl"),
        "relevance.jsonl": sha256_file(DATA_DIR / "relevance.jsonl"),
        "families.json": sha256_file(DATA_DIR / "families.json"),
        "qwen_instruction.txt": sha256_file(HERE / "qwen_instruction.txt"),
        "config.json": sha256_file(CONFIG_PATH),
    }
    return {
        **config,
        "hashes": {
            "corpus": data_hashes["corpus.jsonl"],
            "development": data_hashes["development.jsonl"],
            "final": data_hashes["final.jsonl"],
            "relevance": data_hashes["relevance.jsonl"],
            "families": data_hashes["families.json"],
            "instruction_file": data_hashes["qwen_instruction.txt"],
            "config": data_hashes["config.json"],
        },
        "file_hashes": data_hashes,
        "instruction_equals_frozen_string": sha256_text(RETRIEVAL_INSTRUCTION)
        == RETRIEVAL_INSTRUCTION_SHA256,
        "final_rankings_inspected": False,
        "development_metrics_inspected_at_original_freeze": False,
        "development_metrics_observed_before_amendment": True,
        "model_download_authorised": False,
        "amendment": amendment_record(),
        "expected_dataset_hashes": EXPECTED_DATASET_HASHES,
    }


def write_config() -> dict[str, Any]:
    config = protocol_config()
    CONFIG_PATH.write_text(canonical_json(config) + "\n", encoding="utf-8")
    return config


def write_amendment_record() -> dict[str, Any]:
    record = amendment_record()
    AMENDMENT_RECORD_PATH.write_text(canonical_json(record) + "\n", encoding="utf-8")
    return record


def write_freeze_manifest() -> dict[str, Any]:
    payload = freeze_payload()
    digest = sha256_canonical(payload)
    manifest = {**payload, "config_hash": digest, "freeze_manifest_sha256_of_payload": digest}
    for key, expected in EXPECTED_DATASET_HASHES.items():
        if manifest["hashes"][key] != expected:
            raise ValueError(f"STOP: dataset hash changed for {key}")
    FREEZE_MANIFEST_PATH.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    write_amendment_record()
    write_config()
    manifest = write_freeze_manifest()
    print(manifest["config_hash"])
    print(manifest["hashes"])
