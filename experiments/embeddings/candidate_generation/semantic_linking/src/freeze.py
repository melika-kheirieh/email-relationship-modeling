"""Write config.json and freeze_manifest.json. No scoring."""

from __future__ import annotations

from typing import Any

from .candidate_pool import pool_rule_payload, pool_rule_sha256
from .hashing import canonical_json, sha256_canonical, sha256_file, sha256_text
from .policy import (
    BM25_B,
    BM25_K1,
    BM25_TOKENIZATION,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CACHE_NAMESPACE,
    CONFIG_PATH,
    DATA_DIR,
    DEVELOPMENT_OPENING_GATE,
    DEVELOPMENT_STATUS,
    EVAL_CUTOFFS,
    EXPECTED_DATASET_HASHES,
    EXPECTED_DIMENSION,
    EXPERIMENT_ID,
    FINAL_STATUS,
    FINAL_SUCCESS_GATE,
    FORMAT_KIND,
    FREEZE_MANIFEST_PATH,
    GENUINE_WIN_RULE,
    HERE,
    LINKING_INSTRUCTION,
    LINKING_INSTRUCTION_SHA256,
    MATERIAL_RANK_DELTA,
    MAX_INPUT_LENGTH,
    MODEL_ID,
    MODEL_REVISION,
    NDCG_TREATMENT,
    NORMALIZATION_STRATEGY,
    POOLING_STRATEGY,
    POOL_RULE_PATH,
    PROTOCOL_STATUS,
    RRF_K,
    RRF_WEIGHTS,
    SCIENTIFIC_QUESTION,
    SOURCE_MAIN_SHA,
    TOKENIZER_PADDING_SIDE,
    TOKENIZER_REVISION,
    TRUNCATION_POLICY,
    load_instruction,
)
from .representation import representation_spec


def protocol_config() -> dict[str, Any]:
    instruction = load_instruction()
    spec = representation_spec()
    return {
        "experiment_id": EXPERIMENT_ID,
        "source_main_sha": SOURCE_MAIN_SHA,
        "scientific_question": SCIENTIFIC_QUESTION,
        "protocol_status": PROTOCOL_STATUS,
        "development_status": DEVELOPMENT_STATUS,
        "final_status": FINAL_STATUS,
        "final_scored": False,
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
        "instruction_sha256": LINKING_INSTRUCTION_SHA256,
        "query_representation": "Instruct: {instruction}\\nQuery:{text}",
        "document_representation": "raw_text_no_prefix",
        "bm25": {
            "k1": BM25_K1,
            "b": BM25_B,
            "tokenization": BM25_TOKENIZATION,
            "collection": "query_candidate_pool_only",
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
        "bootstrap": {
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "unit": "family",
        },
        "pool_construction_rule": pool_rule_payload(),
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
        "final_rankings_inspected": False,
        "model_download_authorised": False,
    }


def freeze_payload() -> dict[str, Any]:
    config = protocol_config()
    data_hashes = {
        "events.jsonl": sha256_file(DATA_DIR / "events.jsonl"),
        "development.jsonl": sha256_file(DATA_DIR / "development.jsonl"),
        "final.jsonl": sha256_file(DATA_DIR / "final.jsonl"),
        "relevance.jsonl": sha256_file(DATA_DIR / "relevance.jsonl"),
        "candidate_pools.json": sha256_file(DATA_DIR / "candidate_pools.json"),
        "families.json": sha256_file(DATA_DIR / "families.json"),
        "pool_construction_rule.json": sha256_file(POOL_RULE_PATH),
        "qwen_instruction.txt": sha256_file(HERE / "qwen_instruction.txt"),
        "config.json": sha256_file(CONFIG_PATH),
    }
    hashes = {
        "events": data_hashes["events.jsonl"],
        "development": data_hashes["development.jsonl"],
        "final": data_hashes["final.jsonl"],
        "relevance": data_hashes["relevance.jsonl"],
        "candidate_pools": data_hashes["candidate_pools.json"],
        "families": data_hashes["families.json"],
        "pool_rule": data_hashes["pool_construction_rule.json"],
        "instruction_file": data_hashes["qwen_instruction.txt"],
        "config": data_hashes["config.json"],
        "deterministic_pool_rule": pool_rule_sha256(),
    }
    payload = {
        **config,
        "hashes": hashes,
        "file_hashes": data_hashes,
        "instruction_equals_frozen_string": sha256_text(LINKING_INSTRUCTION)
        == LINKING_INSTRUCTION_SHA256,
        "final_rankings_inspected": False,
        "development_metrics_inspected_at_freeze": False,
        "model_download_authorised": False,
    }
    if EXPECTED_DATASET_HASHES:
        for key, expected in EXPECTED_DATASET_HASHES.items():
            if hashes[key] != expected:
                raise ValueError(f"STOP: dataset hash changed for {key}")
    return payload


def write_config() -> dict[str, Any]:
    config = protocol_config()
    CONFIG_PATH.write_text(canonical_json(config) + "\n", encoding="utf-8")
    return config


def write_freeze_manifest() -> dict[str, Any]:
    payload = freeze_payload()
    digest = sha256_canonical(payload)
    manifest = {**payload, "config_hash": digest, "freeze_manifest_sha256_of_payload": digest}
    FREEZE_MANIFEST_PATH.write_text(canonical_json(manifest) + "\n", encoding="utf-8")
    return manifest
