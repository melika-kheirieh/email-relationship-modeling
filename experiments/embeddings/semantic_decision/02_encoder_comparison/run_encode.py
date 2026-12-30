#!/usr/bin/env python3
"""Encode embedding-v2 rows by inference phase.

Phase A (default, --phase fit_dev): encode prototype + threshold_dev only.
Phase C (--phase model_screen): encode model_screen only, after frozen thresholds exist.

Post-redesign encodes must not overwrite pre-redesign historical E5 vectors.
Do not run this script as part of the protocol-correction task.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any

try:  # pragma: no cover
    from .embedding_backend import FrozenEmbeddingBackend, runtime_metadata
    from .embedding_core import (
        DATA_DIR,
        EmbeddingConfig,
        FIT_DEV_ENCODE_ROOT,
        MODEL_SCREEN_ENCODE_ROOT,
        MODEL_SCREEN_ROLE,
        PHASE_FIT_DEV,
        PHASE_MODEL_SCREEN,
        LocalEmbeddingCache,
        build_cache_key,
        config_hash,
        format_model_input,
        load_fit_dev_rows,
        load_model_screen_rows,
        load_model_specs,
        refuse_pre_redesign_output,
        require_frozen_threshold_for_model_screen,
        sha256_file,
        write_json,
        write_jsonl,
    )
except ImportError:  # pragma: no cover
    from embedding_backend import FrozenEmbeddingBackend, runtime_metadata
    from embedding_core import (
        DATA_DIR,
        EmbeddingConfig,
        FIT_DEV_ENCODE_ROOT,
        MODEL_SCREEN_ENCODE_ROOT,
        MODEL_SCREEN_ROLE,
        PHASE_FIT_DEV,
        PHASE_MODEL_SCREEN,
        LocalEmbeddingCache,
        build_cache_key,
        config_hash,
        format_model_input,
        load_fit_dev_rows,
        load_model_screen_rows,
        load_model_specs,
        refuse_pre_redesign_output,
        require_frozen_threshold_for_model_screen,
        sha256_file,
        write_json,
        write_jsonl,
    )


HERE = Path(__file__).resolve().parent


def _rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def encode_rows(
    backend: FrozenEmbeddingBackend,
    config: EmbeddingConfig,
    rows: list[dict[str, Any]],
    *,
    cache: LocalEmbeddingCache | None,
    use_cache: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    encoded_items: list[dict[str, Any]] = []
    supported = 0
    unsupported = 0
    cache_hits = 0
    cache_misses = 0
    pending: list[tuple[dict[str, Any], Any, str, str]] = []

    spec = {
        "format_kind": config.format_kind,
        "prefix": config.prefix,
        "instruction": config.instruction,
    }
    for row in rows:
        text = row[config.text_field]
        formatted = format_model_input(text, spec)
        text_sha, cache_key = build_cache_key(config, formatted)
        payload = cache.load(cache_key) if (use_cache and cache is not None) else None
        if payload is not None:
            cache_hits += 1
            item = payload["encoded_item"]
            encoded_items.append(item)
            if item["supported"]:
                supported += 1
            else:
                unsupported += 1
            continue
        cache_misses += 1
        tokenized = backend.tokenized_item(row["example_id"], text)
        pending.append((row, tokenized, text_sha, cache_key))
        encoded_items.append({})  # placeholder

    # Encode cache misses in batches.
    miss_indices = [i for i, item in enumerate(encoded_items) if item == {}]
    miss_tokenized = [pending[j][1] for j in range(len(pending))]
    # Re-walk using pending order matching miss_indices
    assert len(miss_indices) == len(pending)
    batch_size = config.batch_size
    for start in range(0, len(pending), batch_size):
        chunk = pending[start : start + batch_size]
        supported_chunk = [item for _, item, _, _ in chunk if item.supported]
        vectors = backend.encode_supported_batch(supported_chunk) if supported_chunk else []
        vector_iter = iter(vectors)
        for offset, (row, tokenized, text_sha, cache_key) in enumerate(chunk):
            vector = next(vector_iter) if tokenized.supported else None
            encoded_item = {
                "example_id": row["example_id"],
                "scenario_family_id": row["scenario_family_id"],
                "data_role": row["data_role"],
                "language": row["language"],
                "text": row[config.text_field],
                "formatted_text": tokenized.formatted_text,
                "text_sha256": text_sha,
                "cache_key": cache_key,
                "supported": tokenized.supported,
                "unsupported_reason": tokenized.unsupported_reason,
                "token_count": tokenized.token_count,
                "vector": vector,
                "model_key": config.model_key,
                "model_id": config.model_id,
                "model_revision": config.model_revision,
                "tokenizer_revision": config.tokenizer_revision,
                "pooling_strategy": config.pooling_strategy,
                "normalization_strategy": config.normalization_strategy,
                "embedding_dimensionality": backend.model_dimensionality,
            }
            encoded_items[miss_indices[start + offset]] = encoded_item
            if tokenized.supported:
                supported += 1
            else:
                unsupported += 1
            if use_cache and cache is not None:
                cache.store(
                    cache_key,
                    {"cache_key": cache_key, "encoded_item": encoded_item, "semantic_config": config.to_dict()},
                )

    return encoded_items, {
        "supported": supported,
        "unsupported": unsupported,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "rows": len(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True, choices=["e5_small", "e5_base", "qwen3_06b"])
    parser.add_argument(
        "--phase",
        choices=[PHASE_FIT_DEV, PHASE_MODEL_SCREEN],
        default=PHASE_FIT_DEV,
        help="fit_dev encodes prototype+threshold_dev only. model_screen requires frozen thresholds.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--threshold-file", type=Path)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    specs = load_model_specs()
    spec = specs["candidates"][args.model_key]
    meta = runtime_metadata(device="cpu", backend="transformers")
    config = EmbeddingConfig.from_spec(
        args.model_key,
        spec,
        transformers_version=meta.transformers_version,
        torch_version=meta.torch_version,
        python_version=meta.python_version,
        sentence_transformers_version=meta.sentence_transformers_version,
    )
    if args.phase == PHASE_FIT_DEV:
        rows = load_fit_dev_rows()
        if any(row["data_role"] == MODEL_SCREEN_ROLE for row in rows):
            raise ValueError("Phase A / fit_dev encode must not load model_screen")
        output_dir = args.output_dir or (FIT_DEV_ENCODE_ROOT / args.model_key)
    else:
        require_frozen_threshold_for_model_screen(args.model_key, args.threshold_file)
        rows = load_model_screen_rows()
        output_dir = args.output_dir or (MODEL_SCREEN_ENCODE_ROOT / args.model_key)
    refuse_pre_redesign_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = None if args.no_cache else LocalEmbeddingCache.default()

    load_t0 = time.perf_counter()
    rss_before = _rss_bytes()
    backend = FrozenEmbeddingBackend.load(config)
    load_s = time.perf_counter() - load_t0
    encode_t0 = time.perf_counter()
    encoded, stats = encode_rows(backend, config, rows, cache=cache, use_cache=not args.no_cache)
    encode_s = time.perf_counter() - encode_t0
    rss_after = _rss_bytes()

    write_jsonl(output_dir / "encoded_items.jsonl", encoded)
    token_counts = [int(item["token_count"]) for item in encoded]
    families_by_role: dict[str, set[str]] = {}
    for row in rows:
        families_by_role.setdefault(row["data_role"], set()).add(row["scenario_family_id"])
    report = {
        "model_key": args.model_key,
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "tokenizer_revision": config.tokenizer_revision,
        "format_kind": config.format_kind,
        "prefix": config.prefix,
        "instruction": config.instruction,
        "pooling_strategy": config.pooling_strategy,
        "normalization_strategy": config.normalization_strategy,
        "tokenizer_padding_side": config.tokenizer_padding_side,
        "embedding_dimensionality": backend.model_dimensionality,
        "max_input_length": config.max_input_length,
        "device": config.device,
        "runtime": meta.__dict__,
        "data_hashes": {
            "prototype": sha256_file(DATA_DIR / "prototype.jsonl"),
            "threshold_dev": sha256_file(DATA_DIR / "threshold_dev.jsonl"),
            "model_screen": sha256_file(DATA_DIR / "model_screen.jsonl"),
            "scenario_families": sha256_file(DATA_DIR / "scenario_families.json"),
        },
        "model_screen_hash_is_file_integrity_only": True,
        "model_screen_encoded": False,
        "phase": args.phase,
        "encoded_roles": sorted({row["data_role"] for row in rows}),
        "independent_families": len({row["scenario_family_id"] for row in rows}),
        "families_by_role": {
            role: len(families) for role, families in sorted(families_by_role.items())
        },
        "token_count_min": min(token_counts) if token_counts else None,
        "token_count_max": max(token_counts) if token_counts else None,
        "cache_used": not args.no_cache,
        "config_hash": config_hash(),
        "load_seconds": load_s,
        "encode_seconds": encode_s,
        "rss_before": rss_before,
        "rss_after": rss_after,
        "stats": stats,
    }
    write_json(output_dir / "encode_report.json", report)
    print(json.dumps({k: report[k] for k in ("model_key", "model_revision", "stats", "encode_seconds")}, indent=2))


if __name__ == "__main__":
    main()
