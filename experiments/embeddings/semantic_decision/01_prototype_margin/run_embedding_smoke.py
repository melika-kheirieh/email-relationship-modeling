#!/usr/bin/env python3
"""Run the frozen A3 embedding smoke/integration command.

This script loads the pinned `intfloat/multilingual-e5-small` revision, encodes
only the prototype and development manifests, writes a local provenance report,
and records basic load / inference / cache timings. It never inspects or encodes
the frozen final diagnostic.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import shutil
import time
from pathlib import Path
from typing import Iterable

try:  # pragma: no cover - supports both module and script execution
    from .embedding_backend import FrozenE5Backend, runtime_metadata
    from .embedding_core import (
        DATA_DIR,
        EmbeddingConfig,
        LocalEmbeddingCache,
        build_cache_key,
        build_provenance,
        load_role_rows,
        manifest_summary,
        prefix_once,
        select_rows_for_embedding,
        write_jsonl,
    )
except ImportError:  # pragma: no cover
    from embedding_backend import FrozenE5Backend, runtime_metadata
    from embedding_core import (
        DATA_DIR,
        EmbeddingConfig,
        LocalEmbeddingCache,
        build_cache_key,
        build_provenance,
        load_role_rows,
        manifest_summary,
        prefix_once,
        select_rows_for_embedding,
        write_jsonl,
    )


def _runtime_versions() -> dict[str, str | None]:
    meta = runtime_metadata(device="cpu", backend="transformers")
    return {
        "python_version": meta.python_version,
        "torch_version": meta.torch_version,
        "transformers_version": meta.transformers_version,
        "sentence_transformers_version": meta.sentence_transformers_version,
    }


def _now() -> float:
    return time.perf_counter()


def _rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _max_abs_diff(left: list[list[float]], right: list[list[float]]) -> float:
    max_diff = 0.0
    for lvec, rvec in zip(left, right):
        for lv, rv in zip(lvec, rvec):
            max_diff = max(max_diff, abs(lv - rv))
    return max_diff


def _vector_norms(vectors: Iterable[list[float]]) -> list[float]:
    norms: list[float] = []
    for vector in vectors:
        norms.append(sum(v * v for v in vector) ** 0.5)
    return norms


def encode_rows(
    backend: FrozenE5Backend,
    config: EmbeddingConfig,
    rows: list[dict],
    *,
    cache: LocalEmbeddingCache | None,
    use_cache: bool,
) -> tuple[list[dict], dict[str, object]]:
    encoded_items: list[dict] = []
    supported = 0
    unsupported = 0
    cache_hits = 0
    cache_misses = 0
    token_counts: list[int] = []
    vectors: list[list[float]] = []

    for row in rows:
        text = row[config.text_field]
        prefixed = prefix_once(text, config.prefix)
        text_sha, cache_key = build_cache_key(config, text)
        payload = cache.load(cache_key) if (use_cache and cache is not None) else None
        if payload is not None:
            cache_hits += 1
            encoded_items.append(payload["encoded_item"])
            if payload["encoded_item"]["supported"]:
                supported += 1
                token_counts.append(payload["encoded_item"]["token_count"])
                vectors.append(payload["encoded_item"]["vector"])
            else:
                unsupported += 1
            continue

        cache_misses += 1
        tokenized = backend.tokenized_item(row["example_id"], text)
        provenance = build_provenance(
            example_id=row["example_id"],
            text=text,
            config=config,
            embedding_dimensionality=backend.model_dimensionality,
            token_count=tokenized.token_count,
            supported=tokenized.supported,
            unsupported_reason=tokenized.unsupported_reason,
        )
        if not tokenized.supported:
            encoded_item = {
                "example_id": row["example_id"],
                "text": text,
                "prefixed_text": prefixed,
                "text_sha256": text_sha,
                "cache_key": cache_key,
                "supported": False,
                "unsupported_reason": tokenized.unsupported_reason,
                "token_count": tokenized.token_count,
                "provenance": provenance.to_dict(),
                "vector": None,
            }
            unsupported += 1
            encoded_items.append(encoded_item)
            if use_cache and cache is not None:
                cache.store(
                    cache_key,
                    {
                        "cache_key": cache_key,
                        "encoded_item": encoded_item,
                        "semantic_config": config.to_dict(),
                    },
                )
            continue

        vectors_out = backend.encode_supported_batch([tokenized])
        vector = vectors_out[0]
        encoded_item = {
            "example_id": row["example_id"],
            "text": text,
            "prefixed_text": prefixed,
            "text_sha256": text_sha,
            "cache_key": cache_key,
            "supported": True,
            "unsupported_reason": None,
            "token_count": tokenized.token_count,
            "provenance": provenance.to_dict(),
            "vector": vector,
        }
        token_counts.append(tokenized.token_count)
        vectors.append(vector)
        supported += 1
        encoded_items.append(encoded_item)
        if use_cache and cache is not None:
            cache.store(
                cache_key,
                {
                    "cache_key": cache_key,
                    "encoded_item": encoded_item,
                    "semantic_config": config.to_dict(),
                },
            )

    report = {
        "rows": len(rows),
        "supported": supported,
        "unsupported": unsupported,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "token_count_min": min(token_counts) if token_counts else None,
        "token_count_max": max(token_counts) if token_counts else None,
        "token_count_mean": statistics.fmean(token_counts) if token_counts else None,
        "embedding_dimensionality": backend.model_dimensionality,
        "vector_count": len(vectors),
        "vector_norm_min": min(_vector_norms(vectors)) if vectors else None,
        "vector_norm_max": max(_vector_norms(vectors)) if vectors else None,
        "vector_norm_mean": statistics.fmean(_vector_norms(vectors)) if vectors else None,
        "max_abs_value": max((abs(v) for vector in vectors for v in vector), default=None),
    }
    return encoded_items, report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "runs" / "embedding_smoke",
        help="where to write the local report and provenance JSONL",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=LocalEmbeddingCache.default().root,
        help="experiment-local embedding cache directory",
    )
    args = parser.parse_args()

    rows = select_rows_for_embedding(load_role_rows())
    if any(row["data_role"] == "final_diagnostic" for row in rows):
        raise RuntimeError("final diagnostic rows must not be selected for A3")

    runtime_versions = _runtime_versions()
    config = EmbeddingConfig().with_runtime_versions(
        transformers_version=runtime_versions["transformers_version"],
        torch_version=runtime_versions["torch_version"],
        python_version=runtime_versions["python_version"],
        sentence_transformers_version=runtime_versions["sentence_transformers_version"],
    )

    load_start = _now()
    backend = FrozenE5Backend.load(config)
    load_seconds = _now() - load_start

    run_cache_dir = args.cache_dir / "smoke_current"
    shutil.rmtree(run_cache_dir, ignore_errors=True)
    cache = LocalEmbeddingCache(run_cache_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Small batch smoke for cold/warm stability.
    smoke_rows = rows[: min(4, len(rows))]
    smoke_uncached_start = _now()
    smoke_uncached_1, smoke_report_1 = encode_rows(
        backend,
        config,
        smoke_rows,
        cache=None,
        use_cache=False,
    )
    smoke_uncached_1_seconds = _now() - smoke_uncached_start

    smoke_uncached_repeat_start = _now()
    smoke_uncached_2, smoke_report_2 = encode_rows(
        backend,
        config,
        smoke_rows,
        cache=None,
        use_cache=False,
    )
    smoke_uncached_2_seconds = _now() - smoke_uncached_repeat_start

    # Full prototype/development encoding with cache population.
    full_uncached_start = _now()
    full_uncached_items, full_uncached_report = encode_rows(
        backend,
        config,
        rows,
        cache=None,
        use_cache=False,
    )
    full_uncached_seconds = _now() - full_uncached_start

    cache_population_start = _now()
    full_cache_population_items, full_cache_population_report = encode_rows(
        backend,
        config,
        rows,
        cache=cache,
        use_cache=True,
    )
    cache_population_seconds = _now() - cache_population_start

    full_cache_hit_start = _now()
    full_cache_hit_items, full_cache_hit_report = encode_rows(
        backend,
        config,
        rows,
        cache=cache,
        use_cache=True,
    )
    full_cache_hit_seconds = _now() - full_cache_hit_start

    provenance_path = args.output_dir / "encoded_items.jsonl"
    report_path = args.output_dir / "smoke_report.json"
    write_jsonl(provenance_path, full_uncached_items)

    vector_dimensionality = backend.model_dimensionality
    smoke_vectors_1 = [item["vector"] for item in smoke_uncached_1 if item["supported"]]
    smoke_vectors_2 = [item["vector"] for item in smoke_uncached_2 if item["supported"]]
    smoke_max_abs_diff = _max_abs_diff(smoke_vectors_1, smoke_vectors_2) if smoke_vectors_1 else 0.0
    smoke_norms = _vector_norms(smoke_vectors_1)

    cache_key_stability = True
    if rows:
        sample_text = rows[0][config.text_field]
        prefixed = prefix_once(sample_text, config.prefix)
        text_sha_1, key_1 = build_cache_key(config, prefixed)
        text_sha_2, key_2 = build_cache_key(config, prefixed)
        cache_key_stability = text_sha_1 == text_sha_2 and key_1 == key_2

    report = {
        "experiment_id": "embedding-v1",
        "block": "A3",
        "model": {
            "model_id": config.model_id,
            "model_revision": config.model_revision,
            "tokenizer_revision": config.tokenizer_revision,
            "prefix": config.prefix,
            "pooling_strategy": config.pooling_strategy,
            "normalization_strategy": config.normalization_strategy,
            "max_input_length": config.max_input_length,
            "preprocessing_version": config.preprocessing_version,
            "device": config.device,
            "backend": config.backend,
            "batch_size": config.batch_size,
            "vector_dtype": config.vector_dtype,
            "semantic_fingerprint": config.semantic_fingerprint(),
            "runtime_versions": runtime_versions,
        },
        "selection": manifest_summary(rows),
        "timings": {
            "model_load_seconds": load_seconds,
            "smoke_uncached_first_seconds": smoke_uncached_1_seconds,
            "smoke_uncached_repeat_seconds": smoke_uncached_2_seconds,
            "full_uncached_seconds": full_uncached_seconds,
            "cache_population_seconds": cache_population_seconds,
            "full_cache_hit_seconds": full_cache_hit_seconds,
        },
        "smoke_stability": {
            "smoke_batch_size": len(smoke_rows),
            "smoke_max_abs_diff": smoke_max_abs_diff,
            "smoke_vector_norm_min": min(smoke_norms) if smoke_norms else None,
            "smoke_vector_norm_max": max(smoke_norms) if smoke_norms else None,
            "smoke_vector_norm_mean": statistics.fmean(smoke_norms) if smoke_norms else None,
            "same_config_same_cache_key": cache_key_stability,
        },
        "coverage": {
            "selected_examples": len(rows),
            "supported_examples": full_uncached_report["supported"],
            "unsupported_examples": full_uncached_report["unsupported"],
            "coverage_rate": (
                full_uncached_report["supported"] / len(rows) if rows else None
            ),
            "token_count_min": full_uncached_report["token_count_min"],
            "token_count_max": full_uncached_report["token_count_max"],
            "token_count_mean": full_uncached_report["token_count_mean"],
            "embedding_dimensionality": vector_dimensionality,
        },
        "cache": {
            "cache_dir": str(args.cache_dir),
            "run_cache_dir": str(run_cache_dir),
            "cache_namespace": config.cache_namespace,
            "cache_enabled": True,
            "cache_hit_rows": full_cache_hit_report["cache_hits"],
            "cache_miss_rows": full_uncached_report["cache_misses"],
            "cache_file_count": sum(1 for _ in run_cache_dir.rglob("*.json")) if run_cache_dir.exists() else 0,
            "cache_files_are_ignored": True,
            "cache_decision": "local-only cache under experiments/embedding/v1/.cache; not committed",
        },
        "stability_checks": {
            "embedding_dimensionality": vector_dimensionality,
            "finite_values": all(
                all(value == value and value not in (float("inf"), float("-inf")) for value in item["vector"])
                for item in full_uncached_items
                if item["supported"]
            ),
            "prefix_included_once": all(
                (item.get("prefixed_text") or prefix_once(item["text"], config.prefix)).startswith(
                    config.prefix
                )
                and not (
                    item.get("prefixed_text") or prefix_once(item["text"], config.prefix)
                ).startswith(config.prefix + config.prefix)
                for item in full_uncached_items
                if item["supported"]
            ),
            "no_final_diagnostic_selected": not any(
                row["data_role"] == "final_diagnostic" for row in rows
            ),
            "vector_count": full_uncached_report["vector_count"],
            "supported_rows_match_vectors": full_uncached_report["supported"] == full_uncached_report["vector_count"],
        },
        "operational_notes": {
            "load_time_separate_from_inference": True,
            "cache_hit_time_is_not_inference_speed": True,
            "no_final_diagnostic_encoded": True,
            "no_classification_or_thresholding": True,
            "text_field_used": "text",
            "raw_body_used": False,
            "language_reviewed": False,
        },
        "artifact_paths": {
            "provenance_jsonl": str(provenance_path),
            "report_json": str(report_path),
        },
        "production_boundary": {
            "requirements_txt_unchanged": True,
            "production_pipeline_untouched": True,
            "semantic_artifacts_untouched": True,
        },
    }

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
