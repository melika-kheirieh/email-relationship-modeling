#!/usr/bin/env python3
"""A5 confirmation run: encode and predict the frozen final diagnostic once.

Uses the frozen A3 representation and the frozen A4 prototype-bank challenger
at threshold 0.04. Does not search thresholds, does not implement a hybrid, and
does not modify prototypes. Prototype rows are encoded only to rebuild the
frozen bank; they are not scored.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import resource
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

try:  # pragma: no cover
    from .a5_freeze import (
        FROZEN_BANK_FINGERPRINT,
        FROZEN_FINAL_SHA256,
        FROZEN_MODEL_ID,
        FROZEN_MODEL_REVISION,
        FROZEN_THRESHOLD,
        HYBRID_DECISION,
        HYBRID_IMPLEMENTED,
        load_final_diagnostic_rows,
        verify_frozen_inputs,
    )
    from .embedding_backend import FrozenE5Backend, runtime_metadata
    from .embedding_core import (
        DATA_DIR,
        EmbeddingConfig,
        LocalEmbeddingCache,
        load_role_rows,
        manifest_summary,
        write_jsonl,
    )
    from .run_challenger import file_sha256, source_sha256, vectors_by_id
    from .run_embedding_smoke import encode_rows
    from .semantic_challenger import (
        SCORING_RULE,
        THRESHOLD_GRID,
        build_prototype_bank,
        predict_acts,
        score_vector_against_bank,
    )
except ImportError:  # pragma: no cover
    from a5_freeze import (
        FROZEN_BANK_FINGERPRINT,
        FROZEN_FINAL_SHA256,
        FROZEN_MODEL_ID,
        FROZEN_MODEL_REVISION,
        FROZEN_THRESHOLD,
        HYBRID_DECISION,
        HYBRID_IMPLEMENTED,
        load_final_diagnostic_rows,
        verify_frozen_inputs,
    )
    from embedding_backend import FrozenE5Backend, runtime_metadata
    from embedding_core import (
        DATA_DIR,
        EmbeddingConfig,
        LocalEmbeddingCache,
        load_role_rows,
        manifest_summary,
        write_jsonl,
    )
    from run_challenger import file_sha256, source_sha256, vectors_by_id
    from run_embedding_smoke import encode_rows
    from semantic_challenger import (
        SCORING_RULE,
        THRESHOLD_GRID,
        build_prototype_bank,
        predict_acts,
        score_vector_against_bank,
    )


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE / "runs" / "final_diagnostic"


def _runtime_versions() -> dict[str, str | None]:
    meta = runtime_metadata(device="cpu", backend="transformers")
    return {
        "python_version": meta.python_version,
        "torch_version": meta.torch_version,
        "transformers_version": meta.transformers_version,
        "sentence_transformers_version": meta.sentence_transformers_version,
    }


def _rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def predict_confirmation_rows(
    rows: Sequence[Mapping[str, Any]],
    encoded_by_id: Mapping[str, Mapping[str, Any]],
    bank,
    threshold: float,
) -> list[dict[str, Any]]:
    """Apply the frozen threshold. Do not invent gold labels on insufficiency."""
    scored: list[dict[str, Any]] = []
    for row in rows:
        encoded = encoded_by_id[row["example_id"]]
        record: dict[str, Any] = {
            "example_id": row["example_id"],
            "scenario_family_id": row["scenario_family_id"],
            "data_role": row["data_role"],
            "language": row["language"],
            "expected_verdict": row["expected_verdict"],
            "expected_acts": list(row.get("expected_acts", [])),
            "forbidden_acts": list(row.get("forbidden_acts", [])),
            "act_polarity": row.get("act_polarity"),
            "multi_label": row.get("multi_label"),
            "label_confidence": row.get("label_confidence"),
            "supported": encoded["supported"],
            "unsupported_reason": encoded.get("unsupported_reason"),
            "per_act": None,
            "predicted_acts": [],
            "prediction_reason": None,
        }
        if not encoded["supported"] or encoded.get("vector") is None:
            record["prediction_reason"] = "unsupported_representation"
            scored.append(record)
            continue
        per_act = score_vector_against_bank(encoded["vector"], bank)
        record["per_act"] = per_act
        predicted = predict_acts(per_act, threshold)
        record["predicted_acts"] = predicted
        if row["expected_verdict"] == "INSUFFICIENT_EVIDENCE":
            record["prediction_reason"] = (
                "insufficiency_overclaim" if predicted else "genuine_evidence_insufficiency"
            )
        else:
            record["prediction_reason"] = "predicted" if predicted else "below_threshold"
        scored.append(record)
    return scored


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=LocalEmbeddingCache.default().root / "challenger_current",
    )
    args = parser.parse_args()

    if HYBRID_IMPLEMENTED:
        raise RuntimeError("A5 freeze forbids a hybrid")
    if FROZEN_THRESHOLD != 0.04:
        raise RuntimeError("A5 freeze requires threshold 0.04")

    freeze_hashes = verify_frozen_inputs()
    prototype_rows = load_role_rows(DATA_DIR, roles=("prototype",))
    final_rows = load_final_diagnostic_rows()

    runtime_versions = _runtime_versions()
    config = EmbeddingConfig().with_runtime_versions(
        transformers_version=runtime_versions["transformers_version"],
        torch_version=runtime_versions["torch_version"],
        python_version=runtime_versions["python_version"],
        sentence_transformers_version=runtime_versions["sentence_transformers_version"],
    )
    if config.model_id != FROZEN_MODEL_ID or config.model_revision != FROZEN_MODEL_REVISION:
        raise RuntimeError("A5 freeze requires the A3 model revision")

    load_start = time.perf_counter()
    backend = FrozenE5Backend.load(config)
    load_seconds = time.perf_counter() - load_start
    cache = LocalEmbeddingCache(args.cache_dir)

    encode_rows_all = prototype_rows + final_rows
    encode_start = time.perf_counter()
    encoded_items, encode_report = encode_rows(
        backend,
        config,
        encode_rows_all,
        cache=cache,
        use_cache=True,
    )
    encode_seconds = time.perf_counter() - encode_start
    encoded_by_id = {item["example_id"]: item for item in encoded_items}
    vectors = vectors_by_id(encoded_items)
    missing_prototype = [row["example_id"] for row in prototype_rows if row["example_id"] not in vectors]
    if missing_prototype:
        raise RuntimeError(f"prototype rows missing supported vectors: {missing_prototype}")

    bank = build_prototype_bank(prototype_rows, vectors)
    if bank.fingerprint() != FROZEN_BANK_FINGERPRINT:
        raise RuntimeError(
            f"prototype-bank fingerprint changed: {bank.fingerprint()} != {FROZEN_BANK_FINGERPRINT}"
        )

    records = predict_confirmation_rows(final_rows, encoded_by_id, bank, FROZEN_THRESHOLD)
    final_encoded = [item for item in encoded_items if item["example_id"] in {row["example_id"] for row in final_rows}]
    supported_final = sum(1 for item in final_encoded if item["supported"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = args.output_dir / "final_scores.jsonl"
    run_path = args.output_dir / "final_run.json"
    write_jsonl(scores_path, records)

    run_report = {
        "experiment_id": "embedding-v1",
        "block": "A5",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": "63d8f3766d8d5616924fd6830c5eff87b0dc4dd6",
        "hybrid": HYBRID_DECISION,
        "hybrid_implemented": False,
        "frozen_threshold": FROZEN_THRESHOLD,
        "threshold_grid_not_researched": list(THRESHOLD_GRID),
        "model": {
            "model_id": config.model_id,
            "model_revision": config.model_revision,
            "tokenizer_revision": config.tokenizer_revision,
            "prefix": config.prefix,
            "pooling_strategy": config.pooling_strategy,
            "normalization_strategy": config.normalization_strategy,
            "max_input_length": config.max_input_length,
            "device": config.device,
            "backend": config.backend,
            "embedding_dimensionality": backend.model_dimensionality,
            "semantic_fingerprint": config.semantic_fingerprint(),
            "runtime_versions": runtime_versions,
        },
        "scoring": {
            "rule": SCORING_RULE,
            "formula": (
                "score = mean_cosine(query, positive_family_centroids) - "
                "mean_cosine(query, negative_family_centroids); "
                "if no negative families, score = positive similarity only; "
                "if no positive families, the act is ineligible. "
                "The score is a ranking margin, not a probability."
            ),
            "selected_threshold": FROZEN_THRESHOLD,
            "prototype_bank_fingerprint": bank.fingerprint(),
        },
        "inputs": {
            "freeze_hashes": freeze_hashes,
            "final_diagnostic_sha256": FROZEN_FINAL_SHA256,
            "prototype_sha256": file_sha256(DATA_DIR / "prototype.jsonl"),
            "prototype_rows": len(prototype_rows),
            "final_rows": len(final_rows),
            "final_selection": manifest_summary(final_rows),
            "development_not_rescored": True,
            "public_calibration_not_used": True,
        },
        "coverage": {
            "final_examples": len(final_rows),
            "independent_families": manifest_summary(final_rows)["independent_families"],
            "supported": supported_final,
            "unsupported": len(final_rows) - supported_final,
            "coverage_rate": supported_final / len(final_rows) if final_rows else None,
        },
        "timings": {
            "model_load_seconds": load_seconds,
            "encode_seconds": encode_seconds,
            "peak_rss_bytes": _rss_bytes(),
        },
        "encode_report": encode_report,
        "code_hashes": {
            "semantic_challenger.py": source_sha256(HERE / "semantic_challenger.py"),
            "a5_freeze.py": source_sha256(HERE / "a5_freeze.py"),
            "run_final_diagnostic.py": source_sha256(HERE / "run_final_diagnostic.py"),
        },
        "production_boundary": {
            "predictions_are_experiment_local": True,
            "hybrid_not_implemented": True,
            "no_post_final_tuning": True,
        },
        "artifact_paths": {
            "final_scores": str(scores_path),
            "final_run": str(run_path),
        },
    }
    run_path.write_text(json.dumps(run_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(
        {
            "timestamp_utc": run_report["timestamp_utc"],
            "final_diagnostic_sha256": FROZEN_FINAL_SHA256,
            "threshold": FROZEN_THRESHOLD,
            "final_rows": len(final_rows),
            "supported": supported_final,
            "bank_fingerprint": bank.fingerprint(),
            "hybrid": HYBRID_DECISION,
            "output_dir": str(args.output_dir),
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
