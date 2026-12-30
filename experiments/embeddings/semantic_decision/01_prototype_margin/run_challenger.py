#!/usr/bin/env python3
"""Encode prototype+development rows and run the A4 semantic challenger.

The real encoder is the frozen A3 representation. This command never loads,
encodes, inspects, predicts or scores the confirmation set. Threshold selection
uses development rows only. Predictions stay under experiments/embedding/v1/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

try:  # pragma: no cover - supports both module and script execution
    from .embedding_backend import FrozenE5Backend, runtime_metadata
    from .embedding_core import (
        DATA_DIR,
        EmbeddingConfig,
        LocalEmbeddingCache,
        load_role_rows,
        manifest_summary,
        select_rows_for_embedding,
        sha256_bytes,
        write_jsonl,
    )
    from .run_embedding_smoke import encode_rows
    from .semantic_challenger import (
        ACTS,
        SCORING_RULE,
        THRESHOLD_GRID,
        build_prototype_bank,
        evaluate_threshold_grid,
        predict_acts,
        score_vector_against_bank,
        select_shared_threshold,
    )
except ImportError:  # pragma: no cover
    from embedding_backend import FrozenE5Backend, runtime_metadata
    from embedding_core import (
        DATA_DIR,
        EmbeddingConfig,
        LocalEmbeddingCache,
        load_role_rows,
        manifest_summary,
        select_rows_for_embedding,
        sha256_bytes,
        write_jsonl,
    )
    from run_embedding_smoke import encode_rows
    from semantic_challenger import (
        ACTS,
        SCORING_RULE,
        THRESHOLD_GRID,
        build_prototype_bank,
        evaluate_threshold_grid,
        predict_acts,
        score_vector_against_bank,
        select_shared_threshold,
    )


ALLOWED_ROLES = ("prototype", "development")
HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE / "runs" / "development"


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_challenger_rows(
    data_dir: Path = DATA_DIR,
    *,
    roles: Sequence[str] = ALLOWED_ROLES,
) -> list[dict[str, Any]]:
    """Load only the A4-permitted roles and refuse confirmation-set rows."""
    if tuple(roles) != ALLOWED_ROLES:
        raise ValueError("A4 may load only the prototype and development roles")
    rows = select_rows_for_embedding(load_role_rows(data_dir, roles=roles), allowed_roles=roles)
    if any(row["data_role"] not in ALLOWED_ROLES for row in rows):
        raise RuntimeError("confirmation-set or other roles cannot enter the A4 challenger")
    if any(str(row["scenario_family_id"]).startswith("FD") for row in rows):
        raise RuntimeError("confirmation-set families cannot enter the A4 challenger")
    return rows


def split_roles(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prototype = [dict(row) for row in rows if row["data_role"] == "prototype"]
    development = [dict(row) for row in rows if row["data_role"] == "development"]
    if len(prototype) + len(development) != len(rows):
        raise RuntimeError("challenger row split left residual roles")
    return prototype, development


def vectors_by_id(encoded_items: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    vectors: dict[str, list[float]] = {}
    for item in encoded_items:
        if item["supported"] and item["vector"] is not None:
            vectors[item["example_id"]] = list(item["vector"])
    return vectors


def _runtime_versions() -> dict[str, str | None]:
    meta = runtime_metadata(device="cpu", backend="transformers")
    return {
        "python_version": meta.python_version,
        "torch_version": meta.torch_version,
        "transformers_version": meta.transformers_version,
        "sentence_transformers_version": meta.sentence_transformers_version,
    }


def score_development_rows(
    development_rows: Sequence[Mapping[str, Any]],
    encoded_by_id: Mapping[str, Mapping[str, Any]],
    bank,
    threshold: float,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for row in development_rows:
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
        if row["expected_verdict"] == "INSUFFICIENT_EVIDENCE":
            record["predicted_acts"] = []
            record["prediction_reason"] = "genuine_evidence_insufficiency"
            scored.append(record)
            continue
        predicted = predict_acts(per_act, threshold)
        record["predicted_acts"] = predicted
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
        help="experiment-local embedding cache directory",
    )
    args = parser.parse_args()

    rows = load_challenger_rows()
    prototype_rows, development_rows = split_roles(rows)
    runtime_versions = _runtime_versions()
    config = EmbeddingConfig().with_runtime_versions(
        transformers_version=runtime_versions["transformers_version"],
        torch_version=runtime_versions["torch_version"],
        python_version=runtime_versions["python_version"],
        sentence_transformers_version=runtime_versions["sentence_transformers_version"],
    )

    backend = FrozenE5Backend.load(config)
    cache = LocalEmbeddingCache(args.cache_dir)
    encoded_items, encode_report = encode_rows(
        backend,
        config,
        rows,
        cache=cache,
        use_cache=True,
    )
    encoded_by_id = {item["example_id"]: item for item in encoded_items}
    vectors = vectors_by_id(encoded_items)
    missing_prototype = [
        row["example_id"] for row in prototype_rows if row["example_id"] not in vectors
    ]
    if missing_prototype:
        raise RuntimeError(f"prototype rows missing supported vectors: {missing_prototype}")

    bank = build_prototype_bank(prototype_rows, vectors)
    scores_by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for row in development_rows:
        encoded = encoded_by_id[row["example_id"]]
        if not encoded["supported"] or encoded.get("vector") is None:
            continue
        scores_by_id[row["example_id"]] = score_vector_against_bank(encoded["vector"], bank)

    scored_for_grid = [row for row in development_rows if row["example_id"] in scores_by_id]
    grid_results = evaluate_threshold_grid(scored_for_grid, scores_by_id)
    selection = select_shared_threshold(grid_results)
    threshold = float(selection["threshold"])
    development_records = score_development_rows(
        development_rows,
        encoded_by_id,
        bank,
        threshold,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = args.output_dir / "development_scores.jsonl"
    grid_path = args.output_dir / "threshold_grid.json"
    bank_path = args.output_dir / "prototype_bank.json"
    run_path = args.output_dir / "challenger_run.json"
    write_jsonl(scores_path, development_records)
    grid_path.write_text(json.dumps(grid_results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    bank_path.write_text(
        json.dumps(
            {
                "scoring_rule": SCORING_RULE,
                "aggregation": bank.aggregation,
                "fingerprint": bank.fingerprint(),
                "support": bank.support_report(),
                "prototype_example_ids": list(bank.prototype_example_ids),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    run_report = {
        "experiment_id": "embedding-v1",
        "block": "A4",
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
            "threshold_grid": list(THRESHOLD_GRID),
            "selected_threshold": threshold,
            "selection": selection,
            "prototype_bank_fingerprint": bank.fingerprint(),
        },
        "inputs": {
            "prototype_sha256": file_sha256(DATA_DIR / "prototype.jsonl"),
            "development_sha256": file_sha256(DATA_DIR / "development.jsonl"),
            "selection": manifest_summary(rows),
            "prototype_rows": len(prototype_rows),
            "development_rows": len(development_rows),
            "no_confirmation_set_loaded": True,
            "no_public_calibration_loaded": True,
        },
        "code_hashes": {
            "semantic_challenger.py": source_sha256(HERE / "semantic_challenger.py"),
            "run_challenger.py": source_sha256(HERE / "run_challenger.py"),
            "score_challenger.py": source_sha256(HERE / "score_challenger.py"),
        },
        "encode_report": encode_report,
        "production_boundary": {
            "requirements_txt_unchanged": True,
            "production_pipeline_untouched": True,
            "predictions_are_experiment_local": True,
        },
        "artifact_paths": {
            "development_scores": str(scores_path),
            "threshold_grid": str(grid_path),
            "prototype_bank": str(bank_path),
            "challenger_run": str(run_path),
        },
    }
    run_path.write_text(json.dumps(run_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(
        {
            "selected_threshold": threshold,
            "defensible": selection["defensible"],
            "rule": selection["rule"],
            "prototype_bank_fingerprint": bank.fingerprint(),
            "development_rows": len(development_rows),
            "output_dir": str(args.output_dir),
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
