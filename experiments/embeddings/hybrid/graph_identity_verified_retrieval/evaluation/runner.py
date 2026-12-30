"""Evaluation runner. Freeze evaluator before any development BM25/Qwen execution."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = EVAL_DIR.parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from evaluation.artifacts import (  # noqa: E402
    EVALUATOR_SOURCE_FILES,
    sha256_file,
    write_json,
    write_jsonl,
    write_named_sha,
)
from evaluation.constants import EXPERIMENT_ID, N_DEVELOPMENT_FAMILIES, N_MATCH, N_NOMATCH  # noqa: E402
from evaluation.execute import execute_family  # noqa: E402
from evaluation.gate import evaluate_gate  # noqa: E402
from evaluation.loader import load_development_gold, load_development_runtime, refuse_final_path  # noqa: E402
from evaluation.metrics import score_split  # noqa: E402

PROTOCOL_SHA256 = "857d9da20401336bb45a74c3524576275353e461c74d07ed197b3fb6af332443"
IMPLEMENTATION_MANIFEST_SHA256 = "a5083be93d2872a26ecfe723526725388a89efdfd17d5a606a2b1a1179432205"
BENCHMARK_MANIFEST_SHA256 = "f17ee605b279e0a03804ba277523f739fe4eedcb04fa93a5aec22631b15f018b"
MANIFEST_PATH = EVAL_DIR / "evaluator_manifest.json"
MANIFEST_SHA_PATH = EVAL_DIR / "EVALUATOR_MANIFEST_SHA256.txt"
RAW_PATH = EVAL_DIR / "development_raw.jsonl"
RAW_SHA_PATH = EVAL_DIR / "DEVELOPMENT_RAW_SHA256.txt"
METRICS_PATH = EVAL_DIR / "development_metrics.json"
METRICS_SHA_PATH = EVAL_DIR / "DEVELOPMENT_METRICS_SHA256.txt"
GATE_PATH = EVAL_DIR / "development_gate.json"
GATE_SHA_PATH = EVAL_DIR / "DEVELOPMENT_GATE_SHA256.txt"
DEV_RUNTIME = EXPERIMENT_DIR / "data" / "development" / "runtime.jsonl"
DEV_GOLD = EXPERIMENT_DIR / "data" / "development" / "gold.jsonl"
CACHE_DIR = EVAL_DIR / "vector_cache"


def freeze_evaluator() -> dict:
    hashes = {name: sha256_file(EVAL_DIR / name) for name in EVALUATOR_SOURCE_FILES}
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "protocol_sha256": PROTOCOL_SHA256,
        "implementation_manifest_sha256": IMPLEMENTATION_MANIFEST_SHA256,
        "benchmark_manifest_sha256": BENCHMARK_MANIFEST_SHA256,
        "evaluator_source_sha256": hashes,
        "development_gate_constants": {
            "n_families": N_DEVELOPMENT_FAMILIES,
            "n_match": N_MATCH,
            "n_nomatch": N_NOMATCH,
            "inspection_k": 3,
            "semantic_reserved_max": 1,
            "max_review_burden": "8/28",
            "max_review_burden_delta": "4/28",
            "min_useful_review_precision": 0.5,
            "min_D_vs_A": 3,
            "min_D_vs_C": 2,
            "min_semantic_useful": 3,
            "min_hard_categories": 2,
        },
        "final_access": False,
        "model_execution_not_yet_started": True,
    }
    digest = write_json(MANIFEST_PATH, manifest)
    write_named_sha(MANIFEST_PATH, digest, MANIFEST_SHA_PATH.name)
    return manifest


def require_frozen_evaluator() -> dict:
    if not MANIFEST_PATH.is_file() or not MANIFEST_SHA_PATH.is_file():
        raise RuntimeError("evaluator is not frozen")
    listed = MANIFEST_SHA_PATH.read_text(encoding="utf-8").split()[0]
    actual = sha256_file(MANIFEST_PATH)
    if listed != actual:
        raise RuntimeError("evaluator manifest hash mismatch")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for name, expected in manifest["evaluator_source_sha256"].items():
        digest = sha256_file(EVAL_DIR / name)
        if digest != expected:
            raise RuntimeError(f"evaluator source mutated after freeze: {name}")
    return manifest


def execute_development() -> list[dict]:
    require_frozen_evaluator()
    refuse_final_path(DEV_RUNTIME)
    from evaluation.encoder import DevelopmentEncoder, require_pinned_snapshot

    require_pinned_snapshot()
    os.environ["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["GIH_MODEL_EXECUTION_AUTHORIZED"] = "1"
    families = load_development_runtime(DEV_RUNTIME)
    encoder = DevelopmentEncoder(CACHE_DIR)
    rows = []
    for family in families:
        scores = encoder.scores_for_family(
            family["query"].text,
            [(record.record_id, record.text) for record in family["candidates"]],
        )
        rows.append(
            execute_family(
                family["family_id"],
                family["query"],
                family["candidates"],
                semantic_scores=scores,
            )
        )
    digest = write_jsonl(RAW_PATH, rows)
    write_named_sha(RAW_PATH, digest, RAW_SHA_PATH.name)
    return rows


def score_development() -> dict:
    require_frozen_evaluator()
    if not RAW_PATH.is_file() or not RAW_SHA_PATH.is_file():
        raise RuntimeError("development raw outputs are not frozen")
    listed = RAW_SHA_PATH.read_text(encoding="utf-8").split()[0]
    if sha256_file(RAW_PATH) != listed:
        raise RuntimeError("development raw hash mismatch")
    refuse_final_path(DEV_GOLD)
    raw_rows = [json.loads(line) for line in RAW_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold = load_development_gold(DEV_GOLD)
    metrics = score_split(raw_rows, gold)
    metrics_digest = write_json(METRICS_PATH, metrics)
    write_named_sha(METRICS_PATH, metrics_digest, METRICS_SHA_PATH.name)
    gate = evaluate_gate(metrics)
    gate_digest = write_json(GATE_PATH, gate)
    write_named_sha(GATE_PATH, gate_digest, GATE_SHA_PATH.name)
    return gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze-evaluator", "execute-development", "score-development"))
    args = parser.parse_args(argv)
    if args.command == "freeze-evaluator":
        freeze_evaluator()
        print(f"evaluator frozen {MANIFEST_SHA_PATH.read_text(encoding='utf-8').strip()}")
        return 0
    if args.command == "execute-development":
        execute_development()
        print(f"raw frozen {RAW_SHA_PATH.read_text(encoding='utf-8').strip()}")
        return 0
    score_development()
    print(f"gate frozen {GATE_SHA_PATH.read_text(encoding='utf-8').strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
