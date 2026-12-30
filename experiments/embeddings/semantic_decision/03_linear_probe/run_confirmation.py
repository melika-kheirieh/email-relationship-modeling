#!/usr/bin/env python3
"""One-time embedding-v3 confirmation encode and frozen-candidate scoring.

Does not retune C, thresholds, labels, or heads. Production is not imported
until after the embedding status is fixed, and then only for the optional
text-only comparator.
"""

from __future__ import annotations

import json
import math
import pickle
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from classifier import act_confusion, predict_acts
from confirmation_decision_policy import (
    ACTS,
    BOUNDARY_FAMILIES,
    DIAGNOSTIC_ONLY,
    FROZEN_C,
    FROZEN_THRESHOLDS,
    HARD_CONTROLS,
    MULTI_ACT_FAMILIES,
    N_CONFIRMATION_FAMILIES,
    REQUEST_POSITIVE_FORMS,
    classify_family,
    decide_final_status,
    genuine_request_recovery,
    policy_payload,
)
from embedding_core import (
    DATA_DIR,
    FREEZE_MANIFEST_PATH,
    config_hash,
    load_json,
    load_jsonl,
    load_training_cv_rows,
    sha256_file,
    write_json,
    write_jsonl,
)
from policy import (
    COLLAPSE_FAMILY_FRACTION,
    CONFIRMATION_ENCODE_AUTHORISED,
    EXPECTED_DIMENSION,
    MODEL_ID,
    MODEL_REVISION,
    QWEN_INSTRUCTION,
    TOKENIZER_PADDING_SIDE,
    TOKENIZER_REVISION,
)
from representation import format_qwen_input

PRE_FIT_CONFIG_HASH = "91e133a6178ad5dcf7be3bb975227bccfb117f471a1240d535166bf54c08a33c"
PRE_FIT_FREEZE_FILE_SHA = "3b4f04e4357357ba7c0ccd61319b99220a40d7f619335c695bbffd0c763150ea"
DEVELOPMENT_FIT_SEAL_SHA = "c2252fcf4583929bfb826466f6efce22a34d01d3386623a571998e3d9f0ba0db"
FINAL_CANDIDATE_SEAL_SHA = "9bd9a63fb378a2cb3c5298c56ab238187d9a6f5f6e924abb10a6adf9394da3cd"
DEVELOPMENT_SHA = "79287390cc23fbfeef3fe4e66e121ea429d8d93fbc323844da55ea5acc8dfc2d"
QWEN_VECTORS_SHA = "fc36cf320d20eb560c548d3e781de391e6cfc4bfaac4ae5aa5d0693322bf7c13"
CONFIRMATION_SHA = "f316f96c8a7e49b1339e2cdfdbe914562da75e17daaf20ab938ae70f79131457"
FOLDS_SHA = "9bca48792948193381323cfa05f830115fe6538cfed14017cee01cb6e25c96c2"
HISTORICAL_ENCODE_PYTHON = "3.11.9"
HISTORICAL_TORCH = "2.13.0"
HISTORICAL_TRANSFORMERS = "5.16.1"
BATCH_SIZE = 4
FIRST_DIR = HERE / "runs" / "confirmation" / "first"
POLICY_PATH = HERE / "confirmation_decision_policy.json"
SEAL_PATH = HERE / "freeze_manifest.confirmation.json"
HEADS_DIR = HERE / "final_candidate" / "heads"
SKLEARN_DIR = HERE / "final_candidate" / "sklearn"

IMMUTABLE = (
    HERE / "freeze_manifest.json",
    HERE / "freeze_manifest.development_fit.json",
    HERE / "freeze_manifest.final_candidate.json",
    HERE / "selected_C.json",
    HERE / "thresholds.json",
    HERE / "ready_for_confirmation.json",
    HERE / "policy.py",
    HERE / "classifier.py",
    HERE / "representation.py",
    DATA_DIR / "development.jsonl",
    DATA_DIR / "folds.json",
    DATA_DIR / "confirmation.jsonl",
    DATA_DIR / "historical_qwen_development_vectors.jsonl",
    HERE / "runs" / "development_oof" / "oof_predictions.jsonl",
)


def _stop(reason: str, **payload: Any) -> None:
    raise SystemExit(json.dumps({"status": "STOP", "reason": reason, **payload}, indent=2))


def snapshot() -> dict[str, str]:
    return {str(path): sha256_file(path) for path in IMMUTABLE if path.is_file()}


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_v = math.exp(value)
    return exp_v / (1.0 + exp_v)


def json_probability(vector: list[float], coef: list[float], intercept: float) -> float:
    score = sum(float(a) * float(b) for a, b in zip(vector, coef, strict=True)) + float(intercept)
    return sigmoid(score)


def load_json_heads() -> dict[str, dict[str, Any]]:
    heads = {}
    for act in ACTS:
        spec = load_json(HEADS_DIR / f"{act}.json")
        if spec.get("act") != act:
            _stop("head act identity mismatch", act=act, got=spec.get("act"))
        if spec.get("C") != FROZEN_C:
            _stop("head C is not 1.0", act=act)
        coef = spec["coef"]
        if len(coef) != EXPECTED_DIMENSION:
            _stop("coefficient dimension mismatch", act=act, n=len(coef))
        if any(not math.isfinite(float(value)) for value in coef):
            _stop("non-finite coefficient", act=act)
        if not math.isfinite(float(spec["intercept"])):
            _stop("non-finite intercept", act=act)
        heads[act] = spec
    return heads


def verify_provenance() -> dict[str, Any]:
    freeze = load_json(FREEZE_MANIFEST_PATH)
    final = load_json(HERE / "freeze_manifest.final_candidate.json")
    selected = load_json(HERE / "selected_C.json")
    thresholds = load_json(HERE / "thresholds.json")
    mismatches = []
    if config_hash() != PRE_FIT_CONFIG_HASH:
        mismatches.append("live config hash")
    if freeze.get("config_hash") != PRE_FIT_CONFIG_HASH:
        mismatches.append("manifest config hash")
    if sha256_file(FREEZE_MANIFEST_PATH) != PRE_FIT_FREEZE_FILE_SHA:
        mismatches.append("pre-fit freeze file")
    if sha256_file(HERE / "freeze_manifest.development_fit.json") != DEVELOPMENT_FIT_SEAL_SHA:
        mismatches.append("development-fit seal")
    if sha256_file(HERE / "freeze_manifest.final_candidate.json") != FINAL_CANDIDATE_SEAL_SHA:
        mismatches.append("final-candidate seal")
    if sha256_file(DATA_DIR / "development.jsonl") != DEVELOPMENT_SHA:
        mismatches.append("development data")
    if sha256_file(DATA_DIR / "historical_qwen_development_vectors.jsonl") != QWEN_VECTORS_SHA:
        mismatches.append("historical Qwen vectors")
    if sha256_file(DATA_DIR / "confirmation.jsonl") != CONFIRMATION_SHA:
        mismatches.append("confirmation data")
    if sha256_file(DATA_DIR / "folds.json") != FOLDS_SHA:
        mismatches.append("folds")
    if selected.get("selected_C") != FROZEN_C or final.get("selected_C") != FROZEN_C:
        mismatches.append("selected C")
    live_thr = {act: thresholds["acts"][act]["threshold"] for act in ACTS}
    if live_thr != FROZEN_THRESHOLDS or final.get("thresholds") != FROZEN_THRESHOLDS:
        mismatches.append("frozen thresholds")
    if final.get("final_candidate_status") != "FROZEN_FOR_CONFIRMATION":
        mismatches.append("final_candidate_status")
    if freeze.get("confirmation_status") != "SEALED_UNOPENED":
        mismatches.append("pre-fit confirmation_status")
    if CONFIRMATION_ENCODE_AUTHORISED:
        mismatches.append("policy confirmation encode flag flipped")
    if (HERE / "data" / "confirmation_vectors.jsonl").exists():
        mismatches.append("unexpected confirmation_vectors.jsonl")
    if mismatches:
        _stop("provenance mismatch", mismatches=mismatches)
    expected_hashes = final["model_artifact_hashes"]
    for act in ACTS:
        got = {
            "json": sha256_file(HEADS_DIR / f"{act}.json"),
            "npz": sha256_file(HEADS_DIR / f"{act}.npz"),
            "sklearn_pickle": sha256_file(SKLEARN_DIR / f"{act}.pkl"),
        }
        if got != expected_hashes[act]:
            _stop("model artifact hash mismatch", act=act, expected=expected_hashes[act], got=got)
    if (FIRST_DIR / "encoded_items.jsonl").exists():
        _stop("confirmation embeddings unexpectedly already exist")
    return {"freeze": freeze, "final": final, "before": snapshot()}


def development_parity(heads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    import numpy as np

    development = load_training_cv_rows()
    vectors = {item["example_id"]: item["vector"] for item in load_jsonl(DATA_DIR / "historical_qwen_development_vectors.jsonl")}
    diffs = []
    disagreements = []
    sklearn_ok = True
    sklearn_error = None
    for act in ACTS:
        spec = heads[act]
        coef = spec["coef"]
        intercept = float(spec["intercept"])
        threshold = FROZEN_THRESHOLDS[act]
        estimator = None
        try:
            estimator = pickle.loads((SKLEARN_DIR / f"{act}.pkl").read_bytes())
        except Exception as exc:  # pragma: no cover
            sklearn_ok = False
            sklearn_error = f"{act}: {exc}"
            break
        for row in development:
            vector = vectors[row["example_id"]]
            json_p = json_probability(vector, coef, intercept)
            x = np.asarray(vector, dtype=np.float64).reshape(1, -1)
            sk_p = float(estimator.predict_proba(x)[0][list(estimator.classes_).index(1)])
            diffs.append(abs(json_p - sk_p))
            json_hat = json_p >= threshold
            sk_hat = sk_p >= threshold
            if json_hat != sk_hat:
                disagreements.append(
                    {
                        "example_id": row["example_id"],
                        "act": act,
                        "json_p": json_p,
                        "sklearn_p": sk_p,
                        "threshold": threshold,
                    }
                )
    report = {
        "n_comparisons": len(diffs),
        "max_abs_probability_difference": max(diffs) if diffs else None,
        "mean_abs_probability_difference": (sum(diffs) / len(diffs)) if diffs else None,
        "frozen_threshold_disagreements": disagreements,
        "all_frozen_threshold_decisions_match": not disagreements,
        "sklearn_loaded": sklearn_ok,
        "sklearn_error": sklearn_error,
        "canonical_scorer": "transparent_json_coef_intercept",
        "development_only": True,
        "confirmation_not_used": True,
    }
    write_json(HERE / "pre_open_json_sklearn_parity.json", report)
    if not sklearn_ok or disagreements:
        _stop("JSON/sklearn parity failed; confirmation not opened", parity=report)
    return report


def persist_policy() -> str:
    payload = policy_payload()
    if POLICY_PATH.exists():
        existing = load_json(POLICY_PATH)
        if existing != payload:
            _stop("existing confirmation decision policy drifted")
    else:
        write_json(POLICY_PATH, payload)
    return sha256_file(POLICY_PATH)


def encode_confirmation() -> dict[str, Any]:
    from embedding_backend import FrozenQwenBackend, runtime_metadata

    confirmation = load_jsonl(DATA_DIR / "confirmation.jsonl")
    if len(confirmation) != N_CONFIRMATION_FAMILIES:
        _stop("confirmation family count is not 25")
    if any(row.get("language") != "en" or row.get("is_translation_of") for row in confirmation):
        _stop("confirmation is not English-root only")
    FIRST_DIR.mkdir(parents=True, exist_ok=False)
    write_json(FIRST_DIR / "decision_policy.json", policy_payload())
    policy_note = {
        "first_confirmation_access": True,
        "cache_used": False,
        "cache_hits": 0,
        "historical_qwen_runtime": {
            "python_version": HISTORICAL_ENCODE_PYTHON,
            "torch_version": HISTORICAL_TORCH,
            "transformers_version": HISTORICAL_TRANSFORMERS,
            "device": "cpu",
        },
    }
    write_json(FIRST_DIR / "pre_encode_runtime_intent.json", policy_note)
    meta = runtime_metadata(device="cpu")
    differences = []
    if meta.python_version != HISTORICAL_ENCODE_PYTHON:
        differences.append(
            f"python {meta.python_version} vs historical encode {HISTORICAL_ENCODE_PYTHON}"
        )
    if meta.torch_version != HISTORICAL_TORCH:
        differences.append(f"torch {meta.torch_version} vs {HISTORICAL_TORCH}")
    if meta.transformers_version != HISTORICAL_TRANSFORMERS:
        differences.append(f"transformers {meta.transformers_version} vs {HISTORICAL_TRANSFORMERS}")
    write_json(
        FIRST_DIR / "runtime_difference_before_scoring.json",
        {
            "historical_representation_dependencies_reproduced": not differences,
            "differences": differences,
            "compensation": "none",
            "thresholds_not_changed": True,
            "live_runtime": meta.__dict__,
        },
    )
    rss_before = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    load_t0 = time.perf_counter()
    backend = FrozenQwenBackend.load(
        model_id=MODEL_ID,
        model_revision=MODEL_REVISION,
        tokenizer_revision=TOKENIZER_REVISION,
        padding_side=TOKENIZER_PADDING_SIDE,
        device="cpu",
    )
    load_s = time.perf_counter() - load_t0
    encode_t0 = time.perf_counter()
    encoded = []
    truncated = 0
    norms = []
    for start in range(0, len(confirmation), BATCH_SIZE):
        chunk = confirmation[start : start + BATCH_SIZE]
        items = backend.encode_texts([row["text"] for row in chunk])
        for row, item in zip(chunk, items, strict=True):
            if item["formatted_text"] != format_qwen_input(row["text"]):
                _stop("formatted_text mismatch", example_id=row["example_id"])
            if item["vector"] is None:
                _stop("unsupported confirmation text", example_id=row["example_id"])
            if len(item["vector"]) != EXPECTED_DIMENSION:
                _stop("confirmation embedding dimension mismatch")
            norm = math.sqrt(sum(float(v) * float(v) for v in item["vector"]))
            norms.append(norm)
            if item.get("truncated"):
                truncated += 1
            encoded.append(
                {
                    "example_id": row["example_id"],
                    "scenario_family_id": row["scenario_family_id"],
                    "data_role": "confirmation",
                    "language": row["language"],
                    "text": row["text"],
                    "formatted_text": item["formatted_text"],
                    "vector": item["vector"],
                    "token_count": item["token_count"],
                    "supported": item["supported"],
                    "truncated": bool(item.get("truncated")),
                    "l2_norm": norm,
                    "model_id": MODEL_ID,
                    "model_revision": MODEL_REVISION,
                    "tokenizer_revision": TOKENIZER_REVISION,
                    "instruction": QWEN_INSTRUCTION,
                    "pooling_strategy": "last_token",
                    "normalization_strategy": "l2",
                    "tokenizer_padding_side": TOKENIZER_PADDING_SIDE,
                    "embedding_dimensionality": EXPECTED_DIMENSION,
                    "device": "cpu",
                    "first_confirmation_access": True,
                    "cache_hit": False,
                }
            )
    encode_s = time.perf_counter() - encode_t0
    write_jsonl(FIRST_DIR / "encoded_items.jsonl", encoded)
    report = {
        "first_confirmation_access": True,
        "cache_used": False,
        "cache_hits": 0,
        "cache_misses": len(encoded),
        "n_families": len(encoded),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "instruction": QWEN_INSTRUCTION,
        "format_kind": "qwen_instruct_query",
        "pooling_strategy": "last_token",
        "normalization_strategy": "l2",
        "tokenizer_padding_side": TOKENIZER_PADDING_SIDE,
        "embedding_dimensionality": EXPECTED_DIMENSION,
        "device": "cpu",
        "batch_size": BATCH_SIZE,
        "truncated_count": truncated,
        "token_count_min": min(item["token_count"] for item in encoded),
        "token_count_max": max(item["token_count"] for item in encoded),
        "l2_norm_min": min(norms),
        "l2_norm_max": max(norms),
        "runtime": meta.__dict__,
        "model_parameter_dtype": backend.torch_dtype,
        "load_seconds": load_s,
        "encode_seconds": encode_s,
        "rss_before": rss_before,
        "rss_after": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "historical_dependency_differences": differences,
        "confirmation_sha256_file_integrity": CONFIRMATION_SHA,
        "encoded_roles": ["confirmation"],
        "fr_nl_included": False,
    }
    write_json(FIRST_DIR / "encode_report.json", report)
    return {"encoded": encoded, "report": report}


def score_confirmation(encoded: list[dict[str, Any]], heads: dict[str, dict[str, Any]], confirmation: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {row["example_id"]: row for row in confirmation}
    predictions = []
    predicted_by_id = {}
    distances = {act: [] for act in ACTS}
    near_1e3 = []
    near_5e3 = []
    for item in encoded:
        row = by_id[item["example_id"]]
        scores = {}
        predicted = []
        per_act = {}
        for act in ACTS:
            spec = heads[act]
            proba = json_probability(item["vector"], spec["coef"], float(spec["intercept"]))
            threshold = FROZEN_THRESHOLDS[act]
            fired = proba >= threshold
            scores[act] = proba
            distance = abs(proba - threshold)
            distances[act].append(distance)
            record = {
                "probability": proba,
                "threshold": threshold,
                "fired": fired,
                "abs_distance_to_threshold": distance,
                "gold_state": row["act_states"][act],
            }
            per_act[act] = record
            if fired:
                predicted.append(act)
            if distance <= 1e-3:
                near_1e3.append({"example_id": item["example_id"], "act": act, **record})
            if distance <= 5e-3:
                near_5e3.append({"example_id": item["example_id"], "act": act, **record})
        if predict_acts(scores, FROZEN_THRESHOLDS) != predicted:
            _stop("predict_acts mismatch")
        family_class = classify_family(row["expected_acts"], predicted, row["forbidden_acts"])
        predicted_by_id[item["example_id"]] = predicted
        predictions.append(
            {
                "example_id": item["example_id"],
                "scenario_family_id": row["scenario_family_id"],
                "expected_acts": list(row["expected_acts"]),
                "forbidden_acts": list(row["forbidden_acts"]),
                "ambiguous_acts": list(row.get("ambiguous_acts") or []),
                "predicted_acts": predicted,
                "probabilities": scores,
                "family_class": family_class,
                "definite_fp_acts": sorted(set(predicted) & set(row["forbidden_acts"])),
                "genuine_request_recovery": genuine_request_recovery(
                    row["expected_acts"], predicted, row["forbidden_acts"]
                ),
                "per_act": per_act,
                "C": FROZEN_C,
                "scorer": "transparent_json_coef_intercept",
            }
        )
    write_jsonl(FIRST_DIR / "predictions.jsonl", predictions)
    return {
        "predictions": predictions,
        "predicted_by_id": predicted_by_id,
        "threshold_distances": {
            "min_per_act": {act: min(values) for act, values in distances.items()},
            "within_1e-3": near_1e3,
            "within_5e-3": near_5e3,
        },
    }


def evaluate(predictions: list[dict[str, Any]], confirmation: list[dict[str, Any]]) -> dict[str, Any]:
    by_family = {row["scenario_family_id"]: row for row in confirmation}
    pred_by_family = {row["scenario_family_id"]: row for row in predictions}
    per_act = {}
    for act in ACTS:
        y_true = []
        y_hat = []
        n_amb = 0
        for row in confirmation:
            state = row["act_states"][act]
            if state == "AMBIGUOUS":
                n_amb += 1
                continue
            y_true.append(1 if state == "POSITIVE" else 0)
            y_hat.append(1 if act in set(pred_by_family[row["scenario_family_id"]]["predicted_acts"]) else 0)
        metrics = act_confusion(y_true, y_hat)
        metrics["n_ambiguous_excluded"] = n_amb
        metrics["prediction_coverage"] = sum(y_hat) / len(y_hat) if y_hat else 0.0
        per_act[act] = metrics
    precisions = [per_act[act]["precision"] or 0.0 for act in ACTS]
    recalls = [per_act[act]["recall"] or 0.0 for act in ACTS]
    f1s = [per_act[act]["f1"] or 0.0 for act in ACTS]
    f05s = [per_act[act]["f0_5"] or 0.0 for act in ACTS]
    macro = {
        "precision": sum(precisions) / 7,
        "recall": sum(recalls) / 7,
        "f1": sum(f1s) / 7,
        "f0_5": sum(f05s) / 7,
    }
    tp = sum(per_act[act]["tp"] for act in ACTS)
    fp = sum(per_act[act]["fp"] for act in ACTS)
    fn = sum(per_act[act]["fn"] for act in ACTS)
    tn = sum(per_act[act]["tn"] for act in ACTS)
    micro_p = tp / (tp + fp) if (tp + fp) else 0.0
    micro_r = tp / (tp + fn) if (tp + fn) else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0
    firing_precise = [
        act
        for act in ACTS
        if (per_act[act]["tp"] + per_act[act]["fp"]) > 0 and (per_act[act]["precision"] or 0.0) >= 0.75
    ]
    n = len(confirmation)
    collapse = []
    coverage = {}
    for act in ACTS:
        fired = sum(1 for row in predictions if act in set(row["predicted_acts"]))
        fraction = fired / n
        coverage[act] = fraction
        if fraction >= COLLAPSE_FAMILY_FRACTION:
            collapse.append(act)
    family_rows = []
    useful = []
    useful_acts = set()
    definite_fp = []
    request_ids = []
    exact = 0
    class_counts = {key: 0 for key in ("GENUINE_USEFUL_RECOVERY", "PARTIAL_RECOVERY", "CORRECT_ABSTENTION", "DEFINITE_OVERCLAIM", "MISS")}
    for pred in predictions:
        family_id = pred["scenario_family_id"]
        class_counts[pred["family_class"]] += 1
        if pred["family_class"] == "GENUINE_USEFUL_RECOVERY":
            useful.append(family_id)
            useful_acts.update(pred["expected_acts"])
        if pred["definite_fp_acts"]:
            definite_fp.append(family_id)
        if pred["genuine_request_recovery"]:
            request_ids.append(family_id)
        if set(pred["predicted_acts"]) == set(pred["expected_acts"]):
            exact += 1
        family_rows.append(
            {
                "scenario_family_id": family_id,
                "expected_acts": pred["expected_acts"],
                "predicted_acts": pred["predicted_acts"],
                "probabilities": pred["probabilities"],
                "family_class": pred["family_class"],
                "definite_fp_acts": pred["definite_fp_acts"],
                "genuine_request_recovery": pred["genuine_request_recovery"],
            }
        )
    write_jsonl(FIRST_DIR / "family_classifications.jsonl", family_rows)
    cf23 = pred_by_family["CF23_no_act_retainer_stands"]["predicted_acts"]
    cf24 = pred_by_family["CF24_greeting_only_first_name"]["predicted_acts"]
    evidence = {
        "collapse_acts": collapse,
        "cf23_empty": cf23 == [],
        "cf24_empty": cf24 == [],
        "definite_fp_family_count": len(definite_fp),
        "genuine_useful_recovery_count": len(useful),
        "useful_recovery_acts": sorted(useful_acts, key=ACTS.index),
        "genuine_request_recoveries": len(request_ids),
        "macro_precision": macro["precision"],
        "macro_f0_5": macro["f0_5"],
        "firing_acts_precision_ge_0_75": len(firing_precise),
    }
    status = decide_final_status(evidence)
    request_pos = []
    for family_id, form in REQUEST_POSITIVE_FORMS.items():
        pred = pred_by_family[family_id]
        request_pos.append(
            {
                "scenario_family_id": family_id,
                "form": form,
                "probability": pred["probabilities"]["REQUEST"],
                "threshold": FROZEN_THRESHOLDS["REQUEST"],
                "abs_distance_to_threshold": abs(pred["probabilities"]["REQUEST"] - FROZEN_THRESHOLDS["REQUEST"]),
                "recovered": "REQUEST" in pred["predicted_acts"],
                "genuine_request_recovery": pred["genuine_request_recovery"],
                "predicted_acts": pred["predicted_acts"],
            }
        )
    boundary = []
    for family_id in BOUNDARY_FAMILIES:
        gold = by_family[family_id]
        pred = pred_by_family[family_id]
        boundary.append(
            {
                "scenario_family_id": family_id,
                "expected_acts": gold["expected_acts"],
                "predicted_acts": pred["predicted_acts"],
                "probabilities": pred["probabilities"],
                "family_class": pred["family_class"],
                "forbidden_confusion": pred["definite_fp_acts"],
            }
        )
    multi = []
    for family_id, expected in MULTI_ACT_FAMILIES.items():
        pred = pred_by_family[family_id]
        recovered = [act for act in expected if act in pred["predicted_acts"]]
        multi.append(
            {
                "scenario_family_id": family_id,
                "expected_acts": list(expected),
                "predicted_acts": pred["predicted_acts"],
                "both_recovered": set(expected) <= set(pred["predicted_acts"]),
                "partial": bool(recovered) and set(expected) - set(pred["predicted_acts"]),
                "extra_forbidden": pred["definite_fp_acts"],
                "family_class": pred["family_class"],
                "probabilities": {act: pred["probabilities"][act] for act in list(expected) + pred["definite_fp_acts"]},
            }
        )
    approval = {
        "positive_families": 2,
        "caution": "Do not make high-confidence act-specific superiority claims from 2 positive cases.",
        "development_precision_floor_not_met": True,
        "metrics": per_act["APPROVAL"],
        "cf04": pred_by_family["CF04_approval_issue_redline"],
        "cf05": pred_by_family["CF05_approval_expert_fee_cap"],
        "cf22_process_not_approval": pred_by_family["CF22_process_discussion_not_approval"],
    }
    metrics = {
        "n_families": n,
        "ambiguous_label_count": sum(len(row.get("ambiguous_acts") or []) for row in confirmation),
        "per_act": per_act,
        "macro": macro,
        "micro": {"precision": micro_p, "recall": micro_r, "f1": micro_f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "prediction_coverage_fraction": coverage,
        "collapse_acts": collapse,
        "definite_fp_families": definite_fp,
        "definite_fp_family_count": len(definite_fp),
        "definite_fp_family_fraction": len(definite_fp) / n,
        "genuine_useful_recovery_families": useful,
        "genuine_useful_recovery_count": len(useful),
        "useful_recovery_acts": sorted(useful_acts, key=ACTS.index),
        "family_class_counts": class_counts,
        "exact_match_act_set_accuracy": exact / n,
        "genuine_request_recovery_families": request_ids,
        "genuine_request_recoveries": len(request_ids),
        "request_positive_families": request_pos,
        "hard_controls": {
            "CF23_no_act_retainer_stands": {"expected": [], "predicted": cf23, "pass": cf23 == []},
            "CF24_greeting_only_first_name": {"expected": [], "predicted": cf24, "pass": cf24 == []},
        },
        "diagnostic_only": {
            family_id: {
                "control_type": kind,
                "expected": by_family[family_id]["expected_acts"],
                "predicted": pred_by_family[family_id]["predicted_acts"],
                "family_class": pred_by_family[family_id]["family_class"],
            }
            for family_id, kind in DIAGNOSTIC_ONLY.items()
        },
        "boundary_cases": boundary,
        "multi_act": multi,
        "approval": approval,
        "firing_acts_precision_ge_0_75": firing_precise,
        "final_status": status,
        "C": FROZEN_C,
        "thresholds": dict(FROZEN_THRESHOLDS),
    }
    write_json(FIRST_DIR / "metrics.json", metrics)
    write_json(FIRST_DIR / "family_classifications.json", {"families": family_rows, "counts": class_counts})
    return metrics


def oof_comparison(metrics: dict[str, Any]) -> dict[str, Any]:
    oof = load_jsonl(HERE / "runs" / "development_oof" / "oof_predictions.jsonl")
    development = load_jsonl(DATA_DIR / "development.jsonl")
    predicted: dict[str, list[str]] = {row["scenario_family_id"]: [] for row in development}
    for row in oof:
        if row["C"] != FROZEN_C:
            continue
        family = row["scenario_family_id"]
        threshold = FROZEN_THRESHOLDS[row["act"]]
        if row.get("probability") is not None and float(row["probability"]) >= threshold:
            predicted[family].append(row["act"])
    useful = []
    useful_acts = set()
    fp_families = []
    request = []
    for row in development:
        family = row["scenario_family_id"]
        pred = predicted.get(family, [])
        klass = classify_family(row["expected_acts"], pred, row["forbidden_acts"])
        if klass == "GENUINE_USEFUL_RECOVERY":
            useful.append(family)
            useful_acts.update(row["expected_acts"])
        if set(pred) & set(row["forbidden_acts"]):
            fp_families.append(family)
        if genuine_request_recovery(row["expected_acts"], pred, row["forbidden_acts"]):
            request.append(family)
    return {
        "development_reported": {
            "macro_precision": 0.9286,
            "macro_recall": 0.4649,
            "macro_f0_5": 0.6945,
            "definite_fp_families": "2/66",
            "useful_families": 17,
            "useful_acts": 7,
            "request_tp": "1/9",
        },
        "development_recomputed_at_frozen_C": {
            "genuine_useful_recovery_count": len(useful),
            "useful_recovery_acts": sorted(useful_acts, key=lambda act: ACTS.index(act) if act in ACTS else 99),
            "definite_fp_family_count": len(set(fp_families)),
            "genuine_request_recoveries": request,
        },
        "confirmation": {
            "macro_precision": metrics["macro"]["precision"],
            "macro_recall": metrics["macro"]["recall"],
            "macro_f0_5": metrics["macro"]["f0_5"],
            "definite_fp_family_count": metrics["definite_fp_family_count"],
            "genuine_useful_recovery_count": metrics["genuine_useful_recovery_count"],
            "useful_recovery_acts": metrics["useful_recovery_acts"],
            "genuine_request_recoveries": metrics["genuine_request_recovery_families"],
        },
        "retuned": False,
    }


def text_only_comparator(confirmation: list[dict[str, Any]], status: str) -> dict[str, Any]:
    from submission.src.tone import score_acts

    rows = []
    useful = []
    useful_acts = set()
    fp_families = []
    per_act = {act: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for act in ACTS}
    for row in confirmation:
        predicted = score_acts(row["text"])
        predicted = [act for act in predicted if act in ACTS]
        klass = classify_family(row["expected_acts"], predicted, row["forbidden_acts"])
        if klass == "GENUINE_USEFUL_RECOVERY":
            useful.append(row["scenario_family_id"])
            useful_acts.update(row["expected_acts"])
        if set(predicted) & set(row["forbidden_acts"]):
            fp_families.append(row["scenario_family_id"])
        for act in ACTS:
            truth = act in set(row["expected_acts"])
            hat = act in set(predicted)
            if truth and hat:
                per_act[act]["tp"] += 1
            elif not truth and hat:
                per_act[act]["fp"] += 1
            elif truth and not hat:
                per_act[act]["fn"] += 1
            else:
                per_act[act]["tn"] += 1
        rows.append(
            {
                "scenario_family_id": row["scenario_family_id"],
                "expected_acts": row["expected_acts"],
                "predicted_acts": predicted,
                "family_class": klass,
            }
        )
    payload = {
        "analysis_only": True,
        "not_full_production_pipeline": True,
        "does_not_change_v3_status": True,
        "v3_status_already_fixed": status,
        "adapter": "submission.src.tone.score_acts",
        "same_confirmation_labels": True,
        "per_act": per_act,
        "genuine_useful_recovery_families": useful,
        "useful_recovery_acts": sorted(useful_acts, key=lambda act: ACTS.index(act) if act in ACTS else 99),
        "definite_fp_families": fp_families,
        "families": rows,
    }
    write_json(FIRST_DIR / "text_only_comparator.json", payload)
    return payload


def write_seal(
    *,
    policy_hash: str,
    parity: dict[str, Any],
    encode_report: dict[str, Any],
    metrics: dict[str, Any],
    distances: dict[str, Any],
    comparison: dict[str, Any],
    comparator: dict[str, Any] | None,
    before: dict[str, str],
) -> dict[str, Any]:
    after = snapshot()
    changed = [path for path, digest in before.items() if after.get(path) != digest]
    if changed:
        _stop("frozen artifacts changed after confirmation", changed=changed)
    status = metrics["final_status"]["status"]
    seal = {
        "confirmation_status": "OPENED_AND_SCORED_ONCE",
        "confirmation_accessed": True,
        "confirmation_encoded": True,
        "confirmation_scored": True,
        "first_confirmation_access": True,
        "final_candidate_status_unchanged": "FROZEN_FOR_CONFIRMATION",
        "final_candidate_seal_hash": FINAL_CANDIDATE_SEAL_SHA,
        "development_fit_seal_hash": DEVELOPMENT_FIT_SEAL_SHA,
        "pre_fit_v3_freeze_hash": PRE_FIT_CONFIG_HASH,
        "pre_fit_freeze_file_sha256": PRE_FIT_FREEZE_FILE_SHA,
        "confirmation_data_hash": CONFIRMATION_SHA,
        "development_data_hash": DEVELOPMENT_SHA,
        "historical_qwen_vector_hash": QWEN_VECTORS_SHA,
        "decision_policy_hash": policy_hash,
        "pre_open_parity_hash": sha256_file(HERE / "pre_open_json_sklearn_parity.json"),
        "first_encode_report_hash": sha256_file(FIRST_DIR / "encode_report.json"),
        "confirmation_vector_hash": sha256_file(FIRST_DIR / "encoded_items.jsonl"),
        "seven_frozen_model_hashes": load_json(HERE / "freeze_manifest.final_candidate.json")["model_artifact_hashes"],
        "selected_C": FROZEN_C,
        "thresholds": dict(FROZEN_THRESHOLDS),
        "prediction_hash": sha256_file(FIRST_DIR / "predictions.jsonl"),
        "metrics_hash": sha256_file(FIRST_DIR / "metrics.json"),
        "family_classification_hash": sha256_file(FIRST_DIR / "family_classifications.json"),
        "runtime_provenance": encode_report["runtime"],
        "representation_runtime_differences_vs_historical_qwen": encode_report["historical_dependency_differences"],
        "cache_hits": 0,
        "thresholds_changed_after_confirmation": False,
        "C_changed_after_confirmation": False,
        "models_retrained_after_confirmation": False,
        "labels_changed_after_confirmation": False,
        "parity": {
            "max_abs_probability_difference": parity["max_abs_probability_difference"],
            "mean_abs_probability_difference": parity["mean_abs_probability_difference"],
            "all_frozen_threshold_decisions_match": parity["all_frozen_threshold_decisions_match"],
        },
        "threshold_distance_diagnostics": distances,
        "final_status": status,
        "final_status_detail": metrics["final_status"],
        "oof_to_confirmation_comparison": comparison,
        "text_only_comparator_analysis_only": comparator is not None,
        "production_integration": False,
        "n_heads": 7,
        "n_confirmation_families": N_CONFIRMATION_FAMILIES,
    }
    write_json(SEAL_PATH, seal)
    write_json(FIRST_DIR / "freeze_manifest.confirmation.json", seal)
    return seal


def main() -> None:
    provenance = verify_provenance()
    policy_hash = persist_policy()
    heads = load_json_heads()
    parity = development_parity(heads)
    encoded_bundle = encode_confirmation()
    confirmation = load_jsonl(DATA_DIR / "confirmation.jsonl")
    scored = score_confirmation(encoded_bundle["encoded"], heads, confirmation)
    metrics = evaluate(scored["predictions"], confirmation)
    status = metrics["final_status"]["status"]
    comparison = oof_comparison(metrics)
    write_json(FIRST_DIR / "oof_to_confirmation_comparison.json", comparison)
    comparator = text_only_comparator(confirmation, status)
    seal = write_seal(
        policy_hash=policy_hash,
        parity=parity,
        encode_report=encoded_bundle["report"],
        metrics=metrics,
        distances=scored["threshold_distances"],
        comparison=comparison,
        comparator=comparator,
        before=provenance["before"],
    )
    print(
        json.dumps(
            {
                "confirmation_status": "OPENED_AND_SCORED_ONCE",
                "final_status": status,
                "selected_C": FROZEN_C,
                "thresholds": FROZEN_THRESHOLDS,
                "macro": metrics["macro"],
                "definite_fp_family_count": metrics["definite_fp_family_count"],
                "genuine_useful_recovery_count": metrics["genuine_useful_recovery_count"],
                "seal_sha256": sha256_file(SEAL_PATH),
                "policy_hash": policy_hash,
                "parity_max_abs": parity["max_abs_probability_difference"],
                "cache_hits": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
