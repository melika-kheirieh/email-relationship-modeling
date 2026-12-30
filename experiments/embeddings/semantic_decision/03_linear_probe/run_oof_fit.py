#!/usr/bin/env python3
"""Authorised embedding-v3 DEVELOPMENT OOF logistic-probe fit.

Does not encode, load, or score confirmation. Does not rewrite the pre-fit
freeze_manifest.json. Does not change folds, labels, C grid, or representation.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parents[3]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[3]))

from classifier import (
    act_confusion,
    evaluate_ready_for_confirmation,
    family_level_from_predictions,
    labels_for_act,
    logistic_kwargs,
    predict_acts,
    select_act_threshold,
    select_global_c,
)
from cv import assert_assignment_matches_rows, load_persisted_assignment, oof_splits
from embedding_core import (
    ACTS,
    DATA_DIR,
    FREEZE_MANIFEST_PATH,
    ROOT,
    V2_DIR,
    act_state,
    config_hash,
    load_json,
    load_jsonl,
    load_training_cv_rows,
    refuse_confirmation_for_training,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from policy import (
    C_GRID,
    CONFIRMATION_ENCODE_AUTHORISED,
    CONFIRMATION_STATUS,
    EXPECTED_DIMENSION,
    HARD_EMPTY_PREDICTION_CONTROLS,
    LOGISTIC_MAX_ITER,
    MODEL_ID,
    MODEL_REVISION,
    QWEN_INSTRUCTION,
    SELECTION_MODE_FALLBACK,
    SELECTION_MODE_INCONCLUSIVE,
    SELECTION_MODE_PREFERRED,
    STATUS_STOP_V3,
    THRESHOLD_GRID,
    TOKENIZER_REVISION,
    is_never_fire_operating_point,
)
from representation import format_qwen_input

PRE_FIT_CONFIG_HASH = "91e133a6178ad5dcf7be3bb975227bccfb117f471a1240d535166bf54c08a33c"
PRE_FIT_FREEZE_FILE_SHA = "3b4f04e4357357ba7c0ccd61319b99220a40d7f619335c695bbffd0c763150ea"
PRE_FIT_DEVELOPMENT_SHA = "79287390cc23fbfeef3fe4e66e121ea429d8d93fbc323844da55ea5acc8dfc2d"
PRE_FIT_FOLDS_SHA = "9bca48792948193381323cfa05f830115fe6538cfed14017cee01cb6e25c96c2"
PRE_FIT_CONFIRMATION_SHA = "f316f96c8a7e49b1339e2cdfdbe914562da75e17daaf20ab938ae70f79131457"
L2_NORM_TOLERANCE = 0.01

OUT = HERE / "runs" / "development_oof"
V2_QWEN_FIT_REPORT = (
    V2_DIR / "runs" / "post_redesign" / "fit_dev" / "encode" / "qwen3_06b" / "encode_report.json"
)
V2_QWEN_SCREEN_REPORT = (
    V2_DIR / "runs" / "post_redesign" / "model_screen" / "encode" / "qwen3_06b" / "encode_report.json"
)
V2_QWEN_SCREEN_CLF = (
    V2_DIR / "runs" / "post_redesign" / "model_screen" / "classifier" / "qwen3_06b" / "classifier_report.json"
)


def _native(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if hasattr(value, "item") and callable(value.item):
        try:
            return _native(value.item())
        except Exception:
            pass
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    return value


def verify_pre_fit_provenance() -> dict[str, Any]:
    freeze = load_json(FREEZE_MANIFEST_PATH)
    live = config_hash()
    got = {
        "config_hash_live": live,
        "config_hash_manifest": freeze.get("config_hash"),
        "freeze_file": sha256_file(FREEZE_MANIFEST_PATH),
        "development": sha256_file(DATA_DIR / "development.jsonl"),
        "folds": sha256_file(DATA_DIR / "folds.json"),
        "confirmation": sha256_file(DATA_DIR / "confirmation.jsonl"),
        "historical_qwen_vectors": sha256_file(DATA_DIR / "historical_qwen_development_vectors.jsonl"),
    }
    mismatches = []
    if live != PRE_FIT_CONFIG_HASH:
        mismatches.append("live config hash")
    if freeze.get("config_hash") != PRE_FIT_CONFIG_HASH:
        mismatches.append("manifest config hash")
    if got["freeze_file"] != PRE_FIT_FREEZE_FILE_SHA:
        mismatches.append("freeze file SHA")
    if got["development"] != PRE_FIT_DEVELOPMENT_SHA:
        mismatches.append("development SHA")
    if got["folds"] != PRE_FIT_FOLDS_SHA:
        mismatches.append("folds SHA")
    if got["confirmation"] != PRE_FIT_CONFIRMATION_SHA:
        mismatches.append("confirmation SHA")
    if freeze.get("confirmation_status") != CONFIRMATION_STATUS:
        mismatches.append("confirmation_status")
    if freeze.get("confirmation_encode_authorised") is not False:
        mismatches.append("confirmation_encode_authorised")
    if CONFIRMATION_ENCODE_AUTHORISED:
        mismatches.append("policy confirmation_encode_authorised")
    if mismatches:
        raise SystemExit(
            json.dumps({"status": "STOP", "reason": "pre-fit provenance mismatch", "mismatches": mismatches, "got": got}, indent=2)
        )
    return {"freeze": freeze, "hashes": got}


def verify_historical_vectors(development: list[dict[str, Any]]) -> dict[str, Any]:
    vectors = load_jsonl(DATA_DIR / "historical_qwen_development_vectors.jsonl")
    if len(vectors) != 66:
        raise SystemExit("STOP: expected 66 historical development vectors")
    by_id = {item["example_id"]: item for item in vectors}
    missing = [row["example_id"] for row in development if row["example_id"] not in by_id]
    if missing:
        raise SystemExit(f"STOP: missing historical vectors for {missing[:5]}")

    reports = {
        "fit_dev": load_json(V2_QWEN_FIT_REPORT) if V2_QWEN_FIT_REPORT.is_file() else None,
        "model_screen": load_json(V2_QWEN_SCREEN_REPORT) if V2_QWEN_SCREEN_REPORT.is_file() else None,
    }
    if reports["fit_dev"] is None or reports["model_screen"] is None:
        raise SystemExit("STOP: missing v2 Qwen encode reports; left-padding provenance cannot be proven")

    failures = []
    norms = []
    for row in development:
        item = by_id[row["example_id"]]
        if item.get("text") != row["text"]:
            failures.append(f"{row['example_id']} text mismatch vs development")
        source_sha = sha256_text(str(row["text"]))
        formatted = format_qwen_input(str(row["text"]))
        formatted_sha = sha256_text(formatted)
        if item.get("formatted_text") != formatted:
            failures.append(f"{row['example_id']} formatted_text mismatch")
        # v2 stored text_sha256 as SHA of formatted Instruct/Query text.
        if item.get("text_sha256") != formatted_sha:
            failures.append(f"{row['example_id']} formatted-text SHA mismatch")
        if "Instruct: " + QWEN_INSTRUCTION + "\nQuery:" not in formatted:
            failures.append(f"{row['example_id']} instruction mismatch")
        if item.get("model_id") != MODEL_ID:
            failures.append(f"{row['example_id']} model_id")
        if item.get("model_revision") != MODEL_REVISION:
            failures.append(f"{row['example_id']} model_revision")
        if item.get("tokenizer_revision") != TOKENIZER_REVISION:
            failures.append(f"{row['example_id']} tokenizer_revision")
        if item.get("pooling_strategy") != "last_token":
            failures.append(f"{row['example_id']} pooling")
        if item.get("normalization_strategy") != "l2":
            failures.append(f"{row['example_id']} normalization")
        if int(item.get("embedding_dimensionality") or 0) != EXPECTED_DIMENSION:
            failures.append(f"{row['example_id']} dimensionality")
        vector = item.get("vector") or []
        if len(vector) != EXPECTED_DIMENSION:
            failures.append(f"{row['example_id']} vector length")
        norm = math.sqrt(sum(float(x) * float(x) for x in vector))
        norms.append(norm)
        if abs(norm - 1.0) > L2_NORM_TOLERANCE:
            failures.append(f"{row['example_id']} L2 {norm}")
        source = item.get("historical_encode_source")
        report = reports.get(source)
        if not report:
            failures.append(f"{row['example_id']} missing encode report for {source}")
        else:
            if report.get("tokenizer_padding_side") != "left":
                failures.append(f"{source} padding is not left")
            if report.get("instruction") != QWEN_INSTRUCTION:
                failures.append(f"{source} instruction mismatch")
            if report.get("model_revision") != MODEL_REVISION:
                failures.append(f"{source} encode revision mismatch")
            if report.get("pooling_strategy") != "last_token":
                failures.append(f"{source} pooling mismatch")
            if report.get("normalization_strategy") != "l2":
                failures.append(f"{source} norm mismatch")
        item["formatted_text_sha256"] = formatted_sha
        item["source_text_sha256"] = source_sha
    if failures:
        raise SystemExit(json.dumps({"status": "STOP", "reason": "vector provenance", "failures": failures[:20]}, indent=2))
    return {
        "n": len(vectors),
        "l2_min": min(norms),
        "l2_max": max(norms),
        "l2_mean": sum(norms) / len(norms),
        "padding": "left",
        "encode_reports": {
            "fit_dev": sha256_file(V2_QWEN_FIT_REPORT),
            "model_screen": sha256_file(V2_QWEN_SCREEN_REPORT),
        },
        "by_id": by_id,
    }


def fold_support_table(development: list[dict[str, Any]], assignment: dict[str, int]) -> dict[str, Any]:
    table: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    unfit = []
    for held, train, val in oof_splits(development, assignment):
        fold_key = str(held)
        table[fold_key] = {"train": {}, "validation": {}}
        for split_name, rows in (("train", train), ("validation", val)):
            for act in ACTS:
                counts = {"POSITIVE": 0, "NEGATIVE": 0, "AMBIGUOUS": 0}
                for row in rows:
                    counts[act_state(row, act)] += 1
                table[fold_key][split_name][act] = counts
                if split_name == "train" and (counts["POSITIVE"] < 1 or counts["NEGATIVE"] < 1):
                    unfit.append({"fold": held, "act": act, "counts": counts})
    return {"by_fold": table, "unfit": unfit, "can_train": not unfit}


def _positive_class_proba(estimator, matrix):
    classes = list(estimator.classes_)
    if 1 not in classes:
        raise ValueError("positive class missing from fitted head")
    index = classes.index(1)
    return estimator.predict_proba(matrix)[:, index]


def fit_oof(development: list[dict[str, Any]], vectors_by_id: dict[str, dict[str, Any]], assignment: dict[str, int]) -> dict[str, Any]:
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    refuse_confirmation_for_training(development)
    scores: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    for C in C_GRID:
        for held, train, val in oof_splits(development, assignment):
            for act in ACTS:
                labelled = labels_for_act(train, act)
                y_train = [y for _, y in labelled]
                X_train = np.asarray(
                    [vectors_by_id[train[index]["example_id"]]["vector"] for index, _ in labelled],
                    dtype=np.float64,
                )
                kwargs = logistic_kwargs(C)
                estimator = LogisticRegression(**kwargs)
                caught: list[str] = []
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter("always", ConvergenceWarning)
                    estimator.fit(X_train, y_train)
                    caught = [str(item.message) for item in recorded if issubclass(item.category, ConvergenceWarning)]
                n_iter = estimator.n_iter_
                if hasattr(n_iter, "tolist"):
                    n_iter_value = n_iter.tolist()
                    n_iter_max = int(max(n_iter.tolist())) if len(n_iter) else None
                else:
                    n_iter_value = int(n_iter)
                    n_iter_max = int(n_iter)
                coef_norm = float(np.linalg.norm(estimator.coef_))
                intercept = float(estimator.intercept_.ravel()[0])
                X_val = np.asarray(
                    [vectors_by_id[row["example_id"]]["vector"] for row in val],
                    dtype=np.float64,
                )
                proba = _positive_class_proba(estimator, X_val)
                finite = bool(np.isfinite(proba).all())
                audit.append(
                    {
                        "C": C,
                        "fold": held,
                        "act": act,
                        "n_iter": _native(n_iter_value),
                        "n_iter_max": n_iter_max,
                        "converged": n_iter_max is not None and n_iter_max < LOGISTIC_MAX_ITER and not caught,
                        "hit_max_iter": n_iter_max == LOGISTIC_MAX_ITER,
                        "convergence_warnings": caught,
                        "train_positive": int(sum(y_train)),
                        "train_negative": int(len(y_train) - sum(y_train)),
                        "coefficient_norm": coef_norm,
                        "intercept": intercept,
                        "finite_predictions": finite,
                        "val_rows": len(val),
                    }
                )
                for row, score in zip(val, proba, strict=True):
                    state = act_state(row, act)
                    scores.append(
                        {
                            "example_id": row["example_id"],
                            "scenario_family_id": row["scenario_family_id"],
                            "act": act,
                            "fold": held,
                            "C": C,
                            "gold_state": state,
                            "probability": float(score) if math.isfinite(float(score)) else None,
                            "excluded_from_threshold_metrics": state == "AMBIGUOUS",
                            "train_positive": int(sum(y_train)),
                            "train_negative": int(len(y_train) - sum(y_train)),
                        }
                    )
    return {"scores": scores, "audit": audit}


def _scores_for(scores: list[dict[str, Any]], C: float, act: str, *, include_ambiguous: bool) -> list[dict[str, Any]]:
    selected = [row for row in scores if row["C"] == C and row["act"] == act]
    if include_ambiguous:
        return selected
    return [row for row in selected if not row["excluded_from_threshold_metrics"]]


def evaluate_c(development: list[dict[str, Any]], scores: list[dict[str, Any]], C: float) -> dict[str, Any]:
    by_id = {row["example_id"]: row for row in development}
    per_act = {}
    surfaces = {}
    thresholds = {}
    predicted_by_id: dict[str, list[str]] = {row["example_id"]: [] for row in development}
    score_map: dict[str, dict[str, float]] = {row["example_id"]: {} for row in development}
    for act in ACTS:
        labelled = _scores_for(scores, C, act, include_ambiguous=False)
        y_true = [1 if row["gold_state"] == "POSITIVE" else 0 for row in labelled]
        y_scores = [float(row["probability"]) for row in labelled]
        selection = select_act_threshold(y_true, y_scores)
        selected = selection["selected"]
        thresholds[act] = selected
        grid_rows = []
        n_all = len(development)
        for grid_row in selection["grid"]:
            predicted_count = grid_row["tp"] + grid_row["fp"]
            grid_rows.append(
                {
                    **grid_row,
                    "prediction_coverage_scored": (predicted_count / len(labelled)) if labelled else 0.0,
                    "prediction_coverage_families": None,
                }
            )
        surfaces[act] = grid_rows
        threshold = selected.get("threshold")
        all_act_scores = _scores_for(scores, C, act, include_ambiguous=True)
        fired_families = 0
        ambiguous_fired = []
        for row in all_act_scores:
            score_map[row["example_id"]][act] = row["probability"]
            fires = threshold is not None and row["probability"] is not None and row["probability"] >= float(threshold)
            if fires:
                fired_families += 1
                if row["gold_state"] == "AMBIGUOUS":
                    ambiguous_fired.append(row["scenario_family_id"])
        for grid_row in surfaces[act]:
            cut = grid_row["threshold"]
            fired = sum(
                1
                for row in all_act_scores
                if row["probability"] is not None and row["probability"] >= cut
            )
            grid_row["prediction_coverage_families"] = fired / n_all if n_all else 0.0
        metrics = {k: selected.get(k) for k in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "f0_5", "support")}
        metrics.update(
            {
                "threshold": threshold,
                "selection_mode": selected.get("selection_mode"),
                "status": selected.get("status"),
                "precision_floor_not_met": bool(selected.get("precision_floor_not_met")),
                "non_degenerate": bool(selected.get("non_degenerate")),
                "prediction_coverage_fraction": fired_families / n_all if n_all else 0.0,
                "ambiguous_fired_families": ambiguous_fired,
                "n_scored": len(labelled),
                "n_ambiguous": sum(1 for row in all_act_scores if row["gold_state"] == "AMBIGUOUS"),
            }
        )
        per_act[act] = metrics
    for row in development:
        predicted_by_id[row["example_id"]] = predict_acts(score_map[row["example_id"]], {act: per_act[act]["threshold"] for act in ACTS})
    family = family_level_from_predictions(development, predicted_by_id)
    macro_precision = sum((per_act[act]["precision"] or 0.0) for act in ACTS) / len(ACTS)
    macro_recall = sum((per_act[act]["recall"] or 0.0) for act in ACTS) / len(ACTS)
    macro_f1 = sum((per_act[act]["f1"] or 0.0) for act in ACTS) / len(ACTS)
    macro_f0_5 = sum((per_act[act]["f0_5"] or 0.0) for act in ACTS) / len(ACTS)
    request_ids = [
        row["scenario_family_id"]
        for row in development
        if "REQUEST" in set(row.get("expected_acts") or [])
        and "REQUEST" in set(predicted_by_id[row["example_id"]])
        and not (set(predicted_by_id[row["example_id"]]) & set(row.get("forbidden_acts") or []))
    ]
    useful_by_act = defaultdict(list)
    for row in development:
        if row["scenario_family_id"] in set(family["useful_recovery_families"]):
            for act in row.get("expected_acts") or []:
                useful_by_act[act].append(row["scenario_family_id"])
    ms_results = {}
    for family_id, kind in HARD_EMPTY_PREDICTION_CONTROLS.items():
        matches = [row for row in development if row["scenario_family_id"] == family_id]
        if not matches:
            continue
        predicted = predicted_by_id[matches[0]["example_id"]]
        ms_results[family_id] = {"kind": kind, "predicted_acts": predicted, "empty": not predicted}
    return {
        "C": C,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "macro_f0_5": macro_f0_5,
        "definite_fp_family_count": family["definite_fp_family_count"],
        "definite_fp_family_fraction": family["definite_fp_family_fraction"],
        "definite_fp_denominator": family["independent_families"],
        "definite_fp_families": family["definite_fp_families"],
        "useful_recovery_families": family["useful_recovery_families"],
        "useful_recovery_count": family["useful_recovery_count"],
        "useful_recovery_acts": family["useful_recovery_acts"],
        "useful_recovery_by_act": dict(useful_by_act),
        "acts_with_nonzero_useful_recovery": len(family["useful_recovery_acts"]),
        "collapse_acts": family["collapse_acts"],
        "prediction_coverage_fraction": family["prediction_coverage_fraction"],
        "request_genuine_recoveries": family["request_genuine_recoveries"],
        "request_genuine_family_ids": request_ids,
        "per_act": per_act,
        "thresholds": thresholds,
        "surfaces": surfaces,
        "predicted_by_id": predicted_by_id,
        "hard_controls": ms_results,
        "family_metrics": family,
    }


def report_mode(selected: dict[str, Any]) -> str:
    mode = selected.get("selection_mode")
    if mode == SELECTION_MODE_PREFERRED:
        return "PREFERRED_PRECISION_FLOOR"
    if mode == SELECTION_MODE_FALLBACK or selected.get("precision_floor_not_met"):
        return "PRECISION_FLOOR_NOT_MET"
    if mode == SELECTION_MODE_INCONCLUSIVE or selected.get("status") == "THRESHOLD_INCONCLUSIVE":
        return "THRESHOLD_INCONCLUSIVE"
    return str(mode)


def apply_ready(summary: dict[str, Any], development: list[dict[str, Any]]) -> dict[str, Any]:
    request_status = summary["per_act"]["REQUEST"].get("status") or "THRESHOLD_INCONCLUSIVE"
    ready = evaluate_ready_for_confirmation(
        family_metrics=summary["family_metrics"],
        per_act=summary["per_act"],
        predicted_by_id=summary["predicted_by_id"],
        development_rows=development,
        request_threshold_status=request_status,
    )
    extra = []
    for act in ACTS:
        selected = summary["thresholds"][act]
        if is_never_fire_operating_point(selected) and selected.get("threshold") is not None:
            extra.append(f"never_fire_threshold_selected:{act}")
    if extra:
        ready = {
            **ready,
            "status": STATUS_STOP_V3,
            "failures": list(ready.get("failures") or []) + extra,
        }
    return ready


def maybe_comparators(development: list[dict[str, Any]], frozen_status: str) -> dict[str, Any]:
    payload = {
        "tunes_v3": False,
        "computed_after_selected_C_frozen": True,
        "not_equivalent_to_full_production": True,
        "A": {"status": "skipped", "reason": "v2 Qwen prototype-margin report not found"},
        "B": {"status": "skipped"},
    }
    if V2_QWEN_SCREEN_CLF.is_file():
        report = load_json(V2_QWEN_SCREEN_CLF)
        payload["A"] = {
            "status": "historical_reference_only",
            "id": "v2_qwen_prototype_margin_historical",
            "tunes_v3": False,
            "source": str(V2_QWEN_SCREEN_CLF.relative_to(ROOT)),
            "candidate_status": report.get("status"),
            "applied_threshold": report.get("applied_threshold"),
            "family_metrics": report.get("family_metrics") or report.get("english_root") or {},
            "note": (
                "v2 model_screen Qwen prototype-margin first screen. Opened historical "
                "evidence, not a v3 holdout. Not used to select C or thresholds."
            ),
        }
    try:
        from submission.src.tone import score_acts
    except Exception as exc:
        payload["B"] = {"status": "skipped", "reason": f"could not import score_acts: {exc}"}
        payload["frozen_status_unchanged"] = frozen_status
        return payload
    per_act = {act: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for act in ACTS}
    predicted_by_id = {}
    for row in development:
        predicted = score_acts(row["text"])
        predicted_by_id[row["example_id"]] = predicted
        pred_set = set(predicted)
        for act in ACTS:
            state = act_state(row, act)
            if state == "AMBIGUOUS":
                continue
            truth = state == "POSITIVE"
            hat = act in pred_set
            if truth and hat:
                per_act[act]["tp"] += 1
            elif (not truth) and hat:
                per_act[act]["fp"] += 1
            elif truth and (not hat):
                per_act[act]["fn"] += 1
            else:
                per_act[act]["tn"] += 1
    family = family_level_from_predictions(development, predicted_by_id)
    payload["B"] = {
        "status": "computed_on_authored_text_only",
        "id": "deterministic_score_acts_text_only",
        "tunes_v3": False,
        "not_equivalent_to_full_production": True,
        "per_act": per_act,
        "useful_recovery_count": family["useful_recovery_count"],
        "useful_recovery_acts": family["useful_recovery_acts"],
        "definite_fp_family_count": family["definite_fp_family_count"],
        "request_genuine_recoveries": family["request_genuine_recoveries"],
        "note": "Body text only; no headers, identity, or thread context.",
    }
    payload["frozen_status_unchanged"] = frozen_status
    return payload


def main() -> None:
    provenance = verify_pre_fit_provenance()
    development = load_training_cv_rows()
    if any(row.get("data_role") == "confirmation" or row.get("v3_split") == "confirmation" for row in development):
        raise SystemExit("STOP: confirmation leaked into training loader")
    folds_payload = load_json(DATA_DIR / "folds.json")
    assignment = load_persisted_assignment(DATA_DIR / "folds.json")
    assert_assignment_matches_rows(development, assignment)
    vector_report = verify_historical_vectors(development)
    support = fold_support_table(development, assignment)
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "fold_support.json", {k: v for k, v in support.items() if k != "can_train"} | {"can_train": support["can_train"]})
    if not support["can_train"]:
        raise SystemExit(
            json.dumps({"status": "STOP", "reason": "fold cannot train a binary logistic head", "unfit": support["unfit"]}, indent=2)
        )

    fitted = fit_oof(development, vector_report["by_id"], assignment)
    write_jsonl(OUT / "oof_predictions.jsonl", fitted["scores"])
    write_json(OUT / "convergence_audit.json", {"rows": fitted["audit"]})

    summaries = {}
    ranking_rows = []
    for C in C_GRID:
        summary = evaluate_c(development, fitted["scores"], C)
        summaries[str(C)] = summary
        ranking_rows.append(
            {
                "C": C,
                "macro_f0_5": summary["macro_f0_5"],
                "macro_precision": summary["macro_precision"],
                "macro_recall": summary["macro_recall"],
                "macro_f1": summary["macro_f1"],
                "definite_fp_family_count": summary["definite_fp_family_count"],
                "acts_with_nonzero_useful_recovery": summary["acts_with_nonzero_useful_recovery"],
            }
        )
    chosen = select_global_c(ranking_rows)
    selected_C = chosen["selected_C"]
    winner = summaries[str(selected_C)]
    ready = apply_ready(winner, development)
    # Comparators only after C/status are frozen.
    comparators = maybe_comparators(development, ready["status"])

    assignment_hash = sha256_file(DATA_DIR / "folds.json")
    development_hash = sha256_file(DATA_DIR / "development.jsonl")
    threshold_grid_hash = sha256_text(json.dumps(list(THRESHOLD_GRID), separators=(",", ":")))
    threshold_artifact = {
        "C": selected_C,
        "threshold_grid": list(THRESHOLD_GRID),
        "threshold_grid_hash": threshold_grid_hash,
        "fold_assignment_hash": assignment_hash,
        "development_hash": development_hash,
        "confirmation_accessed": False,
        "acts": {},
    }
    for act in ACTS:
        selected = winner["thresholds"][act]
        stats = winner["per_act"][act]
        threshold_artifact["acts"][act] = {
            "threshold": selected.get("threshold"),
            "selection_mode": report_mode(selected),
            "frozen_selection_mode": selected.get("selection_mode"),
            "status": selected.get("status"),
            "precision_floor_not_met": bool(selected.get("precision_floor_not_met")),
            "precision": stats.get("precision"),
            "recall": stats.get("recall"),
            "f1": stats.get("f1"),
            "f0_5": stats.get("f0_5"),
            "tp": stats.get("tp"),
            "fp": stats.get("fp"),
            "fn": stats.get("fn"),
            "tn": stats.get("tn"),
            "positive_support": stats.get("support"),
            "negative_support": (stats.get("tn") or 0) + (stats.get("fp") or 0),
            "n_scored": stats.get("n_scored"),
            "n_ambiguous_excluded": stats.get("n_ambiguous"),
            "C": selected_C,
            "threshold_grid_hash": threshold_grid_hash,
            "fold_assignment_hash": assignment_hash,
            "development_hash": development_hash,
        }

    import sklearn

    c_artifact = {
        "selected_C": selected_C,
        "one_global_c": True,
        "selection_primary": "macro_f0_5",
        "tiebreak": [
            "higher_macro_precision",
            "fewer_definite_fp_families",
            "more_acts_with_nonzero_useful_recovery",
            "higher_macro_recall",
            "stronger_regularization_smaller_c",
        ],
        "reason": (
            f"highest macro F0.5 among {list(C_GRID)}; frozen tie-break used if tied. "
            f"selected_C={selected_C}, macro_f0_5={winner['macro_f0_5']}"
        ),
        "ranking": chosen["ranking"],
        "summaries": {
            key: {
                "C": value["C"],
                "macro_precision": value["macro_precision"],
                "macro_recall": value["macro_recall"],
                "macro_f1": value["macro_f1"],
                "macro_f0_5": value["macro_f0_5"],
                "definite_fp_family_count": value["definite_fp_family_count"],
                "definite_fp_family_fraction": value["definite_fp_family_fraction"],
                "definite_fp_denominator": value["definite_fp_denominator"],
                "definite_fp_families": value["definite_fp_families"],
                "useful_recovery_families": value["useful_recovery_families"],
                "useful_recovery_acts": value["useful_recovery_acts"],
                "useful_recovery_count": value["useful_recovery_count"],
                "collapse_acts": value["collapse_acts"],
                "request_genuine_recoveries": value["request_genuine_recoveries"],
                "request_genuine_family_ids": value["request_genuine_family_ids"],
                "prediction_coverage_fraction": value["prediction_coverage_fraction"],
                "per_act": value["per_act"],
                "hard_controls": value["hard_controls"],
            }
            for key, value in summaries.items()
        },
        "pre_fit_config_hash": PRE_FIT_CONFIG_HASH,
        "confirmation_accessed": False,
        "confirmation_status": CONFIRMATION_STATUS,
    }
    write_json(OUT / "selected_C.json", c_artifact)
    write_json(HERE / "selected_C.json", c_artifact)
    write_json(OUT / "thresholds.json", threshold_artifact)
    write_json(HERE / "thresholds.json", threshold_artifact)
    write_json(OUT / "threshold_surfaces.json", {key: value["surfaces"] for key, value in summaries.items()})
    write_json(OUT / "ready_for_confirmation.json", ready)
    write_json(HERE / "ready_for_confirmation.json", ready)
    write_json(OUT / "comparators.json", comparators)

    request_folds = {}
    for family_id in winner["request_genuine_family_ids"]:
        request_folds[family_id] = assignment[family_id]
    oof_hash = sha256_file(OUT / "oof_predictions.jsonl")
    seal = {
        "protocol": "V3_DEVELOPMENT_OOF_FIT",
        "pre_fit_config_hash": PRE_FIT_CONFIG_HASH,
        "pre_fit_freeze_file_sha256": PRE_FIT_FREEZE_FILE_SHA,
        "development_data_hash": development_hash,
        "folds_hash": assignment_hash,
        "historical_qwen_vectors_hash": provenance["hashes"]["historical_qwen_vectors"],
        "historical_qwen_provenance": {
            "status": "HISTORICAL DEVELOPMENT REPRESENTATIONS",
            "l2_min": vector_report["l2_min"],
            "l2_max": vector_report["l2_max"],
            "encode_reports": vector_report["encode_reports"],
            "padding": "left",
        },
        "sklearn_version": sklearn.__version__,
        "numpy_version": __import__("numpy").__version__,
        "python_version": sys.version.split()[0],
        "logistic": {
            "penalty": "l2",
            "solver": "lbfgs",
            "class_weight": "balanced",
            "max_iter": 2000,
            "random_state": 0,
            "standardize_embeddings": False,
        },
        "c_grid": list(C_GRID),
        "selected_C": selected_C,
        "thresholds": threshold_artifact["acts"],
        "oof_predictions_sha256": oof_hash,
        "selected_C_sha256": sha256_file(HERE / "selected_C.json"),
        "thresholds_sha256": sha256_file(HERE / "thresholds.json"),
        "ready_sha256": sha256_file(HERE / "ready_for_confirmation.json"),
        "convergence_audit_sha256": sha256_file(OUT / "convergence_audit.json"),
        "status": ready["status"],
        "ready_failures": ready.get("failures"),
        "confirmation_sha256_file_integrity_only": PRE_FIT_CONFIRMATION_SHA,
        "confirmation_status": CONFIRMATION_STATUS,
        "confirmation_accessed": False,
        "confirmation_encoded": False,
        "confirmation_scored": False,
        "development_oof_fit_authorised_by_task": True,
        "no_qwen_confirmation_embeddings_exist": True,
        "request_genuine_family_ids": winner["request_genuine_family_ids"],
        "request_recovery_folds": request_folds,
        "definite_fp_family_count": winner["definite_fp_family_count"],
        "definite_fp_denominator": winner["definite_fp_denominator"],
        "definite_fp_family_fraction": winner["definite_fp_family_fraction"],
        "macro": {
            "precision": winner["macro_precision"],
            "recall": winner["macro_recall"],
            "f1": winner["macro_f1"],
            "f0_5": winner["macro_f0_5"],
        },
        "comparators_tune_v3": False,
    }
    write_json(HERE / "freeze_manifest.development_fit.json", seal)
    write_json(OUT / "freeze_manifest.development_fit.json", seal)
    print(
        json.dumps(
            {
                "status": ready["status"],
                "selected_C": selected_C,
                "macro_f0_5": winner["macro_f0_5"],
                "definite_fp_family_count": winner["definite_fp_family_count"],
                "definite_fp_family_fraction": winner["definite_fp_family_fraction"],
                "useful_recovery_families": winner["useful_recovery_families"],
                "useful_recovery_acts": winner["useful_recovery_acts"],
                "request_genuine_family_ids": winner["request_genuine_family_ids"],
                "confirmation_status": CONFIRMATION_STATUS,
                "confirmation_accessed": False,
                "seal_sha256": sha256_file(HERE / "freeze_manifest.development_fit.json"),
                "failures": ready.get("failures"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
