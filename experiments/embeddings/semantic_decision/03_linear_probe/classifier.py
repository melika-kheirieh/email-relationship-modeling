"""Seven independent one-vs-rest L2 logistic heads for embedding-v3.

Fitting requires scikit-learn and is gated by DEVELOPMENT_FIT_AUTHORISED.
Threshold/C selection and READY_FOR_CONFIRMATION scoring are stdlib and
operate on supplied OOF scores so ordinary tests never train a model.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

try:  # pragma: no cover
    from .embedding_core import ACTS, act_state, refuse_confirmation_for_training, require_development_fit_authorised
    from .policy import (
        C_GRID,
        COLLAPSE_FAMILY_FRACTION,
        HARD_EMPTY_PREDICTION_CONTROLS,
        LOGISTIC_CLASS_WEIGHT,
        LOGISTIC_MAX_ITER,
        LOGISTIC_PENALTY,
        LOGISTIC_RANDOM_STATE,
        LOGISTIC_SOLVER,
        MAX_DEFINITE_FP_FAMILIES_FOR_READY,
        MAX_DEFINITE_FP_FAMILY_FRACTION_FOR_READY,
        MIN_ACTS_PRECISION_GE_0_50_FOR_READY,
        MIN_ACTS_WITH_TP_AND_TN_FOR_READY,
        MIN_REQUEST_GENUINE_OOF_RECOVERIES_FOR_READY,
        MIN_USEFUL_RECOVERY_ACTS_FOR_READY,
        MIN_USEFUL_RECOVERY_FAMILIES_FOR_READY,
        PREFERRED_PRECISION_FLOOR,
        SCREENING_FALLBACK_BETA,
        SELECTION_MODE_FALLBACK,
        SELECTION_MODE_INCONCLUSIVE,
        SELECTION_MODE_PREFERRED,
        STANDARDIZE_EMBEDDINGS,
        STATUS_READY_FOR_CONFIRMATION,
        STATUS_STOP_V3,
        THRESHOLD_GRID,
        fbeta_score,
        is_non_degenerate_act_threshold,
    )
except ImportError:  # pragma: no cover
    from embedding_core import ACTS, act_state, refuse_confirmation_for_training, require_development_fit_authorised
    from policy import (
        C_GRID,
        COLLAPSE_FAMILY_FRACTION,
        HARD_EMPTY_PREDICTION_CONTROLS,
        LOGISTIC_CLASS_WEIGHT,
        LOGISTIC_MAX_ITER,
        LOGISTIC_PENALTY,
        LOGISTIC_RANDOM_STATE,
        LOGISTIC_SOLVER,
        MAX_DEFINITE_FP_FAMILIES_FOR_READY,
        MAX_DEFINITE_FP_FAMILY_FRACTION_FOR_READY,
        MIN_ACTS_PRECISION_GE_0_50_FOR_READY,
        MIN_ACTS_WITH_TP_AND_TN_FOR_READY,
        MIN_REQUEST_GENUINE_OOF_RECOVERIES_FOR_READY,
        MIN_USEFUL_RECOVERY_ACTS_FOR_READY,
        MIN_USEFUL_RECOVERY_FAMILIES_FOR_READY,
        PREFERRED_PRECISION_FLOOR,
        SCREENING_FALLBACK_BETA,
        SELECTION_MODE_FALLBACK,
        SELECTION_MODE_INCONCLUSIVE,
        SELECTION_MODE_PREFERRED,
        STANDARDIZE_EMBEDDINGS,
        STATUS_READY_FOR_CONFIRMATION,
        STATUS_STOP_V3,
        THRESHOLD_GRID,
        fbeta_score,
        is_non_degenerate_act_threshold,
    )


def logistic_kwargs(C: float) -> dict[str, Any]:
    if C not in C_GRID:
        raise ValueError(f"C={C} is outside the frozen grid {C_GRID}")
    if STANDARDIZE_EMBEDDINGS:
        raise ValueError("standardizing L2 embeddings is not authorised")
    return {
        "penalty": LOGISTIC_PENALTY,
        "C": C,
        "solver": LOGISTIC_SOLVER,
        "class_weight": LOGISTIC_CLASS_WEIGHT,
        "max_iter": LOGISTIC_MAX_ITER,
        "random_state": LOGISTIC_RANDOM_STATE,
    }


def make_logistic_estimator(C: float):
    require_development_fit_authorised()
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("scikit-learn is required to fit v3 logistic heads") from exc
    return LogisticRegression(**logistic_kwargs(C))


def labels_for_act(rows: Sequence[Mapping[str, Any]], act: str) -> list[tuple[int, int]]:
    """Return (row_index, y) pairs; AMBIGUOUS rows are omitted."""
    refuse_confirmation_for_training(rows)
    labelled = []
    for index, row in enumerate(rows):
        state = act_state(row, act)
        if state == "AMBIGUOUS":
            continue
        if state == "POSITIVE":
            labelled.append((index, 1))
        elif state == "NEGATIVE":
            labelled.append((index, 0))
        else:
            raise ValueError(f"unsupported act state {state}")
    return labelled


def independent_head_acts() -> tuple[str, ...]:
    return tuple(ACTS)


def make_independent_estimators(C: float) -> dict[str, object]:
    """Seven separate estimators. Not a joint/argmax model. Fit-gated."""
    return {act: make_logistic_estimator(C) for act in ACTS}


def predict_acts(scores: Mapping[str, float], thresholds: Mapping[str, float | None]) -> list[str]:
    predicted = []
    for act in ACTS:
        threshold = thresholds.get(act)
        if threshold is None:
            continue
        if float(scores[act]) >= float(threshold):
            predicted.append(act)
    return predicted


def act_confusion(y_true: Sequence[int], y_hat: Sequence[int]) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for truth, pred in zip(y_true, y_hat, strict=True):
        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 0 and pred == 1:
            fp += 1
        elif truth == 1 and pred == 0:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else (0.0 if (fn or tp or fp) else None)
    recall = tp / (tp + fn) if (tp + fn) else (0.0 if tp == 0 and fn == 0 else 0.0)
    if tp == 0 and fp == 0 and fn == 0:
        precision = None
        recall = None
        f1 = None
        f0_5 = None
    else:
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        f0_5 = fbeta_score(precision, recall, beta=SCREENING_FALLBACK_BETA)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f0_5": f0_5,
        "support": tp + fn,
    }


def select_act_threshold(
    y_true: Sequence[int],
    scores: Sequence[float],
    *,
    grid: Sequence[float] = THRESHOLD_GRID,
) -> dict[str, Any]:
    evaluated = []
    for threshold in grid:
        y_hat = [1 if score >= threshold else 0 for score in scores]
        metrics = act_confusion(y_true, y_hat)
        metrics["threshold"] = threshold
        metrics["non_degenerate"] = is_non_degenerate_act_threshold(metrics)
        evaluated.append(metrics)
    preferred = [
        row
        for row in evaluated
        if row["non_degenerate"]
        and row["precision"] is not None
        and row["precision"] >= PREFERRED_PRECISION_FLOOR
    ]
    if preferred:
        selected = max(preferred, key=lambda row: (row["f0_5"] or 0.0, row["recall"] or 0.0, -row["threshold"]))
        selected = {
            **selected,
            "selection_mode": SELECTION_MODE_PREFERRED,
            "status": "THRESHOLD_FROZEN",
        }
        return {"selected": selected, "grid": evaluated}
    usable = [row for row in evaluated if row["non_degenerate"]]
    if not usable:
        return {
            "selected": {
                "threshold": None,
                "selection_mode": SELECTION_MODE_INCONCLUSIVE,
                "status": "THRESHOLD_INCONCLUSIVE",
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "precision": None,
                "recall": None,
                "f0_5": None,
                "non_degenerate": False,
            },
            "grid": evaluated,
        }
    selected = max(usable, key=lambda row: (row["f0_5"] or 0.0, row["precision"] or 0.0, row["recall"] or 0.0, -row["threshold"]))
    return {
        "selected": {
            **selected,
            "selection_mode": SELECTION_MODE_FALLBACK,
            "status": "THRESHOLD_FROZEN",
            "precision_floor_not_met": True,
        },
        "grid": evaluated,
    }


def family_level_from_predictions(
    rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    refuse_confirmation_for_training(rows)
    n = len(rows)
    collapse_acts = []
    coverage = {}
    for act in ACTS:
        fired = sum(1 for row in rows if act in set(predicted_by_id.get(str(row["example_id"]), [])))
        fraction = fired / n if n else 0.0
        coverage[act] = fraction
        if n and fraction >= COLLAPSE_FAMILY_FRACTION:
            collapse_acts.append(act)
    definite_fp_families = []
    useful = []
    request_genuine = 0
    for row in rows:
        predicted = set(predicted_by_id.get(str(row["example_id"]), []))
        expected = set(row.get("expected_acts") or [])
        forbidden = set(row.get("forbidden_acts") or [])
        definite_fp = sorted(predicted & forbidden)
        if definite_fp:
            definite_fp_families.append(row["scenario_family_id"])
        recovered = bool(expected) and expected <= predicted and not definite_fp
        if recovered:
            useful.append(row["scenario_family_id"])
        if (
            "REQUEST" in expected
            and "REQUEST" in predicted
            and not definite_fp
        ):
            request_genuine += 1
    useful_acts = sorted(
        {
            act
            for row in rows
            if row["scenario_family_id"] in set(useful)
            for act in (row.get("expected_acts") or [])
        }
    )
    return {
        "independent_families": n,
        "collapse_acts": collapse_acts,
        "prediction_coverage_fraction": coverage,
        "definite_fp_families": definite_fp_families,
        "definite_fp_family_count": len(definite_fp_families),
        "definite_fp_family_fraction": (len(definite_fp_families) / n) if n else 0.0,
        "useful_recovery_families": useful,
        "useful_recovery_count": len(useful),
        "useful_recovery_acts": useful_acts,
        "request_genuine_recoveries": request_genuine,
    }


def evaluate_ready_for_confirmation(
    *,
    family_metrics: Mapping[str, Any],
    per_act: Mapping[str, Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
    development_rows: Sequence[Mapping[str, Any]],
    request_threshold_status: str,
) -> dict[str, Any]:
    failures: list[str] = []
    if len(family_metrics.get("useful_recovery_acts") or []) < MIN_USEFUL_RECOVERY_ACTS_FOR_READY:
        failures.append("useful_recovery_acts")
    if int(family_metrics.get("useful_recovery_count") or 0) < MIN_USEFUL_RECOVERY_FAMILIES_FOR_READY:
        failures.append("useful_recovery_families")
    if int(family_metrics.get("request_genuine_recoveries") or 0) < MIN_REQUEST_GENUINE_OOF_RECOVERIES_FOR_READY:
        failures.append("request_genuine_recovery")
    if family_metrics.get("collapse_acts"):
        failures.append(f"act_collapse:{family_metrics['collapse_acts']}")
    if int(family_metrics.get("definite_fp_family_count") or 0) > MAX_DEFINITE_FP_FAMILIES_FOR_READY:
        failures.append("definite_fp_count")
    if float(family_metrics.get("definite_fp_family_fraction") or 0.0) > MAX_DEFINITE_FP_FAMILY_FRACTION_FOR_READY:
        failures.append("definite_fp_fraction")
    if request_threshold_status == "THRESHOLD_INCONCLUSIVE":
        failures.append("request_threshold_inconclusive")
    precise = [
        act
        for act, stats in per_act.items()
        if (stats.get("tp") or 0) + (stats.get("fp") or 0) > 0
        and (stats.get("precision") or 0.0) >= 0.50
    ]
    if len(precise) < MIN_ACTS_PRECISION_GE_0_50_FOR_READY:
        failures.append("precision_above_chance")
    tp_tn = [
        act
        for act, stats in per_act.items()
        if int(stats.get("tp") or 0) > 0 and int(stats.get("tn") or 0) > 0
    ]
    if len(tp_tn) < MIN_ACTS_WITH_TP_AND_TN_FOR_READY:
        failures.append("not_prior_only")
    for family_id, kind in HARD_EMPTY_PREDICTION_CONTROLS.items():
        matches = [row for row in development_rows if row["scenario_family_id"] == family_id]
        for row in matches:
            if predicted_by_id.get(str(row["example_id"])):
                failures.append(f"hard_control_overclaim:{family_id}:{kind}")
    status = STATUS_READY_FOR_CONFIRMATION if not failures else STATUS_STOP_V3
    return {"status": status, "failures": failures, "precise_acts": precise, "tp_tn_acts": tp_tn}


def select_global_c(per_c: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if any(row["C"] not in C_GRID for row in per_c):
        raise ValueError("C outside frozen grid")
    ranked = sorted(
        per_c,
        key=lambda row: (
            row.get("macro_f0_5") or 0.0,
            row.get("macro_precision") or 0.0,
            -int(row.get("definite_fp_family_count") or 0),
            int(row.get("acts_with_nonzero_useful_recovery") or 0),
            row.get("macro_recall") or 0.0,
            -float(row["C"]),
        ),
        reverse=True,
    )
    selected = ranked[0]
    return {"selected_C": selected["C"], "ranking": ranked, "one_global_c": True}
