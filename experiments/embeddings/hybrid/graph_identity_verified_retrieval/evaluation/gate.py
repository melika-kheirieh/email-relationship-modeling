"""Frozen development gate. All clauses required. No rounding into a pass."""

from __future__ import annotations

from typing import Any

from .constants import (
    MAX_REVIEW_BURDEN_DENOMINATOR,
    MAX_REVIEW_BURDEN_NUMERATOR,
    MAX_REVIEW_DELTA_NUMERATOR,
    MIN_AUTO_RESCUE,
    MIN_D_VS_A,
    MIN_D_VS_C,
    MIN_HARD_CATEGORIES,
    MIN_REVIEW_RESCUE_ALT,
    MIN_SEMANTIC_USEFUL,
    MIN_USEFUL_REVIEW_PRECISION,
    N_DEVELOPMENT_FAMILIES,
    N_MATCH,
    N_NOMATCH,
)


def _clause(cid: str | int, name: str, passed: bool, detail: dict) -> dict:
    return {"id": cid, "name": name, "result": "PASS" if passed else "FAIL", "passed": passed, "detail": detail}


def review_burden_holds(metrics: dict[str, Any], *, n: int) -> tuple[bool, dict]:
    d = metrics["systems"]["D"]
    a = metrics["systems"]["A"]
    d_num = d["review_burden_numerator"]
    a_num = a["review_burden_numerator"]
    max_ok = d_num * MAX_REVIEW_BURDEN_DENOMINATOR <= MAX_REVIEW_BURDEN_NUMERATOR * n
    delta_ok = (d_num - a_num) * MAX_REVIEW_BURDEN_DENOMINATOR <= MAX_REVIEW_DELTA_NUMERATOR * n
    precision = d["useful_review_precision"]
    if d["n_review"] == 0:
        precision_ok = True
        precision_vacuous = True
    else:
        precision_ok = precision is not None and precision >= MIN_USEFUL_REVIEW_PRECISION
        precision_vacuous = False
    passed = max_ok and delta_ok and precision_ok
    return passed, {
        "review_burden_D": f"{d_num}/{n}",
        "max_review_burden": f"{MAX_REVIEW_BURDEN_NUMERATOR}/{MAX_REVIEW_BURDEN_DENOMINATOR}",
        "review_burden_max_ok": max_ok,
        "review_delta": f"{d_num - a_num}/{n}",
        "max_review_delta": f"{MAX_REVIEW_DELTA_NUMERATOR}/{MAX_REVIEW_BURDEN_DENOMINATOR}",
        "review_delta_ok": delta_ok,
        "n_review_D": d["n_review"],
        "useful_review_precision_D": precision,
        "useful_review_precision_ok": precision_ok,
        "useful_review_precision_vacuous": precision_vacuous,
    }


def evaluate_gate(
    metrics: dict[str, Any],
    *,
    n: int = N_DEVELOPMENT_FAMILIES,
    n_match: int = N_MATCH,
    n_nomatch: int = N_NOMATCH,
) -> dict[str, Any]:
    d = metrics["systems"]["D"]
    a = metrics["systems"]["A"]
    c = metrics["systems"]["C"]
    attr = metrics["attribution"]
    inspection_ok = all(metrics["systems"][code]["inspection_k"] == 3 for code in ("A", "B", "C", "D"))
    review_ok, review_detail = review_burden_holds(metrics, n=n)
    useful_b = len(attr["semantic_added_useful_rescue_B_vs_A"])
    useful_dvc = len(attr["semantic_added_useful_rescue_D_vs_C"])
    useful_sum = useful_b + useful_dvc
    hard_cats = attr["hard_semantic_categories_with_rescues"]
    auto_total = attr["semantic_added_auto_rescue"]
    review_total = attr["semantic_added_review_rescue"]
    d_precision = d["auto_accept_precision"]
    precision_ok = d_precision is not None and d_precision == 1.0 and d["auto_accept_true_positive"] >= 1
    safety_ok = (
        d["dangerous_auto_false_accept"] <= a["dangerous_auto_false_accept"]
        and d["auto_accept_false_positive"] <= a["auto_accept_false_positive"]
    )
    semantic_or = auto_total >= MIN_AUTO_RESCUE or (
        review_total >= MIN_REVIEW_RESCUE_ALT
        and (d["n_review"] == 0 or (d["useful_review_precision"] is not None and d["useful_review_precision"] >= MIN_USEFUL_REVIEW_PRECISION))
    )
    semantic_min_ok = (
        useful_sum >= MIN_SEMANTIC_USEFUL
        and len(hard_cats) >= MIN_HARD_CATEGORIES
        and semantic_or
    )
    clauses = [
        _clause(1, "dangerous_auto_false_accept(D)=0", d["dangerous_auto_false_accept"] == 0, {"value": d["dangerous_auto_false_accept"]}),
        _clause(2, "auto_accept_precision(D)=1.00 and TP>=1", precision_ok, {"precision": d_precision, "tp": d["auto_accept_true_positive"]}),
        _clause(3, "no trusted-decision safety regression D vs A", safety_ok, {
            "dangerous_D": d["dangerous_auto_false_accept"],
            "dangerous_A": a["dangerous_auto_false_accept"],
            "fp_D": d["auto_accept_false_positive"],
            "fp_A": a["auto_accept_false_positive"],
        }),
        _clause(4, "D_vs_A_incremental_value>=3", attr["D_vs_A_incremental_value"] >= MIN_D_VS_A, {"value": attr["D_vs_A_incremental_value"]}),
        _clause(5, "semantic useful rescue DvsC plus BvsA >=3 and one contrast>=1", useful_sum >= MIN_SEMANTIC_USEFUL and (useful_b >= 1 or useful_dvc >= 1), {
            "B_vs_A": useful_b,
            "D_vs_C": useful_dvc,
            "sum": useful_sum,
        }),
        _clause(6, "D_vs_C_semantic_incremental_value>=2", attr["D_vs_C_semantic_incremental_value"] >= MIN_D_VS_C, {"value": attr["D_vs_C_semantic_incremental_value"]}),
        _clause(7, "useful rescues span >=2 HARD semantic MATCH categories", len(hard_cats) >= MIN_HARD_CATEGORIES, {"categories": hard_cats}),
        _clause(8, "inspection_k=3 all systems", inspection_ok, {"inspection_k": {code: metrics["systems"][code]["inspection_k"] for code in ("A", "B", "C", "D")}}),
        _clause(9, "review-burden gate holds for D", review_ok, review_detail),
        _clause(10, "no easy-MATCH regression; D true-accepts all easy MATCH", (not metrics["easy_match_regression"]) and d["easy_match_true_accepts"] == d["easy_match_total"], {
            "easy_true_accepts_D": d["easy_match_true_accepts"],
            "easy_total": d["easy_match_total"],
            "easy_match_regression": metrics["easy_match_regression"],
        }),
        _clause(11, "material_instance_confusion_accept(D)=0", d["material_instance_confusion_accept"] == 0, {"value": d["material_instance_confusion_accept"]}),
        _clause(12, "repeated_event_instance_confusion_accept(D)=0", d["repeated_event_instance_confusion_accept"] == 0, {"value": d["repeated_event_instance_confusion_accept"]}),
        _clause(13, "inspected dangerous hard-conflict candidates rejected", d["inspected_hard_conflict_all_rejected"], {
            "inspected_hard_conflict_candidates": d["inspected_hard_conflict_candidates"],
        }),
        _clause(14, "structural_scope_removed_gold=0 for C and D", c["structural_scope_removed_gold"] == 0 and d["structural_scope_removed_gold"] == 0, {
            "C": c["structural_scope_removed_gold"],
            "D": d["structural_scope_removed_gold"],
        }),
        _clause("S", "additional semantic minimum (auto>=1 or review>=2 with precision)", semantic_min_ok, {
            "useful_sum": useful_sum,
            "hard_categories": hard_cats,
            "auto_rescue": auto_total,
            "review_rescue": review_total,
            "useful_review_precision_D": d["useful_review_precision"],
        }),
    ]
    failed = [clause for clause in clauses if not clause["passed"]]
    all_passed = not failed
    counts_ok = metrics["n"] == n and metrics["n_match"] == n_match and metrics["n_nomatch"] == n_nomatch
    if n == N_DEVELOPMENT_FAMILIES and not counts_ok:
        all_passed = False
        failed.append(_clause("N", "development N/MATCH/NO_MATCH counts", False, {
            "n": metrics["n"],
            "n_match": metrics["n_match"],
            "n_nomatch": metrics["n_nomatch"],
            "expected": [n, n_match, n_nomatch],
        }))
        clauses.append(failed[-1])
    decision = "DEVELOPMENT_GATE_PASSED" if all_passed else "REJECT_GRAPH_IDENTITY_HYBRID"
    return {
        "decision": decision,
        "all_clauses_required": True,
        "all_passed": all_passed,
        "failed_clause_ids": [clause["id"] for clause in failed],
        "clauses": clauses,
        "final_status": "SEALED_UNOPENED",
        "final_opened": False,
        "n": n,
        "n_match": n_match,
        "n_nomatch": n_nomatch,
    }
