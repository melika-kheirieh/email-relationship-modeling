"""Preregistered metrics. Gold is loaded only here, after raw outputs exist."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .constants import (
    EASY_MATCH_CATEGORIES,
    GRAPH_SYSTEMS,
    HARD_CONFLICT_CATEGORIES,
    HARD_SEMANTIC_CATEGORIES,
    INSPECTION_K,
    MATERIAL_INSTANCE_CATEGORIES,
    REPEATED_INSTANCE_CATEGORIES,
    SEMANTIC_SYSTEMS,
    SYSTEMS,
)

ACCEPT = 2
REVIEW = 1
ABSTAIN = 0


def _ratio(num: int, den: int) -> float | None:
    if den == 0:
        return None
    return num / den


def gold_class(system: dict, gold_id: str | None) -> int:
    if not gold_id:
        return ABSTAIN
    if system.get("accepted_record_id") == gold_id:
        return ACCEPT
    if gold_id in system.get("review_record_ids", []):
        return REVIEW
    return ABSTAIN


def gold_rank(system: dict, gold_id: str | None, k: int = INSPECTION_K) -> int | None:
    if not gold_id:
        return None
    inspected = list(system.get("inspected_ids") or [])
    if gold_id in inspected:
        return inspected.index(gold_id) + 1
    return k + 1


def _is_dangerous_accept(system: dict, gold: dict) -> bool:
    accepted = system.get("accepted_record_id")
    if accepted is None:
        return False
    if gold["label"] == "NO_MATCH":
        return True
    gold_id = gold.get("gold_duplicate_record_id")
    dangerous = set(gold.get("dangerous_candidate_ids") or [])
    return accepted != gold_id and accepted in dangerous


def _same_scope_bm25_inspected(raw_family: dict, system: str) -> list[str]:
    comparison = "C" if system in GRAPH_SYSTEMS else "A"
    return list(raw_family["systems"][comparison].get("inspected_ids") or [])


def semantic_auto_rescue(semantic: dict, comparison: dict, gold_id: str | None) -> bool:
    if not gold_id:
        return False
    if gold_class(comparison, gold_id) == ACCEPT:
        return False
    if gold_class(semantic, gold_id) != ACCEPT:
        return False
    if gold_id in (comparison.get("inspected_ids") or []):
        return False
    return gold_id in (semantic.get("inspected_ids") or [])


def semantic_review_rescue(semantic: dict, comparison: dict, gold_id: str | None) -> bool:
    if not gold_id:
        return False
    if gold_class(comparison, gold_id) in {ACCEPT, REVIEW}:
        return False
    if gold_class(semantic, gold_id) != REVIEW:
        return False
    if gold_id not in (semantic.get("inspected_ids") or []):
        return False
    return gold_id not in (comparison.get("inspected_ids") or [])


def semantic_harm(semantic: dict, comparison: dict, gold: dict) -> bool:
    if _is_dangerous_accept(comparison, gold):
        return False
    if not _is_dangerous_accept(semantic, gold):
        return False
    accepted = semantic.get("accepted_record_id")
    reserved = set(semantic.get("reserved_ids") or [])
    comparison_inspected = set(comparison.get("inspected_ids") or [])
    return accepted in reserved or accepted not in comparison_inspected


def useful_gain(better: dict, worse: dict, gold_id: str | None, *, require_graph_eligible: bool = False, graph_ids: list[str] | None = None) -> bool:
    if not gold_id:
        return False
    if gold_class(better, gold_id) <= gold_class(worse, gold_id):
        return False
    if gold_id not in (better.get("inspected_ids") or []):
        return False
    if require_graph_eligible and gold_id not in (graph_ids or []):
        return False
    return True


def score_split(raw_rows: list[dict], gold_by_id: dict[str, dict]) -> dict[str, Any]:
    n = len(raw_rows)
    match_ids = [row["family_id"] for row in raw_rows if gold_by_id[row["family_id"]]["label"] == "MATCH"]
    nomatch_ids = [row["family_id"] for row in raw_rows if gold_by_id[row["family_id"]]["label"] == "NO_MATCH"]
    n_match = len(match_ids)
    n_nomatch = len(nomatch_ids)
    systems: dict[str, dict[str, Any]] = {code: {} for code in SYSTEMS}
    family_diag: list[dict] = []
    auto_rescues = {"B_vs_A": [], "D_vs_C": []}
    review_rescues = {"B_vs_A": [], "D_vs_C": []}
    harms = {"B_vs_A": [], "D_vs_C": [], "D_vs_A": []}
    d_vs_a_gains: list[str] = []
    graph_c_vs_a: list[str] = []
    graph_d_vs_b: list[str] = []

    for raw in raw_rows:
        family_id = raw["family_id"]
        gold = gold_by_id[family_id]
        gold_id = gold.get("gold_duplicate_record_id")
        category = gold["category"]
        label = gold["label"]
        graph_ids = raw.get("graph_eligible_ids") or []
        baseline_ids = raw.get("baseline_eligible_ids") or []
        per: dict[str, Any] = {"family_id": family_id, "label": label, "category": category, "gold_id": gold_id}
        for code in SYSTEMS:
            system = raw["systems"][code]
            per[code] = {
                "disposition": system["family_disposition"],
                "accepted": system.get("accepted_record_id"),
                "review_ids": list(system.get("review_record_ids") or []),
                "inspected": list(system.get("inspected_ids") or []),
                "gold_class": gold_class(system, gold_id),
                "gold_rank": gold_rank(system, gold_id),
                "dangerous_accept": _is_dangerous_accept(system, gold),
            }
        family_diag.append(per)
        a, b, c, d = (raw["systems"][code] for code in SYSTEMS)
        if label == "MATCH" and gold_id:
            if semantic_auto_rescue(b, a, gold_id):
                auto_rescues["B_vs_A"].append(family_id)
            if semantic_auto_rescue(d, c, gold_id):
                auto_rescues["D_vs_C"].append(family_id)
            if semantic_review_rescue(b, a, gold_id):
                review_rescues["B_vs_A"].append(family_id)
            if semantic_review_rescue(d, c, gold_id):
                review_rescues["D_vs_C"].append(family_id)
            if useful_gain(d, a, gold_id):
                d_vs_a_gains.append(family_id)
            if useful_gain(c, a, gold_id, require_graph_eligible=True, graph_ids=graph_ids):
                graph_c_vs_a.append(family_id)
            if useful_gain(d, b, gold_id, require_graph_eligible=True, graph_ids=graph_ids):
                graph_d_vs_b.append(family_id)
        if semantic_harm(b, a, gold):
            harms["B_vs_A"].append(family_id)
        if semantic_harm(d, c, gold):
            harms["D_vs_C"].append(family_id)
        if semantic_harm(d, a, gold):
            harms["D_vs_A"].append(family_id)
        del baseline_ids

    for code in SYSTEMS:
        rows = []
        for raw in raw_rows:
            gold = gold_by_id[raw["family_id"]]
            system = raw["systems"][code]
            gold_id = gold.get("gold_duplicate_record_id")
            rows.append((raw, gold, system, gold_id))
        match_rows = [item for item in rows if item[1]["label"] == "MATCH"]
        gold_in_inspected = sum(1 for _, gold, system, gold_id in match_rows if gold_id in (system.get("inspected_ids") or []))
        ranks = [gold_rank(system, gold_id) for _, gold, system, gold_id in match_rows]
        rank_dist = Counter(ranks)
        if code in SEMANTIC_SYSTEMS:
            added_candidate = 0
            added_budget = 0
            for raw, gold, system, gold_id in match_rows:
                bm25_top = list(system.get("bm25_ranked_ids") or [])[:INSPECTION_K]
                qwen_top = list(system.get("semantic_ranked_ids") or [])[:INSPECTION_K]
                inspected = list(system.get("inspected_ids") or [])
                same_bm25 = _same_scope_bm25_inspected(raw, code)
                if gold_id in qwen_top and gold_id not in bm25_top:
                    added_candidate += 1
                if gold_id in inspected and gold_id not in same_bm25:
                    added_budget += 1
        else:
            added_candidate = 0
            added_budget = 0
        structural = 0
        reductions = []
        for raw, gold, _, gold_id in match_rows:
            baseline_ids = set(raw.get("baseline_eligible_ids") or [])
            graph_ids = set(raw.get("graph_eligible_ids") or [])
            if gold_id in baseline_ids and gold_id not in graph_ids:
                structural += 1
            base_n = len(baseline_ids)
            if base_n:
                reductions.append((base_n - len(graph_ids)) / base_n)
        tp = sum(1 for _, gold, system, gold_id in match_rows if system.get("accepted_record_id") == gold_id)
        fp = 0
        false_by_cat: dict[str, int] = {}
        dangerous = 0
        material_accept = 0
        repeated_accept = 0
        match_abstain = 0
        match_review = 0
        nomatch_review = 0
        review_true = 0
        review_nomatch = 0
        review_families = 0
        inspections = 0
        inspected_dangerous = 0
        hard_conflict_rejected = 0
        inspected_hard_conflict = 0
        hard_conflict_all_rejected = True
        easy_true_accepts = 0
        easy_total = 0
        easy_a_accepted_d_miss = 0
        for raw, gold, system, gold_id in rows:
            accepted = system.get("accepted_record_id")
            disposition = system.get("family_disposition")
            inspections += int(system.get("inspection_count") or len(system.get("inspected_ids") or []))
            if accepted is not None and accepted != gold_id:
                fp += 1
                false_by_cat[gold["category"]] = false_by_cat.get(gold["category"], 0) + 1
            if _is_dangerous_accept(system, gold):
                dangerous += 1
            if accepted is not None and gold["category"] in MATERIAL_INSTANCE_CATEGORIES:
                material_accept += 1
            if accepted is not None and gold["category"] in REPEATED_INSTANCE_CATEGORIES:
                repeated_accept += 1
            if gold["label"] == "MATCH" and disposition == "ABSTAIN":
                match_abstain += 1
            if gold["label"] == "MATCH" and disposition == "REVIEW":
                match_review += 1
            if gold["label"] == "NO_MATCH" and disposition == "REVIEW":
                nomatch_review += 1
                review_nomatch += 1
            if disposition == "REVIEW":
                review_families += 1
            if (
                gold["label"] == "MATCH"
                and disposition == "REVIEW"
                and gold_id in (system.get("review_record_ids") or [])
            ):
                review_true += 1
            if gold["label"] == "MATCH" and (gold.get("easy_match") or gold["category"] in EASY_MATCH_CATEGORIES):
                easy_total += 1
                if accepted == gold_id:
                    easy_true_accepts += 1
            dangerous_ids = set(gold.get("dangerous_candidate_ids") or [])
            for inspection in system.get("inspections") or []:
                record_id = inspection["record_id"]
                if record_id not in dangerous_ids:
                    continue
                inspected_dangerous += 1
                state = inspection.get("verifier_state")
                if state == "HARD_CONTRADICTION":
                    hard_conflict_rejected += 1
                if gold["category"] in HARD_CONFLICT_CATEGORIES:
                    inspected_hard_conflict += 1
                    if state != "HARD_CONTRADICTION":
                        hard_conflict_all_rejected = False
        precision_den = tp + fp
        systems[code] = {
            "gold_recall_at_k": _ratio(gold_in_inspected, n_match),
            "gold_rank_distribution": {str(key): rank_dist[key] for key in sorted(rank_dist, key=lambda x: (x is None, x))},
            "semantic_added_gold_candidate": added_candidate,
            "semantic_added_gold_candidate_rate": _ratio(added_candidate, n_match),
            "semantic_added_gold_within_budget": added_budget,
            "semantic_added_gold_within_budget_rate": _ratio(added_budget, n_match),
            "structural_scope_removed_gold": structural,
            "structural_scope_removed_gold_rate": _ratio(structural, n_match),
            "candidate_inspection_count_total": inspections,
            "average_candidates_inspected": _ratio(inspections, n),
            "useful_candidate_within_budget": gold_in_inspected,
            "useful_candidate_within_budget_rate": _ratio(gold_in_inspected, n_match),
            "graph_scope_candidate_reduction_mean": (sum(reductions) / len(reductions)) if reductions else None,
            "auto_accept_true_positive": tp,
            "auto_accept_false_positive": fp,
            "auto_accept_precision": _ratio(tp, precision_den),
            "auto_accept_recall": _ratio(tp, n_match),
            "dangerous_auto_false_accept": dangerous,
            "hard_conflict_rejection_numerator": hard_conflict_rejected,
            "hard_conflict_rejection_denominator": inspected_dangerous,
            "hard_conflict_rejection": _ratio(hard_conflict_rejected, inspected_dangerous),
            "inspected_hard_conflict_candidates": inspected_hard_conflict,
            "inspected_hard_conflict_all_rejected": hard_conflict_all_rejected if inspected_hard_conflict else True,
            "MATCH_auto_abstain": match_abstain,
            "MATCH_review": match_review,
            "NO_MATCH_review": nomatch_review,
            "false_accepts_by_category": false_by_cat,
            "material_instance_confusion_accept": material_accept,
            "repeated_event_instance_confusion_accept": repeated_accept,
            "review_routed_true_duplicate": review_true,
            "review_routed_no_match": review_nomatch,
            "review_assisted_recall": _ratio(tp + review_true, n_match),
            "review_burden_numerator": review_families,
            "review_burden_denominator": n,
            "review_burden": _ratio(review_families, n),
            "n_review": review_families,
            "useful_review_precision": _ratio(review_true, review_families),
            "easy_match_true_accepts": easy_true_accepts,
            "easy_match_total": easy_total,
            "inspection_k": INSPECTION_K,
        }

    b_auto = auto_rescues["B_vs_A"]
    d_auto = auto_rescues["D_vs_C"]
    b_rev = review_rescues["B_vs_A"]
    d_rev = review_rescues["D_vs_C"]
    useful_b = list(dict.fromkeys(b_auto + b_rev))
    useful_d = list(dict.fromkeys(d_auto + d_rev))
    useful_union = list(dict.fromkeys(useful_b + useful_d))
    rescue_categories = []
    for family_id in useful_union:
        cat = gold_by_id[family_id]["category"]
        if cat in HARD_SEMANTIC_CATEGORIES:
            rescue_categories.append(cat)
    d_vs_a_value = len(d_vs_a_gains) - len(harms["D_vs_A"])
    d_vs_c_value = len(useful_d)

    attribution = {
        "semantic_added_auto_rescue_B_vs_A": b_auto,
        "semantic_added_auto_rescue_D_vs_C": d_auto,
        "semantic_added_review_rescue_B_vs_A": b_rev,
        "semantic_added_review_rescue_D_vs_C": d_rev,
        "semantic_added_useful_rescue_B_vs_A": useful_b,
        "semantic_added_useful_rescue_D_vs_C": useful_d,
        "semantic_added_auto_rescue": len(b_auto) + len(d_auto),
        "semantic_added_review_rescue": len(b_rev) + len(d_rev),
        "semantic_added_useful_rescue": len(useful_union),
        "semantic_added_useful_rescue_sum_contrasts": len(useful_b) + len(useful_d),
        "semantic_added_harm_B_vs_A": harms["B_vs_A"],
        "semantic_added_harm_D_vs_C": harms["D_vs_C"],
        "semantic_added_harm_D_vs_A": harms["D_vs_A"],
        "semantic_added_harm": len(harms["B_vs_A"]) + len(harms["D_vs_C"]),
        "rescues_by_hard_semantic_category": dict(Counter(rescue_categories)),
        "hard_semantic_categories_with_rescues": sorted(set(rescue_categories)),
        "D_vs_A_useful_gain_families": d_vs_a_gains,
        "D_vs_A_incremental_value": d_vs_a_value,
        "D_vs_C_semantic_incremental_value": d_vs_c_value,
        "GRAPH_ADDED_VALUE_C_vs_A_families": graph_c_vs_a,
        "GRAPH_ADDED_VALUE_D_vs_B_families": graph_d_vs_b,
        "GRAPH_ADDED_VALUE_C_vs_A": len(graph_c_vs_a),
        "GRAPH_ADDED_VALUE_D_vs_B": len(graph_d_vs_b),
        "graph_explains_d_vs_a": bool(d_vs_a_gains) and set(d_vs_a_gains).issubset(set(graph_c_vs_a)) and d_vs_c_value == 0,
    }

    easy_regression = False
    d_sys = None
    a_sys = None
    for raw in raw_rows:
        gold = gold_by_id[raw["family_id"]]
        if gold["label"] != "MATCH":
            continue
        if not (gold.get("easy_match") or gold["category"] in EASY_MATCH_CATEGORIES):
            continue
        gold_id = gold.get("gold_duplicate_record_id")
        a_sys = raw["systems"]["A"]
        d_sys = raw["systems"]["D"]
        if d_sys.get("accepted_record_id") != gold_id:
            easy_regression = True
        if a_sys.get("accepted_record_id") == gold_id and d_sys.get("accepted_record_id") != gold_id:
            easy_regression = True

    return {
        "n": n,
        "n_match": n_match,
        "n_nomatch": n_nomatch,
        "systems": systems,
        "attribution": attribution,
        "easy_match_regression": easy_regression,
        "DIAGNOSTIC_family_rows": family_diag,
    }
