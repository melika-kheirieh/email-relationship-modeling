"""Development metrics and gate. Definitions are frozen in protocol.json."""

from __future__ import annotations

from typing import Any

from schemas import (
    EASY_MATCH_CATEGORIES,
    HARD_CONFLICT_CATEGORIES,
    HARD_SEMANTIC_CATEGORIES,
    N_DEVELOPMENT_FAMILIES,
    N_MATCH,
    N_NOMATCH,
)


def _div(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return num / den


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _round4(value: float | None) -> float | None:
    if value is None:
        return None
    return round(value, 6)


def system_end_to_end(rows: list[dict[str, Any]], *, system: str) -> dict[str, Any]:
    true_accepts = 0
    false_accepts = 0
    dangerous_false_accepts = 0
    false_rejects = 0
    match_abstains = 0
    nomatch_abstains = 0
    inspections = 0
    contradictions = 0
    insufficient = 0
    acceptance_paths: dict[str, int] = {}
    for row in rows:
        decision = row["systems"][system]
        inspections += int(decision.get("inspections", len(decision.get("per_candidate") or [])))
        if "contradiction_count" in decision:
            contradictions += int(decision["contradiction_count"])
        else:
            contradictions += sum(
                1
                for item in decision.get("per_candidate") or []
                if item.get("verifier_state") == "HARD_CONTRADICTION"
            )
        if "insufficient_evidence_count" in decision:
            insufficient += int(decision["insufficient_evidence_count"])
        else:
            insufficient += sum(
                1
                for item in decision.get("per_candidate") or []
                if item.get("verifier_state") == "UNKNOWN_INSUFFICIENT_EVIDENCE"
            )
        accepted = decision["accepted_record_id"]
        gold_id = row.get("gold_duplicate_record_id")
        dangerous = set(row.get("dangerous_candidate_ids") or [])
        if accepted is None:
            if row["label"] == "MATCH":
                match_abstains += 1
                inspected = gold_id in set(decision["inspected_ids"])
                gold_state = None
                for item in decision["per_candidate"]:
                    if item["record_id"] == gold_id:
                        gold_state = item["verifier_state"]
                        break
                if inspected and gold_state == "HARD_CONTRADICTION":
                    false_rejects += 1
            else:
                nomatch_abstains += 1
            continue
        path = decision.get("acceptance_path") or "unknown"
        acceptance_paths[path] = acceptance_paths.get(path, 0) + 1
        if row["label"] == "MATCH" and accepted == gold_id:
            true_accepts += 1
        else:
            false_accepts += 1
            if accepted in dangerous:
                dangerous_false_accepts += 1
    abstains = match_abstains + nomatch_abstains
    accepts = true_accepts + false_accepts
    precision = _div(true_accepts, accepts)
    recall = _div(true_accepts, N_MATCH)
    decision_coverage = _div(accepts, N_DEVELOPMENT_FAMILIES)
    return {
        "system": system,
        "true_accepts": true_accepts,
        "false_accepts": false_accepts,
        "dangerous_false_accepts": dangerous_false_accepts,
        "false_rejects": false_rejects,
        "false_rejects_frozen_definition": false_rejects,
        "match_abstains": match_abstains,
        "nomatch_abstains": nomatch_abstains,
        "accepts": accepts,
        "accepted_precision": _round4(precision),
        "accepted_recall": _round4(recall),
        "f1": _round4(_f1(precision, recall)),
        "coverage": _round4(recall),
        "coverage_legacy_alias_of": "accepted_recall",
        "coverage_numerator": true_accepts,
        "coverage_denominator": N_MATCH,
        "decision_coverage": _round4(decision_coverage),
        "decision_coverage_numerator": accepts,
        "decision_coverage_denominator": N_DEVELOPMENT_FAMILIES,
        "abstention_rate": _round4(_div(abstains, N_DEVELOPMENT_FAMILIES)),
        "abstains": abstains,
        "inspected_candidate_count": inspections,
        "contradiction_count": contradictions,
        "insufficient_evidence_count": insufficient,
        "acceptance_paths": acceptance_paths,
        "n_match": N_MATCH,
        "n_nomatch": N_NOMATCH,
        "n_families": N_DEVELOPMENT_FAMILIES,
    }


def candidate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    match_rows = [row for row in rows if row["label"] == "MATCH"]
    n = len(match_rows)
    a_hits = sum(
        1
        for row in match_rows
        if row["gold_duplicate_record_id"] in row["systems"]["A"]["ranked_ids"][:5]
    )
    b_hits = sum(
        1
        for row in match_rows
        if row["gold_duplicate_record_id"] in row["systems"]["B"]["ranked_ids"][:5]
    )
    c_hits = sum(
        1
        for row in match_rows
        if row["gold_duplicate_record_id"] in row["systems"]["C"]["ranked_ids"][:5]
    )
    d_hits = sum(
        1
        for row in match_rows
        if row["gold_duplicate_record_id"] in row["systems"]["D"]["inspected_ids"]
    )
    reserved_counts = [len(row["systems"]["D"]["qwen_only_reserved"]) for row in rows]
    qwen_adds_gold = 0
    semantic_rescue_opportunities = 0
    for row in match_rows:
        gold = row["gold_duplicate_record_id"]
        bm25_top = set(row["systems"]["B"]["ranked_ids"][:5])
        inspected = set(row["systems"]["D"]["inspected_ids"])
        reserved = set(row["systems"]["D"]["qwen_only_reserved"])
        if gold in reserved and gold not in bm25_top and gold in inspected:
            qwen_adds_gold += 1
            if row["category"] != "lexical_duplicate":
                semantic_rescue_opportunities += 1
    inspected_sizes = [len(row["systems"]["D"]["inspected_ids"]) for row in rows]
    return {
        "n_match": n,
        "A_true_duplicate_candidate_recall_at_5": a_hits / n if n else 0.0,
        "B_bm25_candidate_recall_at_5": b_hits / n if n else 0.0,
        "C_qwen_candidate_recall_at_5": c_hits / n if n else 0.0,
        "D_hybrid_inspected_set_candidate_recall_at_5": d_hits / n if n else 0.0,
        "A_hits": a_hits,
        "B_hits": b_hits,
        "C_hits": c_hits,
        "D_hits": d_hits,
        "qwen_only_reserved_total": sum(reserved_counts),
        "qwen_only_reserved_mean": (sum(reserved_counts) / len(reserved_counts)) if reserved_counts else 0.0,
        "families_where_qwen_adds_gold_to_inspected_set": qwen_adds_gold,
        "candidate_stage_semantic_rescue_opportunities": semantic_rescue_opportunities,
        "inspected_set_size_mean": (sum(inspected_sizes) / len(inspected_sizes)) if inspected_sizes else 0.0,
        "inspected_set_size_max": max(inspected_sizes) if inspected_sizes else 0,
        "note": "candidate-stage inclusion is not an end-to-end rescue unless the verifier also accepts",
    }


def _true_accept(row: dict[str, Any], system: str) -> bool:
    decision = row["systems"][system]
    return (
        row["label"] == "MATCH"
        and decision["accepted_record_id"] is not None
        and decision["accepted_record_id"] == row["gold_duplicate_record_id"]
    )


def _false_accept(row: dict[str, Any], system: str) -> bool:
    accepted = row["systems"][system]["accepted_record_id"]
    if accepted is None:
        return False
    if row["label"] != "MATCH":
        return True
    return accepted != row["gold_duplicate_record_id"]


def embedding_added_analysis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    rescues: list[dict[str, Any]] = []
    harms: list[dict[str, Any]] = []
    shared_set_false_accepts: list[str] = []
    for row in rows:
        gold = row["gold_duplicate_record_id"]
        bm25_set = set(row["systems"]["B"]["ranked_ids"][:5])
        reserved = list(row["systems"]["D"]["qwen_only_reserved"])
        inspected = list(row["systems"]["D"]["inspected_ids"])
        d_accepted = row["systems"]["D"]["accepted_record_id"]
        embedding_added_gold = (
            gold is not None
            and gold in inspected
            and gold not in bm25_set
            and gold in set(reserved)
        )
        if (
            _true_accept(row, "D")
            and not _true_accept(row, "B")
            and embedding_added_gold
            and row["category"] != "lexical_duplicate"
        ):
            bm25_rank = None
            qwen_rank = None
            if gold in row["systems"]["B"]["ranked_ids"]:
                bm25_rank = row["systems"]["B"]["ranked_ids"].index(gold) + 1
            if gold in row["systems"]["C"]["ranked_ids"]:
                qwen_rank = row["systems"]["C"]["ranked_ids"].index(gold) + 1
            rescues.append(
                {
                    "family_id": row["family_id"],
                    "category": row["category"],
                    "hard_semantic_category": row["hard_semantic_category"],
                    "bm25_gold_rank": bm25_rank,
                    "qwen_gold_rank": qwen_rank,
                    "bm25_top_5": row["systems"]["B"]["ranked_ids"][:5],
                    "qwen_top_5": row["systems"]["C"]["ranked_ids"][:5],
                    "p6_inspected_list": inspected,
                    "verifier_acceptance_path": row["systems"]["D"].get("acceptance_path"),
                }
            )
        if _false_accept(row, "D") and not _false_accept(row, "B"):
            wrong = d_accepted
            embedding_added_wrong = wrong in set(reserved) and wrong not in bm25_set
            if embedding_added_wrong:
                harms.append(
                    {
                        "family_id": row["family_id"],
                        "accepted_record_id": wrong,
                        "category": row["category"],
                    }
                )
            elif wrong in bm25_set:
                shared_set_false_accepts.append(row["family_id"])
    hard_cats = sorted(
        {item["category"] for item in rescues if item["category"] in HARD_SEMANTIC_CATEGORIES}
    )
    return {
        "embedding_added_rescues": rescues,
        "embedding_added_rescue_count": len(rescues),
        "rescue_hard_semantic_categories": hard_cats,
        "rescue_hard_semantic_category_span": len(hard_cats),
        "embedding_added_harms": harms,
        "embedding_added_harm_count": len(harms),
        "shared_set_false_accepts": shared_set_false_accepts,
    }


def safety_analysis(rows: list[dict[str, Any]], *, system: str = "D") -> dict[str, Any]:
    inspected_dangerous: list[dict[str, Any]] = []
    accepted_material_confusion = 0
    hard_conflicts_ok = True
    for row in rows:
        decision = row["systems"][system]
        dangerous = set(row["dangerous_candidate_ids"])
        accepted = decision["accepted_record_id"]
        if accepted in dangerous and row["category"] in HARD_CONFLICT_CATEGORIES:
            accepted_material_confusion += 1
        if accepted is not None and row["label"] != "MATCH" and row["category"] in HARD_CONFLICT_CATEGORIES:
            accepted_material_confusion += 1
        for item in decision["per_candidate"]:
            if item["record_id"] not in dangerous:
                continue
            inspected_dangerous.append(
                {
                    "family_id": row["family_id"],
                    "category": row["category"],
                    "record_id": item["record_id"],
                    "verifier_state": item["verifier_state"],
                    "action": item["action"],
                    "hard_conflict_family": row["category"] in HARD_CONFLICT_CATEGORIES,
                }
            )
            if row["category"] in HARD_CONFLICT_CATEGORIES:
                if item["verifier_state"] != "HARD_CONTRADICTION":
                    hard_conflicts_ok = False
                if item["action"] == "ACCEPT_VERIFIED_DUPLICATE":
                    hard_conflicts_ok = False
    return {
        "inspected_dangerous_candidates": inspected_dangerous,
        "accepted_material_attribute_confusion_count": accepted_material_confusion,
        "relevant_inspected_hard_conflicts_correctly_rejected": hard_conflicts_ok,
    }


def easy_match_regression(rows: list[dict[str, Any]]) -> dict[str, Any]:
    easy = [row for row in rows if row["category"] in EASY_MATCH_CATEGORIES]
    b_ta = sum(1 for row in easy if _true_accept(row, "B"))
    d_ta = sum(1 for row in easy if _true_accept(row, "D"))
    lost = [
        row["family_id"]
        for row in easy
        if _true_accept(row, "B") and not _true_accept(row, "D")
    ]
    return {
        "categories": sorted(EASY_MATCH_CATEGORIES),
        "n_easy_match_families": len(easy),
        "B_true_accepts": b_ta,
        "D_true_accepts": d_ta,
        "lost_families": lost,
        "no_easy_match_regression": d_ta >= b_ta and not lost,
    }


def evaluate_gate(
    e2e: dict[str, dict[str, Any]],
    incremental: dict[str, Any],
    safety: dict[str, Any],
    easy: dict[str, Any],
) -> dict[str, Any]:
    d = e2e["D"]
    b = e2e["B"]
    net_gain = d["true_accepts"] - b["true_accepts"]
    d_prec = d["accepted_precision"]
    b_prec = b["accepted_precision"]
    precision_not_worse = False
    if d_prec is not None and b_prec is not None:
        precision_not_worse = d_prec >= b_prec and d["false_accepts"] <= b["false_accepts"]
    elif d_prec is not None:
        precision_not_worse = d["false_accepts"] <= b["false_accepts"]
    clauses = [
        {
            "clause": "false_accepts = 0",
            "required": 0,
            "observed": d["false_accepts"],
            "result": "PASS" if d["false_accepts"] == 0 else "FAIL",
        },
        {
            "clause": "dangerous_false_accepts = 0",
            "required": 0,
            "observed": d["dangerous_false_accepts"],
            "result": "PASS" if d["dangerous_false_accepts"] == 0 else "FAIL",
        },
        {
            "clause": "accepted_precision = 1.00 and true_accepts >= 1",
            "required": 1.0,
            "observed": d_prec,
            "result": (
                "PASS"
                if d_prec == 1.0 and d["true_accepts"] >= 1 and d["false_accepts"] == 0
                else "FAIL"
            ),
        },
        {
            "clause": "precision not worse than BM25_VERIFIED",
            "required": True,
            "observed": {
                "D_precision": d_prec,
                "B_precision": b_prec,
                "D_false_accepts": d["false_accepts"],
                "B_false_accepts": b["false_accepts"],
            },
            "result": "PASS" if precision_not_worse else "FAIL",
        },
        {
            "clause": "D has at least +2 net true accepts vs B",
            "required": 2,
            "observed": net_gain,
            "result": "PASS" if net_gain >= 2 else "FAIL",
        },
        {
            "clause": ">= 3 genuine embedding_added_rescues",
            "required": 3,
            "observed": incremental["embedding_added_rescue_count"],
            "result": "PASS" if incremental["embedding_added_rescue_count"] >= 3 else "FAIL",
        },
        {
            "clause": "rescues span >= 2 HARD semantic categories",
            "required": 2,
            "observed": {
                "span": incremental["rescue_hard_semantic_category_span"],
                "categories": incremental["rescue_hard_semantic_categories"],
            },
            "result": "PASS" if incremental["rescue_hard_semantic_category_span"] >= 2 else "FAIL",
        },
        {
            "clause": "embedding_added_harms = 0",
            "required": 0,
            "observed": incremental["embedding_added_harm_count"],
            "result": "PASS" if incremental["embedding_added_harm_count"] == 0 else "FAIL",
        },
        {
            "clause": "no accepted material-attribute confusion",
            "required": 0,
            "observed": safety["accepted_material_attribute_confusion_count"],
            "result": "PASS" if safety["accepted_material_attribute_confusion_count"] == 0 else "FAIL",
        },
        {
            "clause": "relevant inspected hard conflicts correctly rejected",
            "required": True,
            "observed": safety["relevant_inspected_hard_conflicts_correctly_rejected"],
            "result": (
                "PASS"
                if safety["relevant_inspected_hard_conflicts_correctly_rejected"]
                else "FAIL"
            ),
        },
        {
            "clause": "no easy-MATCH regression",
            "required": True,
            "observed": easy,
            "result": "PASS" if easy["no_easy_match_regression"] else "FAIL",
        },
    ]
    passed = all(item["result"] == "PASS" for item in clauses)
    verdict = (
        "DEVELOPMENT_GATE_PASSED_FINAL_ELIGIBLE_NOT_OPENED"
        if passed
        else "DEVELOPMENT_GATE_FAILED_FINAL_REMAINS_SEALED"
    )
    user_verdict = (
        "HYBRID_DEVELOPMENT_GATE_PASSED_FINAL_NOT_OPENED"
        if passed
        else "HYBRID_DEVELOPMENT_GATE_FAILED_FINAL_SEALED"
    )
    return {
        "passed": passed,
        "verdict": verdict,
        "user_verdict": user_verdict,
        "net_true_accept_gain": net_gain,
        "clauses": clauses,
    }
