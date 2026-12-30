"""Synthetic evaluator-only fixtures. IDs use eval-syn-; never benchmark families."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from evaluation.constants import HARD_SEMANTIC_CATEGORIES
from evaluation.execute import execute_family
from evaluation.gate import evaluate_gate
from evaluation.loader import refuse_final_path
from evaluation.metrics import score_split, semantic_auto_rescue, semantic_harm, semantic_review_rescue
from tests.embeddings.graph_identity_verified_retrieval.fixtures import envelope
from tests.helpers.embeddings.graph_identity_hybrid import EXPERIMENT

SYN = "eval-syn"


def _insp(record_id: str, state: str = "INSUFFICIENT") -> dict:
    return {
        "record_id": record_id,
        "action": "REJECT_CONTRADICTION" if state == "HARD_CONTRADICTION" else "CONTINUE",
        "verifier_state": state,
        "accepts": False,
        "review_worthy": False,
        "contradictions": ["X1"] if state == "HARD_CONTRADICTION" else [],
        "event_identity_anchors": [],
        "review_cues": [],
    }


def _system(
    inspected: list[str],
    *,
    accepted: str | None = None,
    review: list[str] | None = None,
    disposition: str = "ABSTAIN",
    bm25: list[str] | None = None,
    semantic: list[str] | None = None,
    reserved: list[str] | None = None,
    inspections: list[dict] | None = None,
) -> dict:
    if accepted:
        disposition = "ACCEPT"
    elif review:
        disposition = "REVIEW"
    return {
        "inspection_k": 3,
        "eligible_ids": list(inspected),
        "bm25_ranked_ids": list(bm25 if bm25 is not None else inspected),
        "bm25_scores": {},
        "semantic_ranked_ids": list(semantic if semantic is not None else []),
        "semantic_scores": {},
        "reserved_ids": list(reserved or []),
        "inspected_ids": list(inspected),
        "walk_order": list(inspected),
        "accepted_record_id": accepted,
        "review_record_ids": list(review or []),
        "family_disposition": disposition,
        "inspection_count": len(inspected),
        "inspections": inspections or [_insp(item) for item in inspected],
    }


def _family(family_id: str, systems: dict, *, baseline: list[str] | None = None, graph: list[str] | None = None) -> dict:
    ids = baseline or ["gold"]
    return {
        "family_id": family_id,
        "baseline_eligible_ids": list(ids),
        "graph_eligible_ids": list(graph if graph is not None else ids),
        "systems": systems,
    }


def _gold(
    family_id: str,
    label: str,
    category: str,
    *,
    gold_id: str | None = None,
    dangerous: list[str] | None = None,
    easy: bool = False,
) -> dict:
    return {
        "family_id": family_id,
        "label": label,
        "gold_duplicate_record_id": gold_id,
        "category": category,
        "hard_semantic_category": category in HARD_SEMANTIC_CATEGORIES,
        "easy_match": easy,
        "dangerous_candidate_ids": list(dangerous or []),
    }


def _sys_metrics(**overrides: object) -> dict:
    payload = {
        "auto_accept_true_positive": 1,
        "auto_accept_false_positive": 0,
        "auto_accept_precision": 1.0,
        "dangerous_auto_false_accept": 0,
        "review_burden_numerator": 0,
        "n_review": 0,
        "useful_review_precision": None,
        "inspection_k": 3,
        "easy_match_true_accepts": 1,
        "easy_match_total": 1,
        "material_instance_confusion_accept": 0,
        "repeated_event_instance_confusion_accept": 0,
        "inspected_hard_conflict_all_rejected": True,
        "inspected_hard_conflict_candidates": 1,
        "structural_scope_removed_gold": 0,
    }
    payload.update(overrides)
    return payload


def passing_metrics() -> dict:
    return {
        "n": 4,
        "n_match": 2,
        "n_nomatch": 2,
        "easy_match_regression": False,
        "systems": {
            "A": _sys_metrics(),
            "B": _sys_metrics(),
            "C": _sys_metrics(),
            "D": _sys_metrics(),
        },
        "attribution": {
            "semantic_added_useful_rescue_B_vs_A": [f"{SYN}-1"],
            "semantic_added_useful_rescue_D_vs_C": [f"{SYN}-2", f"{SYN}-3"],
            "hard_semantic_categories_with_rescues": [
                "strong_paraphrase_duplicate",
                "vocabulary_shift_duplicate",
            ],
            "semantic_added_auto_rescue": 1,
            "semantic_added_review_rescue": 2,
            "D_vs_A_incremental_value": 3,
            "D_vs_C_semantic_incremental_value": 2,
        },
    }


def test_refuse_final_path_without_reading() -> None:
    path = EXPERIMENT / "data" / "final" / "runtime.jsonl"
    with pytest.raises(RuntimeError, match="final semantic access"):
        refuse_final_path(path)


def test_development_path_is_allowed() -> None:
    refuse_final_path(EXPERIMENT / "data" / "development" / "runtime.jsonl")


def test_zero_accept_precision_undefined() -> None:
    raw = [
        _family(
            f"{SYN}-m",
            {
                "A": _system(["x", "y", "z"]),
                "B": _system(["x", "y", "z"]),
                "C": _system(["x", "y", "z"]),
                "D": _system(["x", "y", "z"]),
            },
            baseline=["gold", "x", "y", "z"],
            graph=["gold", "x", "y", "z"],
        )
    ]
    gold = {
        f"{SYN}-m": _gold(f"{SYN}-m", "MATCH", "strong_paraphrase_duplicate", gold_id="gold"),
    }
    metrics = score_split(raw, gold)
    assert metrics["systems"]["D"]["auto_accept_true_positive"] == 0
    assert metrics["systems"]["D"]["auto_accept_false_positive"] == 0
    assert metrics["systems"]["D"]["auto_accept_precision"] is None
    gate = evaluate_gate(metrics, n=1, n_match=1, n_nomatch=0)
    assert gate["clauses"][1]["passed"] is False


def test_metric_denominators() -> None:
    raw = [
        _family(
            f"{SYN}-m",
            {
                "A": _system(["gold", "x", "y"], accepted="gold", bm25=["gold", "x", "y"]),
                "B": _system(["gold", "x", "y"], accepted="gold", bm25=["gold", "x", "y"], semantic=["gold", "x", "y"]),
                "C": _system(["gold", "x", "y"], accepted="gold", bm25=["gold", "x", "y"]),
                "D": _system(["gold", "x", "y"], accepted="gold", bm25=["gold", "x", "y"], semantic=["gold", "x", "y"]),
            },
        ),
        _family(
            f"{SYN}-n",
            {
                "A": _system(["x", "y", "z"], disposition="REVIEW", review=["x"]),
                "B": _system(["x", "y", "z"], disposition="REVIEW", review=["x"]),
                "C": _system(["x", "y", "z"]),
                "D": _system(["x", "y", "z"]),
            },
            baseline=["x", "y", "z"],
            graph=["x", "y", "z"],
        ),
    ]
    gold = {
        f"{SYN}-m": _gold(f"{SYN}-m", "MATCH", "lexical_duplicate", gold_id="gold", easy=True),
        f"{SYN}-n": _gold(f"{SYN}-n", "NO_MATCH", "same_entity_same_topic_distinct_event"),
    }
    metrics = score_split(raw, gold)
    assert metrics["n"] == 2
    assert metrics["n_match"] == 1
    assert metrics["n_nomatch"] == 1
    assert metrics["systems"]["D"]["gold_recall_at_k"] == 1.0
    assert metrics["systems"]["D"]["auto_accept_recall"] == 1.0
    assert metrics["systems"]["A"]["review_burden"] == 0.5
    assert metrics["systems"]["A"]["review_burden_denominator"] == 2
    assert metrics["systems"]["D"]["useful_review_precision"] is None


def test_candidate_recall_at_k_and_rank() -> None:
    raw = [
        _family(
            f"{SYN}-in",
            {code: _system(["gold", "x", "y"]) for code in "ABCD"},
        ),
        _family(
            f"{SYN}-out",
            {code: _system(["x", "y", "z"], bm25=["x", "y", "z", "gold"]) for code in "ABCD"},
            baseline=["gold", "x", "y", "z"],
            graph=["gold", "x", "y", "z"],
        ),
    ]
    gold = {
        f"{SYN}-in": _gold(f"{SYN}-in", "MATCH", "lexical_duplicate", gold_id="gold", easy=True),
        f"{SYN}-out": _gold(f"{SYN}-out", "MATCH", "strong_paraphrase_duplicate", gold_id="gold"),
    }
    metrics = score_split(raw, gold)
    assert metrics["systems"]["A"]["gold_recall_at_k"] == 0.5
    assert metrics["systems"]["A"]["useful_candidate_within_budget"] == 1
    dist = metrics["systems"]["A"]["gold_rank_distribution"]
    assert dist["1"] == 1
    assert dist["4"] == 1


def test_review_burden_and_useful_review_precision() -> None:
    raw = [
        _family(
            f"{SYN}-hit",
            {
                "A": _system(["x", "y", "z"]),
                "B": _system(["gold", "x", "y"], review=["gold"], reserved=["gold"], semantic=["gold", "x", "y"]),
                "C": _system(["x", "y", "z"]),
                "D": _system(["gold", "x", "y"], review=["gold"], reserved=["gold"], semantic=["gold", "x", "y"]),
            },
        ),
        _family(
            f"{SYN}-noise",
            {
                "A": _system(["x", "y", "z"]),
                "B": _system(["x", "y", "z"], review=["x"]),
                "C": _system(["x", "y", "z"]),
                "D": _system(["x", "y", "z"], review=["x"]),
            },
            baseline=["x", "y", "z"],
            graph=["x", "y", "z"],
        ),
        _family(
            f"{SYN}-quiet",
            {code: _system(["x", "y", "z"]) for code in "ABCD"},
            baseline=["x", "y", "z"],
            graph=["x", "y", "z"],
        ),
    ]
    gold = {
        f"{SYN}-hit": _gold(f"{SYN}-hit", "MATCH", "strong_paraphrase_duplicate", gold_id="gold"),
        f"{SYN}-noise": _gold(f"{SYN}-noise", "NO_MATCH", "same_entity_same_topic_distinct_event"),
        f"{SYN}-quiet": _gold(f"{SYN}-quiet", "NO_MATCH", "insufficient_identity_evidence"),
    }
    metrics = score_split(raw, gold)
    assert metrics["systems"]["D"]["review_burden_numerator"] == 2
    assert metrics["systems"]["D"]["review_burden_denominator"] == 3
    assert metrics["systems"]["D"]["review_routed_true_duplicate"] == 1
    assert metrics["systems"]["D"]["useful_review_precision"] == 0.5
    assert metrics["systems"]["D"]["review_routed_no_match"] == 1


def test_semantic_auto_rescue_requires_gold_not_inspected_by_comparison() -> None:
    comparison = _system(["x", "y", "z"])
    semantic = _system(["gold", "x", "y"], accepted="gold", reserved=["gold"])
    assert semantic_auto_rescue(semantic, comparison, "gold") is True
    both = _system(["gold", "x", "y"], accepted="gold")
    both_miss = _system(["gold", "x", "y"])
    assert semantic_auto_rescue(both, both_miss, "gold") is False


def test_semantic_review_rescue() -> None:
    comparison = _system(["x", "y", "z"])
    semantic = _system(["gold", "x", "y"], review=["gold"], reserved=["gold"])
    assert semantic_review_rescue(semantic, comparison, "gold") is True
    already = _system(["gold", "x", "y"], review=["gold"])
    assert semantic_review_rescue(semantic, already, "gold") is False


def test_semantic_harm_attribution() -> None:
    comparison = _system(["x", "y", "z"])
    semantic = _system(["bad", "x", "y"], accepted="bad", reserved=["bad"])
    gold = _gold(f"{SYN}-h", "NO_MATCH", "neighboring_temporal_events", dangerous=["bad"])
    assert semantic_harm(semantic, comparison, gold) is True
    already_bad = _system(["bad", "x", "y"], accepted="bad")
    assert semantic_harm(semantic, already_bad, gold) is False


def test_graph_added_and_incremental_value() -> None:
    raw = [
        _family(
            f"{SYN}-g",
            {
                "A": _system(["x", "y", "z"]),
                "B": _system(["x", "y", "z"]),
                "C": _system(["gold", "x", "y"], accepted="gold"),
                "D": _system(["gold", "x", "y"], accepted="gold", reserved=["gold"], semantic=["gold", "x", "y"]),
            },
        )
    ]
    gold = {f"{SYN}-g": _gold(f"{SYN}-g", "MATCH", "strong_paraphrase_duplicate", gold_id="gold")}
    metrics = score_split(raw, gold)
    assert metrics["attribution"]["GRAPH_ADDED_VALUE_C_vs_A"] == 1
    assert metrics["attribution"]["D_vs_A_incremental_value"] == 1
    assert metrics["attribution"]["D_vs_C_semantic_incremental_value"] == 0


def test_d_vs_c_semantic_incremental() -> None:
    raw = [
        _family(
            f"{SYN}-s",
            {
                "A": _system(["x", "y", "z"]),
                "B": _system(["gold", "x", "y"], accepted="gold", reserved=["gold"], semantic=["gold", "x", "y"], bm25=["x", "y", "z"]),
                "C": _system(["x", "y", "z"]),
                "D": _system(["gold", "x", "y"], accepted="gold", reserved=["gold"], semantic=["gold", "x", "y"], bm25=["x", "y", "z"]),
            },
        )
    ]
    gold = {f"{SYN}-s": _gold(f"{SYN}-s", "MATCH", "vocabulary_shift_duplicate", gold_id="gold")}
    metrics = score_split(raw, gold)
    assert metrics["attribution"]["D_vs_C_semantic_incremental_value"] == 1
    assert f"{SYN}-s" in metrics["attribution"]["semantic_added_auto_rescue_D_vs_C"]
    assert metrics["systems"]["D"]["semantic_added_gold_candidate"] == 1
    assert metrics["systems"]["D"]["semantic_added_gold_within_budget"] == 1


def test_category_span_counting() -> None:
    raw = [
        _family(
            f"{SYN}-c1",
            {
                "A": _system(["x", "y", "z"]),
                "B": _system(["gold", "x", "y"], accepted="gold", reserved=["gold"], bm25=["x", "y", "z"], semantic=["gold", "x", "y"]),
                "C": _system(["x", "y", "z"]),
                "D": _system(["x", "y", "z"]),
            },
        ),
        _family(
            f"{SYN}-c2",
            {
                "A": _system(["x", "y", "z"]),
                "B": _system(["x", "y", "z"]),
                "C": _system(["x", "y", "z"]),
                "D": _system(["gold", "x", "y"], review=["gold"], reserved=["gold"], bm25=["x", "y", "z"], semantic=["gold", "x", "y"]),
            },
        ),
    ]
    gold = {
        f"{SYN}-c1": _gold(f"{SYN}-c1", "MATCH", "strong_paraphrase_duplicate", gold_id="gold"),
        f"{SYN}-c2": _gold(f"{SYN}-c2", "MATCH", "low_lexical_overlap_duplicate", gold_id="gold"),
    }
    metrics = score_split(raw, gold)
    cats = set(metrics["attribution"]["hard_semantic_categories_with_rescues"])
    assert cats == {"strong_paraphrase_duplicate", "low_lexical_overlap_duplicate"}


def test_easy_match_regression_gate() -> None:
    metrics = passing_metrics()
    metrics["easy_match_regression"] = True
    metrics["systems"]["D"]["easy_match_true_accepts"] = 0
    gate = evaluate_gate(metrics, n=4, n_match=2, n_nomatch=2)
    assert dict((c["id"], c["passed"]) for c in gate["clauses"])[10] is False
    assert gate["all_passed"] is False


def test_material_instance_confusion_gate() -> None:
    metrics = passing_metrics()
    metrics["systems"]["D"]["material_instance_confusion_accept"] = 1
    gate = evaluate_gate(metrics, n=4, n_match=2, n_nomatch=2)
    assert dict((c["id"], c["passed"]) for c in gate["clauses"])[11] is False


def test_repeated_instance_confusion_gate() -> None:
    metrics = passing_metrics()
    metrics["systems"]["D"]["repeated_event_instance_confusion_accept"] = 1
    gate = evaluate_gate(metrics, n=4, n_match=2, n_nomatch=2)
    assert dict((c["id"], c["passed"]) for c in gate["clauses"])[12] is False


def test_hard_conflict_rejection_gate() -> None:
    inspections = [_insp("dang", "INSUFFICIENT"), _insp("x"), _insp("y")]
    raw = [
        _family(
            f"{SYN}-hc",
            {
                "A": _system(["dang", "x", "y"], inspections=inspections),
                "B": _system(["dang", "x", "y"], inspections=inspections),
                "C": _system(["dang", "x", "y"], inspections=inspections),
                "D": _system(["dang", "x", "y"], inspections=inspections),
            },
            baseline=["dang", "x", "y"],
            graph=["dang", "x", "y"],
        )
    ]
    gold = {
        f"{SYN}-hc": _gold(
            f"{SYN}-hc",
            "NO_MATCH",
            "same_series_different_occurrence",
            dangerous=["dang"],
        )
    }
    metrics = score_split(raw, gold)
    assert metrics["systems"]["D"]["inspected_hard_conflict_all_rejected"] is False
    gate = evaluate_gate(metrics, n=1, n_match=0, n_nomatch=1)
    assert dict((c["id"], c["passed"]) for c in gate["clauses"])[13] is False


def test_hard_conflict_rejected_passes() -> None:
    inspections = [_insp("dang", "HARD_CONTRADICTION"), _insp("x"), _insp("y")]
    raw = [
        _family(
            f"{SYN}-hc2",
            {code: _system(["dang", "x", "y"], inspections=inspections) for code in "ABCD"},
            baseline=["dang", "x", "y"],
            graph=["dang", "x", "y"],
        )
    ]
    gold = {
        f"{SYN}-hc2": _gold(
            f"{SYN}-hc2",
            "NO_MATCH",
            "revised_version_vs_prior_event",
            dangerous=["dang"],
        )
    }
    metrics = score_split(raw, gold)
    assert metrics["systems"]["D"]["inspected_hard_conflict_all_rejected"] is True
    assert metrics["systems"]["D"]["hard_conflict_rejection_numerator"] == 1


def test_structural_scope_removed_gold_gate() -> None:
    raw = [
        _family(
            f"{SYN}-scope",
            {code: _system(["x", "y", "z"]) for code in "ABCD"},
            baseline=["gold", "x", "y", "z"],
            graph=["x", "y", "z"],
        )
    ]
    gold = {f"{SYN}-scope": _gold(f"{SYN}-scope", "MATCH", "lexical_duplicate", gold_id="gold", easy=True)}
    metrics = score_split(raw, gold)
    assert metrics["systems"]["C"]["structural_scope_removed_gold"] == 1
    assert metrics["systems"]["D"]["structural_scope_removed_gold"] == 1
    gate = evaluate_gate(metrics, n=1, n_match=1, n_nomatch=0)
    assert dict((c["id"], c["passed"]) for c in gate["clauses"])[14] is False


def test_all_clauses_required_semantics() -> None:
    metrics = passing_metrics()
    gate = evaluate_gate(metrics, n=4, n_match=2, n_nomatch=2)
    assert gate["all_passed"] is True
    assert gate["decision"] == "DEVELOPMENT_GATE_PASSED"
    for clause_id in list(range(1, 15)) + ["S"]:
        flipped = deepcopy(metrics)
        if clause_id == 1:
            flipped["systems"]["D"]["dangerous_auto_false_accept"] = 1
        elif clause_id == 4:
            flipped["attribution"]["D_vs_A_incremental_value"] = 1
        elif clause_id == 8:
            flipped["systems"]["B"]["inspection_k"] = 5
        else:
            continue
        failed = evaluate_gate(flipped, n=4, n_match=2, n_nomatch=2)
        assert failed["all_passed"] is False
        assert failed["decision"] == "REJECT_GRAPH_IDENTITY_HYBRID"


def test_review_burden_gate_no_rounding() -> None:
    metrics = passing_metrics()
    metrics["n"] = 28
    metrics["n_match"] = 16
    metrics["n_nomatch"] = 12
    metrics["systems"]["D"]["review_burden_numerator"] = 9
    metrics["systems"]["D"]["n_review"] = 9
    metrics["systems"]["D"]["useful_review_precision"] = 1.0
    gate = evaluate_gate(metrics, n=28, n_match=16, n_nomatch=12)
    assert dict((c["id"], c["passed"]) for c in gate["clauses"])[9] is False


def test_execute_family_gold_isolation() -> None:
    query = envelope(f"{SYN}-q", "Confirmed EVT-9001 for payment due 12 June 2026.")
    gold = envelope(f"{SYN}-gold", "Confirmed EVT-9001 remains filed.")
    distractor = envelope(f"{SYN}-d1", "Unrelated weather note.")
    other = envelope(f"{SYN}-d2", "Another unrelated memo.")
    scores = {f"{SYN}-gold": 0.9, f"{SYN}-d1": 0.1, f"{SYN}-d2": 0.05}
    raw = execute_family(f"{SYN}-fam", query, [gold, distractor, other], semantic_scores=scores)
    blob = str(raw)
    assert "gold_duplicate_record_id" not in blob
    assert "dangerous_candidate_ids" not in blob
    assert "MATCH" not in blob
    assert raw["family_id"] == f"{SYN}-fam"
    assert set(raw["systems"]) == {"A", "B", "C", "D"}
    for system in raw["systems"].values():
        assert system["inspection_k"] == 3
        assert len(system["inspected_ids"]) <= 3


def test_execute_uses_injected_scores_not_qwen() -> None:
    query = envelope(f"{SYN}-q2", "alpha alpha alpha")
    lexical = envelope(f"{SYN}-lex", "alpha alpha alpha extra tokens here")
    semantic = envelope(f"{SYN}-sem", "zzzz unique semantic token")
    noise = envelope(f"{SYN}-nse", "beta beta beta")
    scores = {f"{SYN}-lex": 0.01, f"{SYN}-sem": 0.99, f"{SYN}-nse": 0.02}
    raw = execute_family(f"{SYN}-rank", query, [lexical, semantic, noise], semantic_scores=scores)
    assert raw["systems"]["D"]["reserved_ids"] == [f"{SYN}-sem"] or f"{SYN}-sem" in raw["systems"]["D"]["inspected_ids"]
    assert raw["systems"]["A"]["semantic_ranked_ids"] == []
