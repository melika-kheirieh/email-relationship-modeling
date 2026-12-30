"""Predeclared representation-separability diagnostics for embedding-v2.

Leave-one-family-out family-level aggregation. Diagnostic only; never selects
the winning model. Descriptive labels only; no statistical significance.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

try:  # pragma: no cover
    from .classifier import (
        CLEAR_SEPARATION_GAP,
        FamilyReference,
        PrototypeBank,
        cosine,
        family_centroid,
        gold_status,
    )
    from .embedding_core import ACTS
except ImportError:  # pragma: no cover
    from classifier import (
        CLEAR_SEPARATION_GAP,
        FamilyReference,
        PrototypeBank,
        cosine,
        family_centroid,
        gold_status,
    )
    from embedding_core import ACTS

DUMMY_SELF_SIMILARITY = 1.0


def _summary(values: Sequence[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    return {
        "n": len(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
        "median": ordered[len(ordered) // 2],
    }


def _pairwise_cosines(vectors: Sequence[Sequence[float]]) -> list[float]:
    values: list[float] = []
    for i, left in enumerate(vectors):
        for right in vectors[i + 1 :]:
            values.append(cosine(left, right))
    return values


def _cross_pairs(
    lefts: Sequence[Sequence[float]],
    rights: Sequence[Sequence[float]],
) -> list[float]:
    return [cosine(left, right) for left in lefts for right in rights]


def within_family_cross_language(
    rows: Sequence[Mapping[str, Any]],
    vectors_by_id: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    by_family: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_family.setdefault(row["scenario_family_id"], []).append(row)
    families = []
    all_values: list[float] = []
    for family_id, members in sorted(by_family.items()):
        present = [row for row in members if row["example_id"] in vectors_by_id]
        vectors = [vectors_by_id[row["example_id"]] for row in present]
        values = _pairwise_cosines(vectors)
        all_values.extend(values)
        families.append(
            {
                "scenario_family_id": family_id,
                "languages": sorted({row["language"] for row in present}),
                "pairwise": _summary(values),
            }
        )
    return {
        "families": families,
        "overall": _summary(all_values),
        "note": "Within-family pairwise cosine across language variants of one root. Not independent evidence.",
    }


def _centroid_vectors(families: Sequence[FamilyReference]) -> list[list[float]]:
    return [list(family.centroid) for family in families]


def leave_one_family_out_positive_comparisons(
    positive_centroids: Sequence[Sequence[float]],
) -> list[float]:
    """Compare each positive family centroid to the mean of the other positive families.

    An evaluated family never contributes to the centroid it is compared against.
    Dummy self-similarity of 1.0 is forbidden.
    """
    if len(positive_centroids) < 2:
        return []
    values: list[float] = []
    for index, held in enumerate(positive_centroids):
        others = [vector for i, vector in enumerate(positive_centroids) if i != index]
        other_centroid = family_centroid(others) if len(others) > 1 else list(others[0])
        values.append(cosine(held, other_centroid))
    if any(value == DUMMY_SELF_SIMILARITY and len(positive_centroids) == 1 for value in values):
        raise ValueError("dummy self-similarity 1.0 is not evidence of separation")
    return values


def act_separability(
    act: str,
    bank: PrototypeBank,
    *,
    gap_threshold: float = CLEAR_SEPARATION_GAP,
) -> dict[str, Any]:
    act_bank = bank.by_act[act]
    pos = _centroid_vectors(act_bank.positive_families)
    neg = _centroid_vectors(act_bank.negative_families)
    pos_pos_pairwise = _pairwise_cosines(pos)
    pos_neg = _cross_pairs(pos, neg)
    neg_neg = _pairwise_cosines(neg)
    loo_pos = leave_one_family_out_positive_comparisons(pos)

    pos_pos_summary = _summary(loo_pos)
    pos_neg_summary = _summary(pos_neg)
    independent_pos = len(pos) >= 2
    independent_neg = len(neg) >= 2

    comparison_name = "leave_one_family_out_mean_positive_centroid_cosine"
    if len(pos) < 2 or len(neg) < 2 or pos_neg_summary is None or pos_pos_summary is None:
        verdict = "INCONCLUSIVE"
        gap = None
        reason = (
            "INCONCLUSIVE: leave-one-family-out separation requires at least two "
            "independent positive families and two independent negative families. "
            "Single-positive-family geometry is not evidence. Dummy self-similarity "
            "1.0 is not used."
        )
    else:
        comparison = float(pos_pos_summary["mean"])
        gap = comparison - float(pos_neg_summary["mean"])
        if gap <= 0:
            verdict = "INVERTED"
            reason = "LOO positive family centroids are not closer to the remaining positives than to negatives"
        elif gap >= gap_threshold:
            verdict = "CLEAR"
            reason = f"LOO family-centroid gap {gap:.4f} >= {gap_threshold}"
        else:
            verdict = "WEAK"
            reason = f"LOO family-centroid gap {gap:.4f} < {gap_threshold}"

    return {
        "act": act,
        "positive_families": [family.family_id for family in act_bank.positive_families],
        "negative_families": [family.family_id for family in act_bank.negative_families],
        "positive_positive_cosine": pos_pos_summary,
        "positive_positive_pairwise_not_used_for_verdict": _summary(pos_pos_pairwise),
        "positive_negative_cosine": pos_neg_summary,
        "negative_negative_cosine": _summary(neg_neg),
        "near_negative_separation_gap": gap,
        "independent_positive_families": len(pos),
        "independent_negative_families": len(neg),
        "verdict": verdict,
        "reason": reason,
        "gap_threshold": gap_threshold,
        "comparison_used": comparison_name if independent_pos and independent_neg else None,
        "independent_pos": independent_pos,
        "independent_neg": independent_neg,
        "dummy_self_similarity_used": False,
        "selects_winning_model": False,
    }


def representation_report(
    prototype_rows: Sequence[Mapping[str, Any]],
    threshold_dev_rows: Sequence[Mapping[str, Any]],
    vectors_by_id: Mapping[str, Sequence[float]],
    bank: PrototypeBank,
    *,
    acts: Sequence[str] = ACTS,
) -> dict[str, Any]:
    by_act = {act: act_separability(act, bank) for act in acts}
    development_example_pairs: dict[str, Any] = {}
    for act in acts:
        pos_vecs = []
        neg_vecs = []
        for row in threshold_dev_rows:
            vector = vectors_by_id.get(row["example_id"])
            if vector is None:
                continue
            status = gold_status(row, act)
            if status == "positive":
                pos_vecs.append(vector)
            elif status == "negative":
                neg_vecs.append(vector)
        development_example_pairs[act] = {
            "positive_positive": _summary(_pairwise_cosines(pos_vecs)),
            "positive_negative": _summary(_cross_pairs(pos_vecs, neg_vecs)),
            "note": "example-level, translations counted separately; not used for the family verdict",
        }

    return {
        "by_act": by_act,
        "within_family_cross_language": {
            "prototype": within_family_cross_language(prototype_rows, vectors_by_id),
            "threshold_dev": within_family_cross_language(threshold_dev_rows, vectors_by_id),
        },
        "threshold_dev_example_level": development_example_pairs,
        "verdict_rule": {
            "CLEAR": ">=2 independent positive families, >=2 independent negative families, LOO gap >= 0.05",
            "WEAK": ">=2 pos and >=2 neg, correct LOO ordering, gap < 0.05",
            "INVERTED": ">=2 pos and >=2 neg, mean LOO pos-neg cosine >= LOO pos-pos cosine",
            "INCONCLUSIVE": "<2 independent positive families or <2 independent negative families",
        },
        "selects_winning_model": False,
        "dummy_self_similarity_forbidden": True,
        "note": (
            "Descriptive geometry only. Do not claim statistical significance. "
            "Do not select the candidate from this screen. Model selection uses "
            "held-out model_screen behavioural performance."
        ),
    }
