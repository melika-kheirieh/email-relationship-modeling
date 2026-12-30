"""Prototype-based multi-label semantic challenger for embedding-v1 A4.

Pure standard library. No torch, no transformers, no production pipeline
imports. Seven communicative acts are independent decisions: a message may
receive more than one act, or none.

Scoring rule
------------
For each act independently:

1. Build one L2-normalised centroid per prototype family that is a positive
   reference for that act, and one per family that is a near-negative /
   forbidden reference.
2. ``pos_sim(x, act)`` = mean cosine(x, positive family centroids).
3. ``neg_sim(x, act)`` = mean cosine(x, negative family centroids), or ``None``
   when that act has no negative prototype family.
4. ``score(x, act) = pos_sim - neg_sim`` when both sides exist.
   If negatives are missing, ``score = pos_sim``. This is a different scale
   and is disclosed, not repaired with a fitted constant.
   If positives are missing, the act is ineligible and is never predicted.

The score is a ranking margin, not a probability of correctness.

Prediction
----------
``act`` is predicted iff the act is eligible, the example is semantically
supported, and ``score(x, act) >= shared_threshold``.

The shared threshold is selected on development data only, from a frozen
candidate grid. Per-act and per-language thresholds are not used.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Iterable, Mapping, Sequence


ACTS: tuple[str, ...] = (
    "REQUEST",
    "ESCALATION",
    "APOLOGY",
    "APPROVAL",
    "COMPLAINT",
    "FYI",
    "SOCIAL",
)

# Frozen before inspecting development errors. Do not expand after seeing
# individual disagreements.
THRESHOLD_GRID: tuple[float, ...] = (
    -0.05,
    -0.02,
    0.00,
    0.02,
    0.04,
    0.06,
    0.08,
    0.10,
    0.12,
    0.15,
    0.20,
)

SCORING_RULE = "family_mean_centroid_margin"
AGGREGATION = "mean_cosine_to_family_centroids"
PRECISION_FLOOR_FOR_DEFENSIBLE = 0.90


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("cosine requires equal-length vectors")
    return float(sum(a * b for a, b in zip(left, right)))


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0.0:
        raise ValueError("cannot L2-normalise a zero vector")
    return [float(x) / norm for x in vector]


def mean_vector(vectors: Sequence[Sequence[float]]) -> list[float]:
    if not vectors:
        raise ValueError("cannot average an empty vector list")
    dim = len(vectors[0])
    acc = [0.0] * dim
    for vector in vectors:
        if len(vector) != dim:
            raise ValueError("cannot average vectors of mixed dimensionality")
        for i, value in enumerate(vector):
            acc[i] += float(value)
    scale = 1.0 / len(vectors)
    return [value * scale for value in acc]


def family_centroid(vectors: Sequence[Sequence[float]]) -> list[float]:
    return l2_normalize(mean_vector(vectors))


def gold_status(row: Mapping[str, Any], act: str) -> str:
    if act in row.get("expected_acts", []):
        return "positive"
    if act in row.get("forbidden_acts", []):
        return "negative"
    return "unscored"


@dataclass(frozen=True)
class FamilyReference:
    family_id: str
    example_ids: tuple[str, ...]
    languages: tuple[str, ...]
    centroid: tuple[float, ...]


@dataclass(frozen=True)
class ActBank:
    act: str
    positive_families: tuple[FamilyReference, ...]
    negative_families: tuple[FamilyReference, ...]

    @property
    def eligible(self) -> bool:
        return bool(self.positive_families)

    @property
    def has_negatives(self) -> bool:
        return bool(self.negative_families)

    def support_report(self) -> dict[str, Any]:
        def _side(families: tuple[FamilyReference, ...]) -> dict[str, Any]:
            languages: dict[str, int] = {}
            example_count = 0
            for family in families:
                example_count += len(family.example_ids)
                for language in family.languages:
                    languages[language] = languages.get(language, 0) + 1
            return {
                "families": len(families),
                "family_ids": [family.family_id for family in families],
                "examples": example_count,
                "languages": dict(sorted(languages.items())),
            }

        positive = _side(self.positive_families)
        negative = _side(self.negative_families)
        flags: list[str] = []
        if positive["families"] == 0:
            flags.append("missing_positive_support")
        elif positive["families"] < 2:
            flags.append("positive_support_rests_on_one_family")
        if negative["families"] == 0:
            flags.append("missing_negative_support")
        elif negative["families"] < 2:
            flags.append("negative_support_rests_on_one_family")
        return {
            "act": self.act,
            "eligible": self.eligible,
            "has_negatives": self.has_negatives,
            "positive": positive,
            "negative": negative,
            "flags": flags,
        }


@dataclass(frozen=True)
class PrototypeBank:
    acts: tuple[str, ...]
    by_act: dict[str, ActBank]
    prototype_example_ids: tuple[str, ...]
    scoring_rule: str = SCORING_RULE
    aggregation: str = AGGREGATION

    def support_report(self) -> dict[str, Any]:
        return {act: self.by_act[act].support_report() for act in self.acts}

    def fingerprint(self) -> str:
        """Stable hash of scoring rule, family membership, and rounded centroids."""
        payload = {
            "scoring_rule": self.scoring_rule,
            "aggregation": self.aggregation,
            "prototype_example_ids": list(self.prototype_example_ids),
            "acts": [],
        }
        for act in self.acts:
            act_bank = self.by_act[act]
            payload["acts"].append(
                {
                    "act": act,
                    "positive": [
                        {
                            "family_id": family.family_id,
                            "example_ids": list(family.example_ids),
                            "languages": list(family.languages),
                            "centroid": [round(value, 8) for value in family.centroid],
                        }
                        for family in act_bank.positive_families
                    ],
                    "negative": [
                        {
                            "family_id": family.family_id,
                            "example_ids": list(family.example_ids),
                            "languages": list(family.languages),
                            "centroid": [round(value, 8) for value in family.centroid],
                        }
                        for family in act_bank.negative_families
                    ],
                }
            )
        return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _sorted_unique(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(set(values)))


def build_prototype_bank(
    prototype_rows: Sequence[Mapping[str, Any]],
    vectors_by_id: Mapping[str, Sequence[float]],
    *,
    acts: Sequence[str] = ACTS,
) -> PrototypeBank:
    """Construct a deterministic prototype bank from the prototype role only."""
    if any(row.get("data_role") != "prototype" for row in prototype_rows):
        raise ValueError("prototype bank may only be built from data_role=prototype")
    if any(str(row.get("scenario_family_id", "")).startswith("FD") for row in prototype_rows):
        raise ValueError("final diagnostic rows cannot enter the prototype bank")

    ordered_rows = sorted(
        prototype_rows,
        key=lambda row: (row["scenario_family_id"], row["example_id"]),
    )
    by_act: dict[str, ActBank] = {}
    for act in acts:
        positive_groups: dict[str, list[Mapping[str, Any]]] = {}
        negative_groups: dict[str, list[Mapping[str, Any]]] = {}
        for row in ordered_rows:
            family = row["scenario_family_id"]
            if act in row.get("expected_acts", []):
                positive_groups.setdefault(family, []).append(row)
            if act in row.get("forbidden_acts", []):
                negative_groups.setdefault(family, []).append(row)

        def _references(groups: dict[str, list[Mapping[str, Any]]]) -> tuple[FamilyReference, ...]:
            refs: list[FamilyReference] = []
            for family_id in sorted(groups):
                members = sorted(groups[family_id], key=lambda row: row["example_id"])
                missing = [row["example_id"] for row in members if row["example_id"] not in vectors_by_id]
                if missing:
                    raise KeyError(f"missing prototype vectors: {missing}")
                centroid = family_centroid([vectors_by_id[row["example_id"]] for row in members])
                refs.append(
                    FamilyReference(
                        family_id=family_id,
                        example_ids=tuple(row["example_id"] for row in members),
                        languages=_sorted_unique(row["language"] for row in members),
                        centroid=tuple(centroid),
                    )
                )
            return tuple(refs)

        by_act[act] = ActBank(
            act=act,
            positive_families=_references(positive_groups),
            negative_families=_references(negative_groups),
        )

    return PrototypeBank(
        acts=tuple(acts),
        by_act=by_act,
        prototype_example_ids=tuple(row["example_id"] for row in ordered_rows),
    )


def _mean_cosine(vector: Sequence[float], families: Sequence[FamilyReference]) -> float | None:
    if not families:
        return None
    return float(sum(cosine(vector, family.centroid) for family in families) / len(families))


def score_vector_against_bank(
    vector: Sequence[float],
    bank: PrototypeBank,
) -> dict[str, dict[str, Any]]:
    """Return per-act similarities and the ranking score."""
    per_act: dict[str, dict[str, Any]] = {}
    for act in bank.acts:
        act_bank = bank.by_act[act]
        pos_sim = _mean_cosine(vector, act_bank.positive_families)
        neg_sim = _mean_cosine(vector, act_bank.negative_families)
        if pos_sim is None:
            score = None
            score_kind = "ineligible_missing_positives"
        elif neg_sim is None:
            score = pos_sim
            score_kind = "positive_similarity_only"
        else:
            score = pos_sim - neg_sim
            score_kind = "margin"
        per_act[act] = {
            "pos_sim": pos_sim,
            "neg_sim": neg_sim,
            "score": score,
            "score_kind": score_kind,
            "eligible": act_bank.eligible,
        }
    return per_act


def predict_acts(
    per_act_scores: Mapping[str, Mapping[str, Any]],
    threshold: float,
    *,
    acts: Sequence[str] = ACTS,
) -> list[str]:
    predicted: list[str] = []
    for act in acts:
        payload = per_act_scores[act]
        if not payload["eligible"] or payload["score"] is None:
            continue
        if float(payload["score"]) >= threshold:
            predicted.append(act)
    return predicted


def evaluate_predictions(
    rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
    *,
    acts: Sequence[str] = ACTS,
) -> dict[str, Any]:
    """Evaluate independent act decisions under the A2 scored-pair contract.

    A (example, act) pair is scored only when the act is expected or forbidden.
    Unscored extras are reported separately and do not enter TP/FP/FN.
    """
    per_act = {
        act: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "unscored_extra": 0, "support": 0}
        for act in acts
    }
    family_fp: dict[str, set[str]] = {}
    family_fn: dict[str, set[str]] = {}
    multi_label_exact = 0
    label_set_exact = 0
    multi_label_total = 0
    predicted_label_count = 0
    insufficiency_overclaim = 0

    for row in rows:
        example_id = row["example_id"]
        family = row["scenario_family_id"]
        predicted = list(predicted_by_id.get(example_id, []))
        predicted_set = set(predicted)
        predicted_label_count += len(predicted)
        expected = set(row.get("expected_acts", []))
        forbidden = set(row.get("forbidden_acts", []))
        if row.get("expected_verdict") == "INSUFFICIENT_EVIDENCE" and predicted_set:
            insufficiency_overclaim += 1
        scored = expected | forbidden
        predicted_scored = predicted_set & scored
        if predicted_scored == expected:
            multi_label_exact += 1
        if predicted_set == expected:
            label_set_exact += 1
        multi_label_total += 1

        for act in acts:
            status = gold_status(row, act)
            fired = act in predicted_set
            if status == "unscored":
                if fired:
                    per_act[act]["unscored_extra"] += 1
                continue
            if status == "positive":
                per_act[act]["support"] += 1
                if fired:
                    per_act[act]["tp"] += 1
                else:
                    per_act[act]["fn"] += 1
                    family_fn.setdefault(family, set()).add(act)
            elif status == "negative":
                if fired:
                    per_act[act]["fp"] += 1
                    family_fp.setdefault(family, set()).add(act)
                else:
                    per_act[act]["tn"] += 1

    def _prf(tp: int, fp: int, fn: int) -> dict[str, float | None]:
        if tp == 0 and fp == 0 and fn == 0:
            return {"precision": None, "recall": None, "f1": None}
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        return {"precision": precision, "recall": recall, "f1": f1}

    per_act_out: dict[str, Any] = {}
    f1s: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    total_tp = total_fp = total_fn = 0
    for act in acts:
        stats = per_act[act]
        prf = _prf(stats["tp"], stats["fp"], stats["fn"])
        per_act_out[act] = {**stats, **prf}
        total_tp += stats["tp"]
        total_fp += stats["fp"]
        total_fn += stats["fn"]
        if prf["f1"] is not None and (stats["support"] > 0 or stats["fp"] > 0):
            f1s.append(prf["f1"])
        if prf["precision"] is not None and (stats["support"] > 0 or stats["fp"] > 0):
            precisions.append(prf["precision"])
        if prf["recall"] is not None and stats["support"] > 0:
            recalls.append(prf["recall"])

    return {
        "examples": len(rows),
        "macro_precision": sum(precisions) / len(precisions) if precisions else None,
        "macro_recall": sum(recalls) / len(recalls) if recalls else None,
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
        "per_act": per_act_out,
        "family_fp_count": len(family_fp),
        "family_fn_count": len(family_fn),
        "family_fp": {family: sorted(acts_) for family, acts_ in sorted(family_fp.items())},
        "family_fn": {family: sorted(acts_) for family, acts_ in sorted(family_fn.items())},
        "scored_multilabel_exact_match": multi_label_exact / multi_label_total if multi_label_total else None,
        "label_set_exact_match": label_set_exact / multi_label_total if multi_label_total else None,
        "mean_predicted_labels": predicted_label_count / len(rows) if rows else None,
        "unscored_extra_total": sum(per_act[act]["unscored_extra"] for act in acts),
        "insufficiency_overclaim": insufficiency_overclaim,
    }


def select_shared_threshold(grid_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Choose one shared threshold from a predeclared grid.

    Precision-first rule, frozen before error inspection:

    1. Prefer candidates with zero definite false positives (forbidden-act fires).
    2. Else prefer candidates with macro-precision >= 0.90.
    3. Among remaining candidates, maximise macro-F1, then recall, then
       minimise unscored extra predictions.
    4. Break remaining ties toward the higher (more conservative) threshold.

    If step 1 and 2 are empty, the selected threshold is reported as
    not defensible even if a number is still returned for documentation.
    """
    if not grid_results:
        raise ValueError("threshold grid is empty")

    def _key(row: Mapping[str, Any]) -> tuple[float, float, int, float]:
        return (
            float(row["macro_f1"] or 0.0),
            float(row["macro_recall"] or 0.0),
            -int(row.get("unscored_extra_total") or 0),
            float(row["threshold"]),
        )

    zero_fp = [row for row in grid_results if int(row["total_fp"]) == 0]
    high_precision = [
        row
        for row in grid_results
        if row["macro_precision"] is not None
        and float(row["macro_precision"]) >= PRECISION_FLOOR_FOR_DEFENSIBLE
    ]
    if zero_fp:
        selected = max(zero_fp, key=_key)
        defensible = True
        rule = "zero_definite_fp_then_max_macro_f1"
    elif high_precision:
        selected = max(high_precision, key=_key)
        defensible = True
        rule = "macro_precision_floor_then_max_macro_f1"
    else:
        selected = max(grid_results, key=_key)
        defensible = False
        rule = "no_defensible_precision_tradeoff_max_macro_f1_documented_only"

    return {
        "threshold": selected["threshold"],
        "defensible": defensible,
        "rule": rule,
        "selected_metrics": dict(selected),
    }


def evaluate_threshold_grid(
    rows: Sequence[Mapping[str, Any]],
    scores_by_id: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    grid: Sequence[float] = THRESHOLD_GRID,
    acts: Sequence[str] = ACTS,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for threshold in grid:
        predicted_by_id = {
            example_id: predict_acts(per_act, threshold, acts=acts)
            for example_id, per_act in scores_by_id.items()
        }
        metrics = evaluate_predictions(rows, predicted_by_id, acts=acts)
        results.append({"threshold": threshold, **metrics})
    return results


def language_consistency(
    rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Descriptive cross-language agreement within families. Not accuracy."""
    by_family: dict[str, dict[str, list[str]]] = {}
    for row in rows:
        by_family.setdefault(row["scenario_family_id"], {})[row["language"]] = list(
            predicted_by_id.get(row["example_id"], [])
        )
    consistent = 0
    total = 0
    disagreements: list[dict[str, Any]] = []
    for family, by_language in sorted(by_family.items()):
        total += 1
        sets = {language: tuple(preds) for language, preds in sorted(by_language.items())}
        unique = {preds for preds in sets.values()}
        if len(unique) == 1:
            consistent += 1
        else:
            disagreements.append({"scenario_family_id": family, "by_language": sets})
    return {
        "families": total,
        "consistent_families": consistent,
        "disagreement_families": disagreements,
        "note": (
            "French/Dutch rows are unreviewed synthetic translations. Agreement "
            "is consistency, not real-world multilingual accuracy."
        ),
    }


def score_distributions(
    rows: Sequence[Mapping[str, Any]],
    scores_by_id: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    acts: Sequence[str] = ACTS,
) -> dict[str, Any]:
    """Descriptive score ranges. These are ranking margins, not probabilities."""
    by_act: dict[str, dict[str, list[float]]] = {
        act: {"all": [], "positive": [], "negative": [], "unscored": []} for act in acts
    }
    for row in rows:
        per_act = scores_by_id[row["example_id"]]
        for act in acts:
            score = per_act[act]["score"]
            if score is None:
                continue
            value = float(score)
            by_act[act]["all"].append(value)
            by_act[act][gold_status(row, act)].append(value)

    def _summary(values: list[float]) -> dict[str, float | int] | None:
        if not values:
            return None
        ordered = sorted(values)
        return {
            "n": len(ordered),
            "min": ordered[0],
            "max": ordered[-1],
            "mean": sum(ordered) / len(ordered),
        }

    return {
        act: {split: _summary(values) for split, values in splits.items()}
        for act, splits in by_act.items()
    }
