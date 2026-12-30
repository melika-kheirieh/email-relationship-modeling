"""Identical prototype-centroid classifier for every embedding-v2 candidate.

Standard library only. The score form is the same for every act and every
model. There is no FYI `pos_sim`-only fallback: missing negative support
makes the comparison INCONCLUSIVE.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Iterable, Mapping, Sequence

try:  # pragma: no cover
    from .embedding_core import ACTS
    from .policy import (
        CLEAR_SEPARATION_GAP,
        COLLAPSE_FAMILY_FRACTION,
        MODEL_SCREEN_ROLE,
        PRECISION_FLOOR_FOR_DEFENSIBLE,
        PREFERRED_PRECISION_FLOOR,
        PROTOTYPE_SUPPORT_ADEQUATE,
        PROTOTYPE_SUPPORT_INCONCLUSIVE,
        SCREENING_FALLBACK_BETA,
        THRESHOLD_DEV_ROLE,
        THRESHOLD_GRID,
        THRESHOLD_GRID_GENERATION_RULE,
        evaluate_candidate_status,
        fbeta_score,
        group_by_family,
        select_threshold_from_grid,
        unique_root,
    )
except ImportError:  # pragma: no cover
    from embedding_core import ACTS
    from policy import (
        CLEAR_SEPARATION_GAP,
        COLLAPSE_FAMILY_FRACTION,
        MODEL_SCREEN_ROLE,
        PRECISION_FLOOR_FOR_DEFENSIBLE,
        PREFERRED_PRECISION_FLOOR,
        PROTOTYPE_SUPPORT_ADEQUATE,
        PROTOTYPE_SUPPORT_INCONCLUSIVE,
        SCREENING_FALLBACK_BETA,
        THRESHOLD_DEV_ROLE,
        THRESHOLD_GRID,
        THRESHOLD_GRID_GENERATION_RULE,
        evaluate_candidate_status,
        fbeta_score,
        group_by_family,
        select_threshold_from_grid,
        unique_root,
    )


SCORING_FORMULA = "mean_pos_family_centroid_cosine - mean_neg_family_centroid_cosine"
SCORING_RULE = "family_mean_centroid_margin"
AGGREGATION = "mean_cosine_to_family_centroids"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """True cosine via explicit L2 re-normalization, then dot.

    RUNTIME NUMERICAL CORRECTNESS FIX: the previous implementation was a raw
    dot product. That is true cosine only when both vectors are perfectly
    unit-normalized. Phase A Qwen vectors have stored L2 norms in
    approximately [0.9977, 1.0027]; E5 norms are effectively 1.0. Raw dots
    would therefore inherit model-specific norm drift and would not be
    scientifically comparable. Semantic representation, pooling, and stored
    model outputs are unchanged: only the similarity arithmetic is corrected.
    """
    if len(left) != len(right):
        raise ValueError("cosine requires equal-length vectors")
    left_n = l2_normalize(left)
    right_n = l2_normalize(right)
    return float(sum(a * b for a, b in zip(left_n, right_n)))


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
    if act in row.get("ambiguous_acts", []):
        return "unscored"
    return "unscored"


def english_root_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Independent evidence unit: one English (or unique) root per family."""
    roots: list[Mapping[str, Any]] = []
    for family_id, members in group_by_family(rows).items():
        root = unique_root(members)
        language = root.get("language")
        if language not in {None, "en"}:
            raise ValueError(f"{family_id} root is language={language}, not English")
        roots.append(root)
    return roots


def prototype_support_status(prototype_rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    support = {act: {"positive": set(), "negative": set()} for act in ACTS}
    for row in prototype_rows:
        family = row["scenario_family_id"]
        for act in row.get("expected_acts") or []:
            support[act]["positive"].add(family)
        for act in row.get("forbidden_acts") or []:
            support[act]["negative"].add(family)
    report: dict[str, dict[str, Any]] = {}
    for act in ACTS:
        n_pos = len(support[act]["positive"])
        n_neg = len(support[act]["negative"])
        status = (
            PROTOTYPE_SUPPORT_ADEQUATE
            if n_pos >= 2 and n_neg >= 2
            else PROTOTYPE_SUPPORT_INCONCLUSIVE
        )
        report[act] = {
            "status": status,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "positive_families": sorted(support[act]["positive"]),
            "negative_families": sorted(support[act]["negative"]),
        }
    return report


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
        return bool(self.positive_families) and bool(self.negative_families)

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

        flags: list[str] = []
        if not self.positive_families:
            flags.append("missing_positive_support")
        elif len(self.positive_families) < 2:
            flags.append("positive_support_rests_on_one_family")
        if not self.negative_families:
            flags.append("missing_negative_support")
        elif len(self.negative_families) < 2:
            flags.append("negative_support_rests_on_one_family")
        return {
            "act": self.act,
            "eligible": self.eligible,
            "positive": _side(self.positive_families),
            "negative": _side(self.negative_families),
            "flags": flags,
        }


@dataclass(frozen=True)
class PrototypeBank:
    acts: tuple[str, ...]
    by_act: dict[str, ActBank]
    prototype_example_ids: tuple[str, ...]
    scoring_rule: str = SCORING_RULE
    scoring_formula: str = SCORING_FORMULA
    aggregation: str = AGGREGATION

    def support_report(self) -> dict[str, Any]:
        return {act: self.by_act[act].support_report() for act in self.acts}

    def require_balanced_support(self) -> None:
        missing = [
            act
            for act in self.acts
            if not self.by_act[act].positive_families or not self.by_act[act].negative_families
        ]
        if missing:
            raise ValueError(
                "INCONCLUSIVE: identical margin scoring requires positive and "
                f"negative prototype families for every act; missing {missing}"
            )

    def fingerprint(self) -> str:
        payload = {
            "scoring_rule": self.scoring_rule,
            "scoring_formula": self.scoring_formula,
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
    require_balanced: bool = True,
) -> PrototypeBank:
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

    bank = PrototypeBank(
        acts=tuple(acts),
        by_act=by_act,
        prototype_example_ids=tuple(row["example_id"] for row in ordered_rows),
    )
    if require_balanced:
        bank.require_balanced_support()
    return bank


def _mean_cosine(vector: Sequence[float], families: Sequence[FamilyReference]) -> float | None:
    if not families:
        return None
    return float(sum(cosine(vector, family.centroid) for family in families) / len(families))


def score_vector_against_bank(
    vector: Sequence[float],
    bank: PrototypeBank,
) -> dict[str, dict[str, Any]]:
    per_act: dict[str, dict[str, Any]] = {}
    for act in bank.acts:
        act_bank = bank.by_act[act]
        pos_sim = _mean_cosine(vector, act_bank.positive_families)
        neg_sim = _mean_cosine(vector, act_bank.negative_families)
        if pos_sim is None or neg_sim is None:
            score = None
            score_kind = "ineligible_missing_bank"
        else:
            score = pos_sim - neg_sim
            score_kind = "margin"
        per_act[act] = {
            "pos_sim": pos_sim,
            "neg_sim": neg_sim,
            "score": score,
            "score_kind": score_kind,
            "eligible": act_bank.eligible,
            "formula": SCORING_FORMULA,
        }
    kinds = {payload["score_kind"] for payload in per_act.values()}
    if kinds != {"margin"}:
        raise ValueError(
            "INCONCLUSIVE: not every act used the identical margin score form; "
            f"observed {sorted(kinds)}"
        )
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
    per_act = {
        act: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "unscored_extra": 0,
            "ambiguous_excluded": 0,
            "support": 0,
        }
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
        ambiguous = set(row.get("ambiguous_acts", []))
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
                if act in ambiguous:
                    per_act[act]["ambiguous_excluded"] += 1
                elif fired:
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
            return {"precision": None, "recall": None, "f1": None, "f0_5": None}
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "f0_5": fbeta_score(precision, recall, beta=SCREENING_FALLBACK_BETA),
        }

    per_act_out: dict[str, Any] = {}
    f1s: list[float] = []
    f05s: list[float] = []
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
            if prf["f0_5"] is not None:
                f05s.append(prf["f0_5"])
        if prf["precision"] is not None and (stats["support"] > 0 or stats["fp"] > 0):
            precisions.append(prf["precision"])
        if prf["recall"] is not None and stats["support"] > 0:
            recalls.append(prf["recall"])

    return {
        "examples": len(rows),
        "aggregation": "row_level_supplementary",
        "macro_precision": sum(precisions) / len(precisions) if precisions else None,
        "macro_recall": sum(recalls) / len(recalls) if recalls else None,
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "macro_f0_5": sum(f05s) / len(f05s) if f05s else None,
        "fbeta_beta": SCREENING_FALLBACK_BETA,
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
        "ambiguous_excluded_total": sum(per_act[act]["ambiguous_excluded"] for act in acts),
        "insufficiency_overclaim": insufficiency_overclaim,
    }


def evaluate_predictions_family_level(
    rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
    *,
    acts: Sequence[str] = ACTS,
) -> dict[str, Any]:
    roots = english_root_rows(rows)
    metrics = evaluate_predictions(roots, predicted_by_id, acts=acts)
    metrics["aggregation"] = "english_root_family_level"
    metrics["family_count"] = len(roots)
    metrics["note"] = (
        "Primary metrics use one English root per family. Translations are not "
        "independent evidence and must not dominate threshold or model selection."
    )
    return metrics


def collapse_acts_for_predictions(
    rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
    *,
    acts: Sequence[str] = ACTS,
    collapse_family_fraction: float = COLLAPSE_FAMILY_FRACTION,
) -> dict[str, Any]:
    roots = english_root_rows(rows)
    n = len(roots)
    collapse_acts: list[str] = []
    coverage: dict[str, float | None] = {}
    coverage_counts: dict[str, int] = {}
    for act in acts:
        fired = sum(1 for row in roots if act in set(predicted_by_id.get(row["example_id"], [])))
        coverage_counts[act] = fired
        fraction = (fired / n) if n else None
        coverage[act] = fraction
        if n and fraction is not None and fraction >= collapse_family_fraction:
            collapse_acts.append(act)
    return {
        "independent_families": n,
        "collapse_family_fraction": collapse_family_fraction,
        "collapse_acts": collapse_acts,
        "collapsed": bool(collapse_acts),
        "prediction_coverage_families": coverage_counts,
        "prediction_coverage_fraction": coverage,
    }


def select_shared_threshold(grid_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Amended development-only selector. Identical for every model key."""
    return select_threshold_from_grid(grid_results)


def evaluate_threshold_grid(
    rows: Sequence[Mapping[str, Any]],
    scores_by_id: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    grid: Sequence[float] = THRESHOLD_GRID,
    acts: Sequence[str] = ACTS,
    family_level: bool = True,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for threshold in grid:
        predicted_by_id = {
            example_id: predict_acts(per_act, threshold, acts=acts)
            for example_id, per_act in scores_by_id.items()
        }
        metrics = (
            evaluate_predictions_family_level(rows, predicted_by_id, acts=acts)
            if family_level
            else evaluate_predictions(rows, predicted_by_id, acts=acts)
        )
        recoveries = family_level_useful_recoveries(rows, predicted_by_id)
        collapse = collapse_acts_for_predictions(rows, predicted_by_id, acts=acts)
        recovery_acts = recoveries.get("useful_recoveries") or []
        useful_acts = sorted(
            {
                act
                for item in recovery_acts
                for act in (item.get("expected_acts") or [])
            }
        )
        results.append(
            {
                "threshold": threshold,
                **metrics,
                "useful_recovery_count": recoveries["useful_recovery_count"],
                "useful_recovery_acts": useful_acts,
                "collapse_acts": collapse["collapse_acts"],
                "collapsed": collapse["collapsed"],
                "prediction_coverage_fraction": collapse["prediction_coverage_fraction"],
            }
        )
    return results


def refuse_wrong_role_for_threshold(rows: Sequence[Mapping[str, Any]]) -> None:
    roles = {row.get("data_role") for row in rows}
    if MODEL_SCREEN_ROLE in roles:
        raise ValueError("threshold selection must not use model_screen rows")
    if "final" in roles or "final_diagnostic" in roles:
        raise ValueError("threshold selection must not use a confirmation set")
    if roles and roles != {THRESHOLD_DEV_ROLE} and roles != {THRESHOLD_DEV_ROLE, None}:
        illegal = roles - {THRESHOLD_DEV_ROLE, None}
        if illegal:
            raise ValueError(f"threshold selection allows only threshold_dev rows, not {sorted(illegal)}")


def refuse_wrong_role_for_model_selection(rows: Sequence[Mapping[str, Any]]) -> None:
    roles = {row.get("data_role") for row in rows}
    if THRESHOLD_DEV_ROLE in roles:
        raise ValueError("model selection must not use threshold_dev as screen evidence")
    if "development" in roles:
        raise ValueError("development is not an active model-selection role")
    if "final" in roles or "final_diagnostic" in roles:
        raise ValueError("v2 has no final confirmation set")
    illegal = roles - {MODEL_SCREEN_ROLE, None}
    if illegal:
        raise ValueError(f"model selection allows only model_screen rows, not {sorted(illegal)}")


def select_threshold_on_threshold_dev(
    threshold_dev_rows: Sequence[Mapping[str, Any]],
    scores_by_id: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    grid: Sequence[float] = THRESHOLD_GRID,
) -> dict[str, Any]:
    refuse_wrong_role_for_threshold(threshold_dev_rows)
    grid_results = evaluate_threshold_grid(
        threshold_dev_rows,
        scores_by_id,
        grid=grid,
        family_level=True,
    )
    selected = select_shared_threshold(grid_results)
    return {"grid": grid_results, "selection": selected}


def family_summaries_for_selection(
    rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for family_id, members in group_by_family(rows).items():
        root = unique_root(members)
        predicted = list(predicted_by_id.get(root["example_id"], []))
        predicted_set = set(predicted)
        expected = set(root.get("expected_acts") or [])
        forbidden = set(root.get("forbidden_acts") or [])
        definite_fp = sorted(predicted_set & forbidden)
        recovered = bool(expected) and expected <= predicted_set and not definite_fp
        summaries.append(
            {
                "scenario_family_id": family_id,
                "example_id": root["example_id"],
                "expected_acts": sorted(expected),
                "forbidden_acts": sorted(forbidden),
                "predicted_acts": predicted,
                "definite_fp_acts": definite_fp,
                "useful_recovery": recovered,
                "control_gate": root.get("control_gate"),
                "control_type": root.get("control_type"),
            }
        )
    return summaries


def language_consistency_english_decision(
    rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    consistent = 0
    translated_families = 0
    disagreements: list[dict[str, Any]] = []
    for family_id, members in group_by_family(rows).items():
        root = unique_root(members)
        translations = [row for row in members if row.get("is_translation_of")]
        if not translations:
            continue
        translated_families += 1
        english_pred = tuple(predicted_by_id.get(root["example_id"], []))
        by_language = {root.get("language"): english_pred}
        matched = True
        for row in translations:
            pred = tuple(predicted_by_id.get(row["example_id"], []))
            by_language[row["language"]] = pred
            if pred != english_pred:
                matched = False
        if matched:
            consistent += 1
        else:
            disagreements.append({"scenario_family_id": family_id, "by_language": by_language})
    fraction = (consistent / translated_families) if translated_families else None
    return {
        "translated_families": translated_families,
        "consistent_families": consistent,
        "consistent_fraction": fraction,
        "disagreement_families": disagreements,
        "note": (
            "French/Dutch rows are unreviewed synthetic translations. Agreement "
            "is consistency, not real-world multilingual accuracy. Primary "
            "screening decisions use English roots."
        ),
    }


def apply_model_screen_selection(
    model_screen_rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
    prototype_rows: Sequence[Mapping[str, Any]],
    *,
    frozen_threshold: float,
) -> dict[str, Any]:
    refuse_wrong_role_for_model_selection(model_screen_rows)
    summaries = family_summaries_for_selection(model_screen_rows, predicted_by_id)
    consistency = language_consistency_english_decision(model_screen_rows, predicted_by_id)
    support = prototype_support_status(prototype_rows)
    verdict = evaluate_candidate_status(
        family_summaries=summaries,
        language_consistent_fraction=consistency["consistent_fraction"],
        prototype_support=support,
    )
    family_metrics = evaluate_predictions_family_level(model_screen_rows, predicted_by_id)
    row_metrics = evaluate_predictions(model_screen_rows, predicted_by_id)
    return {
        "frozen_threshold": frozen_threshold,
        "status": verdict["status"],
        "selection": verdict,
        "family_metrics": family_metrics,
        "row_metrics_supplementary": row_metrics,
        "language_consistency": consistency,
        "prototype_support": support,
        "note": (
            "Macro-F1 rank is not a selection rule. Status is PROMISING, DROP, or "
            "INCONCLUSIVE. FR/NL consistency is reported and is not a PROMISING gate. "
            "APPROVAL-specific model_screen evidence is INCONCLUSIVE."
        ),
    }


def language_consistency(
    rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    return language_consistency_english_decision(rows, predicted_by_id)


def family_level_useful_recoveries(
    rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Independent-family recoveries. Translations of one root count once."""
    summaries = family_summaries_for_selection(rows, predicted_by_id)
    n_families = len(summaries)
    predicted_on_all = [
        act
        for act in ACTS
        if n_families and all(act in set(item.get("predicted_acts") or []) for item in summaries)
    ]
    recoveries = [
        {
            "scenario_family_id": item["scenario_family_id"],
            "expected_acts": item["expected_acts"],
        }
        for item in summaries
        if item["useful_recovery"]
    ]
    useful = list(recoveries)
    forbidden_failures = [
        {
            "scenario_family_id": item["scenario_family_id"],
            "forbidden_acts": item["forbidden_acts"],
            "fired_forbidden": item["definite_fp_acts"],
        }
        for item in summaries
        if item["definite_fp_acts"]
    ]
    return {
        "independent_families": n_families,
        "raw_majority_recoveries": recoveries,
        "useful_recoveries": useful,
        "useful_recovery_count": len(useful),
        "forbidden_failures": forbidden_failures,
        "near_negative_failures": forbidden_failures,
        "acts_predicted_on_every_family": predicted_on_all,
        "aggregation": "english_root_family_level",
        "note": (
            "Translations of one root count once. Collapse is reported as "
            "acts_predicted_on_every_family; PROMISING/DROP uses policy.py, not this helper."
        ),
    }
