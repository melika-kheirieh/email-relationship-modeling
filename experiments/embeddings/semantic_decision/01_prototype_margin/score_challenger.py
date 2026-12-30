#!/usr/bin/env python3
"""Score the A4 semantic challenger on development data only.

Compares the challenger with the unmodified production `score_acts` function on
the same authored `text` field. This is a development comparison, not a public
calibration result and not a confirmation-set result.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:  # pragma: no cover
    from .embedding_core import DATA_DIR, load_role_rows, write_jsonl
    from .semantic_challenger import (
        ACTS,
        evaluate_predictions,
        language_consistency,
        score_distributions,
    )
except ImportError:  # pragma: no cover
    from embedding_core import DATA_DIR, load_role_rows, write_jsonl
    from semantic_challenger import (
        ACTS,
        evaluate_predictions,
        language_consistency,
        score_distributions,
    )

from submission.src.tone import score_acts  # noqa: E402


DEFAULT_RUN_DIR = HERE / "runs" / "development"

NEAR_NEGATIVE_FOCUS = {
    "DV03_complaint_fee_note_without_escalation": "ordinary complaint mistaken for ESCALATION",
    "DV06_negated_urgency_release_from_deadline": "status/release language mistaken for ESCALATION or REQUEST",
    "DV07_fyi_filing_window_shift": "status language mistaken for REQUEST",
    "DV08_social_exam_result_personal_news": "personal news mistaken for REQUEST or APPROVAL",
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _round_metric(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def compact_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    per_act = {}
    for act, stats in metrics["per_act"].items():
        per_act[act] = {
            "tp": stats["tp"],
            "fp": stats["fp"],
            "fn": stats["fn"],
            "tn": stats["tn"],
            "support": stats["support"],
            "unscored_extra": stats["unscored_extra"],
            "precision": _round_metric(stats["precision"]),
            "recall": _round_metric(stats["recall"]),
            "f1": _round_metric(stats["f1"]),
        }
    return {
        "examples": metrics["examples"],
        "macro_precision": _round_metric(metrics["macro_precision"]),
        "macro_recall": _round_metric(metrics["macro_recall"]),
        "macro_f1": _round_metric(metrics["macro_f1"]),
        "total_tp": metrics["total_tp"],
        "total_fp": metrics["total_fp"],
        "total_fn": metrics["total_fn"],
        "family_fp_count": metrics["family_fp_count"],
        "family_fn_count": metrics["family_fn_count"],
        "family_fp": metrics["family_fp"],
        "family_fn": metrics["family_fn"],
        "scored_multilabel_exact_match": _round_metric(metrics["scored_multilabel_exact_match"]),
        "label_set_exact_match": _round_metric(metrics["label_set_exact_match"]),
        "mean_predicted_labels": _round_metric(metrics["mean_predicted_labels"]),
        "unscored_extra_total": metrics["unscored_extra_total"],
        "insufficiency_overclaim": metrics["insufficiency_overclaim"],
        "per_act": per_act,
    }


def family_support(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_family: dict[str, dict[str, Any]] = {}
    for row in rows:
        family = row["scenario_family_id"]
        entry = by_family.setdefault(
            family,
            {
                "examples": 0,
                "languages": [],
                "expected_acts": list(row.get("expected_acts", [])),
                "forbidden_acts": list(row.get("forbidden_acts", [])),
                "act_polarity": row.get("act_polarity"),
            },
        )
        entry["examples"] += 1
        if row["language"] not in entry["languages"]:
            entry["languages"].append(row["language"])
    return by_family


def case_table(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        per_act = record.get("per_act") or {}
        compact_scores = {
            act: {
                "pos_sim": None if payload["pos_sim"] is None else round(payload["pos_sim"], 4),
                "neg_sim": None if payload["neg_sim"] is None else round(payload["neg_sim"], 4),
                "score": None if payload["score"] is None else round(payload["score"], 4),
                "score_kind": payload["score_kind"],
            }
            for act, payload in per_act.items()
        }
        rows.append(
            {
                "example_id": record["example_id"],
                "scenario_family_id": record["scenario_family_id"],
                "language": record["language"],
                "expected_acts": record["expected_acts"],
                "forbidden_acts": record["forbidden_acts"],
                "predicted_acts": record["predicted_acts"],
                "prediction_reason": record["prediction_reason"],
                "per_act": compact_scores,
            }
        )
    return rows


def representative_cases(records: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    successes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    near_negative_failures: list[dict[str, Any]] = []
    for record in records:
        if record["language"] != "en":
            continue
        expected = set(record["expected_acts"])
        forbidden = set(record["forbidden_acts"])
        predicted = set(record["predicted_acts"])
        missed = expected - predicted
        hit_forbidden = bool(predicted & forbidden)
        item = {
            "example_id": record["example_id"],
            "scenario_family_id": record["scenario_family_id"],
            "expected_acts": record["expected_acts"],
            "forbidden_acts": record["forbidden_acts"],
            "predicted_acts": record["predicted_acts"],
            "prediction_reason": record["prediction_reason"],
        }
        if expected and not missed and not hit_forbidden:
            successes.append(item)
        if missed or hit_forbidden:
            failures.append(item)
        focus = NEAR_NEGATIVE_FOCUS.get(record["scenario_family_id"])
        if focus and (hit_forbidden or (not expected and predicted)):
            near_negative_failures.append({**item, "pattern": focus})
    return {
        "successes": successes,
        "failures": failures,
        "near_negative_failures": near_negative_failures,
    }


def disagreement_patterns(
    records: Sequence[Mapping[str, Any]],
    baseline_by_id: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Candidate observations for a later hybrid. Not a routing policy."""
    semantic_only: dict[str, int] = defaultdict(int)
    baseline_only: dict[str, int] = defaultdict(int)
    both_fp: dict[str, int] = defaultdict(int)
    examples: list[dict[str, Any]] = []
    for record in records:
        if record["language"] != "en":
            continue
        predicted = set(record["predicted_acts"])
        baseline = set(baseline_by_id[record["example_id"]])
        expected = set(record["expected_acts"])
        forbidden = set(record["forbidden_acts"])
        for act in ACTS:
            in_sem = act in predicted
            in_base = act in baseline
            if in_sem == in_base:
                if in_sem and act in forbidden:
                    both_fp[act] += 1
                continue
            if in_sem and not in_base:
                semantic_only[act] += 1
            if in_base and not in_sem:
                baseline_only[act] += 1
        if predicted != baseline:
            examples.append(
                {
                    "example_id": record["example_id"],
                    "scenario_family_id": record["scenario_family_id"],
                    "expected_acts": record["expected_acts"],
                    "forbidden_acts": record["forbidden_acts"],
                    "semantic": record["predicted_acts"],
                    "baseline": sorted(baseline),
                    "semantic_recovers_expected": sorted(expected & predicted - baseline),
                    "semantic_forbidden": sorted(forbidden & predicted),
                    "baseline_recovers_expected": sorted(expected & baseline - predicted),
                    "baseline_forbidden": sorted(forbidden & baseline),
                }
            )
    return {
        "semantic_only_act_counts": dict(semantic_only),
        "baseline_only_act_counts": dict(baseline_only),
        "both_forbidden_act_counts": dict(both_fp),
        "english_disagreements": examples,
        "note": (
            "These patterns may inform at most one hybrid policy in A5. "
            "A4 does not implement or evaluate a hybrid."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()

    records = load_jsonl(args.run_dir / "development_scores.jsonl")
    run_report = load_json(args.run_dir / "challenger_run.json")
    grid_results = load_json(args.run_dir / "threshold_grid.json")
    bank_report = load_json(args.run_dir / "prototype_bank.json")
    development_rows = load_role_rows(DATA_DIR, roles=("development",))
    development_by_id = {row["example_id"]: row for row in development_rows}

    predicted_by_id = {record["example_id"]: record["predicted_acts"] for record in records}
    semantic_metrics = evaluate_predictions(development_rows, predicted_by_id)

    baseline_by_id: dict[str, list[str]] = {}
    baseline_notes = {
        "adapter": "submission.src.tone.score_acts",
        "input": "A2 authored text field only",
        "headers_present": False,
        "thread_context_present": False,
        "disclosure": (
            "Development examples are body-only authored snippets. The production "
            "baseline is applied to that same text and is not modified. Chase-count "
            "or header-audience escalation cues cannot fire here because that "
            "context is absent. Alignment is therefore body-text act scoring, not "
            "full production-message equivalence."
        ),
    }
    for row in development_rows:
        baseline_by_id[row["example_id"]] = score_acts(row["text"])
    baseline_metrics = evaluate_predictions(development_rows, baseline_by_id)

    scores_by_id = {
        record["example_id"]: record["per_act"]
        for record in records
        if record.get("per_act") is not None
    }
    distributions = score_distributions(
        [row for row in development_rows if row["example_id"] in scores_by_id],
        scores_by_id,
    )
    representatives = representative_cases(records)
    consistency = language_consistency(development_rows, predicted_by_id)

    evaluation = {
        "experiment_id": "embedding-v1",
        "block": "A4",
        "split": "development_only",
        "score_is_probability": False,
        "selected_threshold": run_report["scoring"]["selected_threshold"],
        "threshold_defensible": run_report["scoring"]["selection"]["defensible"],
        "threshold_rule": run_report["scoring"]["selection"]["rule"],
        "threshold_grid": run_report["scoring"]["threshold_grid"],
        "scoring_formula": run_report["scoring"]["formula"],
        "prototype_support": bank_report["support"],
        "family_support": family_support(development_rows),
        "semantic_challenger": compact_metrics(semantic_metrics),
        "deterministic_baseline": compact_metrics(baseline_metrics),
        "baseline_notes": baseline_notes,
        "threshold_grid_metrics": [
            {
                "threshold": row["threshold"],
                "macro_precision": _round_metric(row["macro_precision"]),
                "macro_recall": _round_metric(row["macro_recall"]),
                "macro_f1": _round_metric(row["macro_f1"]),
                "total_tp": row["total_tp"],
                "total_fp": row["total_fp"],
                "total_fn": row["total_fn"],
                "family_fp_count": row["family_fp_count"],
                "family_fn_count": row["family_fn_count"],
                "unscored_extra_total": row["unscored_extra_total"],
                "per_act": {
                    act: {"tp": stats["tp"], "fp": stats["fp"], "fn": stats["fn"]}
                    for act, stats in row["per_act"].items()
                },
            }
            for row in grid_results
        ],
        "score_distributions": distributions,
        "language_consistency": consistency,
        "representatives": representatives,
        "hybrid_observations_not_implemented": disagreement_patterns(records, baseline_by_id),
        "cases": case_table(records),
        "no_confirmation_set_scored": True,
        "no_public_calibration_used": True,
    }

    eval_path = args.run_dir / "evaluation.json"
    cases_path = args.run_dir / "development_predictions.jsonl"
    eval_path.write_text(json.dumps(evaluation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_jsonl(
        cases_path,
        [
            {
                **record,
                "baseline_acts": baseline_by_id[record["example_id"]],
                "gold_text": development_by_id[record["example_id"]]["text"],
            }
            for record in records
        ],
    )
    print(json.dumps(
        {
            "selected_threshold": evaluation["selected_threshold"],
            "defensible": evaluation["threshold_defensible"],
            "semantic_macro_f1": evaluation["semantic_challenger"]["macro_f1"],
            "semantic_macro_precision": evaluation["semantic_challenger"]["macro_precision"],
            "semantic_macro_recall": evaluation["semantic_challenger"]["macro_recall"],
            "baseline_macro_f1": evaluation["deterministic_baseline"]["macro_f1"],
            "baseline_macro_precision": evaluation["deterministic_baseline"]["macro_precision"],
            "baseline_macro_recall": evaluation["deterministic_baseline"]["macro_recall"],
            "output": str(eval_path),
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
