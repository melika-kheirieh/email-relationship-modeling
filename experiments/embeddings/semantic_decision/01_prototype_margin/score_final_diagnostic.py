#!/usr/bin/env python3
"""Score the frozen A5 confirmation run on the final diagnostic.

Uses the A2 expected/forbidden contract. Translations are summarised by
independent scenario family. The aligned comparator is unmodified
`score_acts` on the same authored `text` field. Public calibration is a
separate guard and is not mixed into these numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:  # pragma: no cover
    from .a5_freeze import family_summaries, mark_genuine_useful
    from .embedding_core import DATA_DIR, load_role_rows, write_jsonl
    from .score_challenger import compact_metrics, load_json, load_jsonl
    from .semantic_challenger import (
        evaluate_predictions,
        language_consistency,
        score_distributions,
    )
except ImportError:  # pragma: no cover
    from a5_freeze import family_summaries, mark_genuine_useful
    from embedding_core import DATA_DIR, load_role_rows, write_jsonl
    from score_challenger import compact_metrics, load_json, load_jsonl
    from semantic_challenger import (
        evaluate_predictions,
        language_consistency,
        score_distributions,
    )

from submission.src.tone import score_acts  # noqa: E402


DEFAULT_RUN_DIR = HERE / "runs" / "final_diagnostic"

TAXONOMY_BY_FAMILY = {
    "FD01_explicit_request_registry_upload": "indirect_or_explicit_request",
    "FD02_indirect_request_insurer_confirmation": "indirect_request",
    "FD03_conditional_approval_budget_cap": "approval_boundary",
    "FD04_fyi_relocation_notice": "fyi_status",
    "FD05_sympathy_not_apology": "apology_versus_sympathy",
    "FD06_complaint_disbursements_without_escalation": "complaint_versus_escalation",
    "FD07_escalation_department_head_review": "complaint_versus_escalation",
    "FD08_multi_act_apology_and_recheck_request": "multi_act",
    "FD09_short_neutral_position_statement": "social_status_or_control",
    "FD10_insufficient_evidence_greeting_and_signoff_only": "insufficiency_overclaim",
    "FD11_automated_case_acknowledgement_control": "over_claim_control",
    "FD12_calm_reply_above_hostile_quote": "authored_region_control",
    "FD13_social_secondment_walk_invitation": "social_status_or_control",
    "FD14_third_party_criticism_not_sender_complaint": "missing_recipient_directed_intent",
    "FD15_similarity_without_recipient_directed_intent": "topical_similarity_without_intent",
    "FD16_fyi_matter_numbering_change": "fyi_status",
    "FD17_apology_missed_undertaking": "apology_versus_sympathy",
    "FD18_complaint_conduct_in_front_of_client": "complaint_versus_escalation",
    "FD19_escalation_final_channel_warning": "complaint_versus_escalation",
}


def english_cases(records: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    wins: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for record in records:
        if record["language"] != "en":
            continue
        expected = set(record["expected_acts"])
        forbidden = set(record["forbidden_acts"])
        predicted = set(record["predicted_acts"])
        item = {
            "example_id": record["example_id"],
            "scenario_family_id": record["scenario_family_id"],
            "expected_verdict": record["expected_verdict"],
            "expected_acts": record["expected_acts"],
            "forbidden_acts": record["forbidden_acts"],
            "predicted_acts": record["predicted_acts"],
            "prediction_reason": record["prediction_reason"],
        }
        missed = expected - predicted
        hit_forbidden = bool(predicted & forbidden)
        if record["expected_verdict"] == "INSUFFICIENT_EVIDENCE":
            if predicted:
                failures.append({**item, "pattern": "insufficiency_overclaim"})
            continue
        if expected and not missed and not hit_forbidden:
            wins.append(item)
        if missed or hit_forbidden:
            failures.append(item)
    return {"english_expected_recoveries": wins, "english_failures": failures}


def taxonomy(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[str]] = {}
    for item in summaries:
        mechanism = TAXONOMY_BY_FAMILY.get(item["scenario_family_id"], "other")
        origin = []
        if item["fyi_on_every_language"] and item["primary_status"] != "useful_candidate":
            origin.append("score_formulation_or_missing_fyi_negatives")
        if item["primary_status"] == "failed":
            origin.append("representation_or_prototype_support")
        if item["primary_status"] == "over_predicted":
            origin.append("thresholding_plus_missing_negatives")
        if not item["cross_language_consistent"]:
            origin.append("cross_language_instability")
        buckets.setdefault(mechanism, []).append(item["scenario_family_id"])
        item["failure_origin_hypotheses"] = origin
    return {
        "by_mechanism_family_ids": {key: sorted(set(value)) for key, value in sorted(buckets.items())},
        "by_mechanism_family_counts": {key: len(set(value)) for key, value in sorted(buckets.items())},
        "note": "Origins are hypotheses for A6. A5 does not patch them.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()

    records = load_jsonl(args.run_dir / "final_scores.jsonl")
    run_report = load_json(args.run_dir / "final_run.json")
    final_rows = load_role_rows(DATA_DIR, roles=("final_diagnostic",))
    final_by_id = {row["example_id"]: row for row in final_rows}

    predicted_by_id = {record["example_id"]: record["predicted_acts"] for record in records}
    semantic_metrics = evaluate_predictions(final_rows, predicted_by_id)

    baseline_by_id = {row["example_id"]: score_acts(row["text"]) for row in final_rows}
    baseline_metrics = evaluate_predictions(final_rows, baseline_by_id)

    scores_by_id = {
        record["example_id"]: record["per_act"]
        for record in records
        if record.get("per_act") is not None
    }
    families = mark_genuine_useful(family_summaries(records))
    genuine = [item["scenario_family_id"] for item in families if item["genuine_useful_recovery"]]
    consistency = language_consistency(final_rows, predicted_by_id)

    evaluation = {
        "experiment_id": "embedding-v1",
        "block": "A5",
        "split": "final_diagnostic_once",
        "score_is_probability": False,
        "hybrid_implemented": False,
        "frozen_threshold": run_report["frozen_threshold"],
        "final_diagnostic_sha256": run_report["inputs"]["final_diagnostic_sha256"],
        "scoring_formula": run_report["scoring"]["formula"],
        "row_metrics_note": (
            "57 rows are translations of 19 families. Use family_summaries for "
            "independent evidence. Do not compare these F1 numbers to public "
            "calibration 0.9362."
        ),
        "semantic_challenger": compact_metrics(semantic_metrics),
        "aligned_deterministic_baseline": compact_metrics(baseline_metrics),
        "baseline_notes": {
            "adapter": "submission.src.tone.score_acts",
            "input": "A2 authored text field only",
            "headers_present": False,
            "thread_context_present": False,
            "disclosure": (
                "Final examples are body-only authored snippets designed to avoid "
                "rule-encoded surfaces. A weak lexical baseline on this set is a "
                "selection effect, not proof that embeddings beat production."
            ),
        },
        "family_summaries": families,
        "independent_family_counts": {
            "families": len(families),
            "genuine_useful_recoveries": genuine,
            "genuine_useful_count": len(genuine),
            "over_predicted": [item["scenario_family_id"] for item in families if item["primary_status"] == "over_predicted"],
            "failed": [item["scenario_family_id"] for item in families if item["primary_status"] == "failed"],
            "partially_correct": [item["scenario_family_id"] for item in families if item["primary_status"] == "partially_correct"],
            "cross_language_inconsistent": [
                item["scenario_family_id"] for item in families if not item["cross_language_consistent"]
            ],
            "fyi_on_every_language": [
                item["scenario_family_id"] for item in families if item["fyi_on_every_language"]
            ],
        },
        "language_consistency": consistency,
        "score_distributions": score_distributions(
            [row for row in final_rows if row["example_id"] in scores_by_id],
            scores_by_id,
        ),
        "representatives": english_cases(records),
        "failure_taxonomy": taxonomy(families),
        "no_post_final_tuning": True,
        "public_calibration_not_mixed_into_these_metrics": True,
    }

    eval_path = args.run_dir / "evaluation.json"
    cases_path = args.run_dir / "final_predictions.jsonl"
    eval_path.write_text(json.dumps(evaluation, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_jsonl(
        cases_path,
        [
            {
                **record,
                "baseline_acts": baseline_by_id[record["example_id"]],
                "gold_text": final_by_id[record["example_id"]]["text"],
            }
            for record in records
        ],
    )
    print(json.dumps(
        {
            "frozen_threshold": evaluation["frozen_threshold"],
            "semantic_macro_f1": evaluation["semantic_challenger"]["macro_f1"],
            "semantic_macro_precision": evaluation["semantic_challenger"]["macro_precision"],
            "semantic_total_fp": evaluation["semantic_challenger"]["total_fp"],
            "baseline_macro_f1": evaluation["aligned_deterministic_baseline"]["macro_f1"],
            "genuine_useful_count": evaluation["independent_family_counts"]["genuine_useful_count"],
            "genuine_useful_recoveries": genuine,
            "output": str(eval_path),
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
