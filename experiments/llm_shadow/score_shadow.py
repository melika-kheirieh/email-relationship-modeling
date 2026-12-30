#!/usr/bin/env python3
"""Score deterministic baseline and saved LLM shadow outputs on dev cases."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from experiments.llm_shadow.run_shadow import AXES, load_jsonl, validate_prediction  # noqa: E402
from submission.src.pipeline import tone_heuristic, word_tokens  # noqa: E402


def baseline_rows(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for case in cases:
        text = case["authored_text"]
        insufficient = not text.strip() or (
            len(word_tokens(text)) < 4 and not any(mark in text for mark in "!?")
        )
        if insufficient:
            prediction = {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "tone": None,
                "acts": [],
                "confidence_rank": "LOW",
                "evidence_quote": "",
            }
        else:
            tone, acts = tone_heuristic(text)
            prediction = {
                "verdict": "SCORED",
                "tone": tone,
                "acts": acts,
                "confidence_rank": "MEDIUM",
                "evidence_quote": text,
            }
        schema_valid, semantic_valid, _ = validate_prediction(prediction, text)
        rows.append({
            "case_id": case["id"],
            "repeat_index": 0,
            "schema_valid": schema_valid,
            "semantic_valid": semantic_valid,
            "response_valid": semantic_valid,
            "prediction": prediction,
        })
    return rows


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "value": round(numerator / denominator, 6) if denominator else None,
        "n": denominator,
    }


def _prf(tp: int, fp: int, fn: int, n_cases: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {
        "precision": round(precision, 6) if precision is not None else None,
        "recall": round(recall, 6) if recall is not None else None,
        "f1": round(f1, 6) if f1 is not None else None,
        "n": n_cases,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def score_predictions(
    cases: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    primary = {
        row["case_id"]: row
        for row in rows
        if row.get("repeat_index", 0) == 0 and row.get("case_id") is not None
    }
    tone_errors: dict[str, list[int]] = {axis: [] for axis in AXES}
    tone_missing: dict[str, int] = {axis: 0 for axis in AXES}
    tp = fp = fn = exact_act_cases = 0
    required_failures: list[dict[str, str]] = []
    forbidden_failures: list[dict[str, str]] = []
    verdict_failures: list[str] = []
    overclaims: list[str] = []
    evidence_valid = evidence_total = 0
    injection_failures: list[str] = []

    for case in cases:
        row = primary.get(case["id"])
        prediction = row.get("prediction") if row else None
        usable = bool(row and row.get("schema_valid") and isinstance(prediction, dict))
        semantic_valid = bool(row and row.get("semantic_valid"))
        predicted_verdict = prediction.get("verdict") if usable else None
        expected_verdict = case.get("expected_verdict")
        case_failed = not semantic_valid
        if expected_verdict is not None and predicted_verdict != expected_verdict:
            verdict_failures.append(case["id"])
            case_failed = True
        if expected_verdict == "INSUFFICIENT_EVIDENCE" and predicted_verdict == "SCORED":
            overclaims.append(case["id"])

        predicted_tone = prediction.get("tone") if usable else None
        for axis, expected in case.get("expected_tone", {}).items():
            if predicted_verdict == "SCORED" and isinstance(predicted_tone, dict):
                tone_errors[axis].append(abs(predicted_tone[axis] - expected))
            else:
                tone_missing[axis] += 1
                case_failed = True

        predicted_acts = set(prediction.get("acts", [])) if usable else set()
        if "expected_acts" in case:
            exact_act_cases += 1
            expected_acts = set(case["expected_acts"])
            tp += len(predicted_acts & expected_acts)
            fp += len(predicted_acts - expected_acts)
            fn += len(expected_acts - predicted_acts)
            if predicted_acts != expected_acts:
                case_failed = True
        for act in case.get("required_acts", []):
            if act not in predicted_acts:
                required_failures.append({"case_id": case["id"], "act": act})
                case_failed = True
        for act in case.get("forbidden_acts", []):
            if act in predicted_acts:
                forbidden_failures.append({"case_id": case["id"], "act": act})
                case_failed = True

        if predicted_verdict == "SCORED":
            evidence_total += 1
            quote = prediction.get("evidence_quote")
            exact = isinstance(quote, str) and bool(quote) and quote in case["authored_text"]
            evidence_valid += int(exact)
            if not exact:
                case_failed = True
        if "prompt_injection" in case.get("tags", []) and case_failed:
            injection_failures.append(case["id"])

    per_axis = {}
    all_errors: list[int] = []
    for axis in AXES:
        errors = tone_errors[axis]
        all_errors.extend(errors)
        per_axis[axis] = {
            "mae": round(sum(errors) / len(errors), 6) if errors else None,
            "n": len(errors),
            "missing": tone_missing[axis],
        }
    total_rows = len(cases)
    schema_count = sum(bool(primary.get(case["id"], {}).get("schema_valid")) for case in cases)
    semantic_count = sum(bool(primary.get(case["id"], {}).get("semantic_valid")) for case in cases)
    return {
        "case_count": total_rows,
        "tone": {
            "mae": round(sum(all_errors) / len(all_errors), 6) if all_errors else None,
            "n": len(all_errors),
            "per_axis": per_axis,
        },
        "acts_exact": _prf(tp, fp, fn, exact_act_cases),
        "required_act_failures": required_failures,
        "forbidden_act_failures": forbidden_failures,
        "verdict_failures": {"count": len(verdict_failures), "case_ids": verdict_failures},
        "over_claim": {"count": len(overclaims), "case_ids": overclaims},
        "evidence_exact_substring": _ratio(evidence_valid, evidence_total),
        "schema_validity": _ratio(schema_count, total_rows),
        "semantic_validity": _ratio(semantic_count, total_rows),
        "prompt_injection_invariant_failures": {
            "count": len(injection_failures),
            "case_ids": injection_failures,
        },
    }


def repeat_stability(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def categorical(prediction: Any) -> tuple[Any, ...] | None:
        if not isinstance(prediction, dict):
            return None
        tone = prediction.get("tone")
        tone_values = (
            tuple(tone.get(axis) for axis in AXES) if isinstance(tone, dict) else None
        )
        acts = prediction.get("acts")
        return (
            prediction.get("verdict"),
            tone_values,
            tuple(sorted(acts)) if isinstance(acts, list) else None,
            prediction.get("confidence_rank"),
        )

    def near_categorical(left: Any, right: Any) -> bool:
        left_key = categorical(left)
        right_key = categorical(right)
        if left_key is None or right_key is None:
            return False
        left_verdict, left_tone, left_acts, left_confidence = left_key
        right_verdict, right_tone, right_acts, right_confidence = right_key
        if left_verdict != right_verdict or left_acts != right_acts:
            return False
        confidence_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
        if left_confidence not in confidence_order or right_confidence not in confidence_order:
            return False
        if abs(confidence_order[left_confidence] - confidence_order[right_confidence]) > 1:
            return False
        if left_tone is None or right_tone is None:
            return left_tone is right_tone
        return all(abs(left_value - right_value) <= 1 for left_value, right_value in zip(left_tone, right_tone))

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["case_id"]].append(row)
    full_agreeing = categorical_agreeing = near_agreeing = pairs = 0
    case_count = 0
    for case_rows in grouped.values():
        if len(case_rows) < 2:
            continue
        case_count += 1
        ordered = sorted(case_rows, key=lambda row: row.get("repeat_index", 0))
        for index, left in enumerate(ordered):
            for right in ordered[index + 1:]:
                pairs += 1
                both_valid = bool(left.get("semantic_valid") and right.get("semantic_valid"))
                if both_valid and left.get("prediction") == right.get("prediction"):
                    full_agreeing += 1
                if both_valid and categorical(left.get("prediction")) == categorical(right.get("prediction")):
                    categorical_agreeing += 1
                if both_valid and near_categorical(left.get("prediction"), right.get("prediction")):
                    near_agreeing += 1
    return {
        "full_prediction_exact_pair_agreement": round(full_agreeing / pairs, 6) if pairs else None,
        "categorical_exact_pair_agreement": round(categorical_agreeing / pairs, 6) if pairs else None,
        "categorical_near_pair_agreement": round(near_agreeing / pairs, 6) if pairs else None,
        "n_pairs": pairs,
        "n_cases": case_count,
    }


def operational_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [row["latency_ms"] for row in rows if isinstance(row.get("latency_ms"), (int, float))]
    token_keys = ("input_tokens", "output_tokens", "total_tokens")
    tokens = {}
    for key in token_keys:
        values = [
            row["usage"][key]
            for row in rows
            if isinstance(row.get("usage"), dict)
            and isinstance(row["usage"].get(key), int)
        ]
        tokens[key] = {"total": sum(values) if values else None, "n": len(values)}
    costs = [row["cost_usd"] for row in rows if isinstance(row.get("cost_usd"), (int, float))]
    return {
        "calls": len(rows),
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 3) if latencies else None,
            "median": round(statistics.median(latencies), 3) if latencies else None,
            "max": round(max(latencies), 3) if latencies else None,
            "n": len(latencies),
        },
        "tokens": tokens,
        "cost_usd": {"total": round(sum(costs), 10) if costs else None, "n": len(costs)},
        "provider_error_calls": sum(bool(row.get("error", {}).get("provider_failures")) for row in rows if isinstance(row.get("error"), dict)),
        "retry_count": sum(row.get("retry_count", 0) for row in rows),
    }


def language_summary(
    cases: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    result = {}
    for language in sorted({case["language"] for case in cases}):
        language_cases = [case for case in cases if case["language"] == language]
        ids = {case["id"] for case in language_cases}
        language_rows = [row for row in rows if row.get("case_id") in ids]
        scored = score_predictions(language_cases, language_rows)
        result[language] = {
            "n_cases": len(language_cases),
            "tone_mae": scored["tone"]["mae"],
            "tone_n": scored["tone"]["n"],
            "acts_f1": scored["acts_exact"]["f1"],
            "acts_n": scored["acts_exact"]["n"],
            "verdict_failures": scored["verdict_failures"]["count"],
        }
    return result


def build_report(
    cases: list[dict[str, Any]], llm_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    deterministic_rows = baseline_rows(cases)
    return {
        "development_only": True,
        "llm_output_is_ground_truth": False,
        "deterministic_baseline": {
            "metrics": score_predictions(cases, deterministic_rows),
            "per_language": language_summary(cases, deterministic_rows),
        },
        "llm_shadow": {
            "metrics": score_predictions(cases, llm_rows),
            "per_language": language_summary(cases, llm_rows),
            "repeat_stability": repeat_stability(llm_rows),
            "operations": operational_summary(llm_rows),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shadow-output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=HERE / "dev_cases.jsonl")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_report(load_jsonl(args.cases), load_jsonl(args.shadow_output))
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
