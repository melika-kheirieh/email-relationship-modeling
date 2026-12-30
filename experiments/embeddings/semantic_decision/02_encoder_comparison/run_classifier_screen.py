#!/usr/bin/env python3
"""Apply the identical v2 classifier with staged threshold vs model-screen roles.

--stage threshold_dev: select a numeric threshold. Must not load model_screen.
--stage model_screen: apply a frozen threshold once and emit PROMISING/DROP/INCONCLUSIVE.
Do not run this script as part of the redesign task.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

try:  # pragma: no cover
    from .classifier import (
        SCORING_FORMULA,
        THRESHOLD_GRID,
        apply_model_screen_selection,
        build_prototype_bank,
        english_root_rows,
        evaluate_predictions,
        evaluate_predictions_family_level,
        family_level_useful_recoveries,
        family_summaries_for_selection,
        gold_status,
        language_consistency,
        predict_acts,
        score_vector_against_bank,
        select_threshold_on_threshold_dev,
    )
    from .embedding_core import (
        ACTS,
        CLASSIFIER_PATH,
        FIT_DEV_CLASSIFIER_ROOT,
        FIT_DEV_ENCODE_ROOT,
        MODEL_SCREEN_CLASSIFIER_ROOT,
        MODEL_SCREEN_ENCODE_ROOT,
        ORIGINAL_PRE_INFERENCE_CONFIG_HASH,
        POLICY_PATH,
        REPRESENTATION_PATH,
        load_model_screen_rows,
        load_prototype_rows,
        load_threshold_dev_rows,
        original_protocol_config_hash,
        refuse_historical_encode_report,
        refuse_pre_redesign_output,
        require_frozen_threshold_for_model_screen,
        sha256_file,
        write_json,
        write_jsonl,
    )
    from .policy import COLLAPSE_FAMILY_FRACTION
except ImportError:  # pragma: no cover
    from classifier import (
        SCORING_FORMULA,
        THRESHOLD_GRID,
        apply_model_screen_selection,
        build_prototype_bank,
        english_root_rows,
        evaluate_predictions,
        evaluate_predictions_family_level,
        family_level_useful_recoveries,
        family_summaries_for_selection,
        gold_status,
        language_consistency,
        predict_acts,
        score_vector_against_bank,
        select_threshold_on_threshold_dev,
    )
    from embedding_core import (
        ACTS,
        CLASSIFIER_PATH,
        FIT_DEV_CLASSIFIER_ROOT,
        FIT_DEV_ENCODE_ROOT,
        MODEL_SCREEN_CLASSIFIER_ROOT,
        MODEL_SCREEN_ENCODE_ROOT,
        ORIGINAL_PRE_INFERENCE_CONFIG_HASH,
        POLICY_PATH,
        REPRESENTATION_PATH,
        load_model_screen_rows,
        load_prototype_rows,
        load_threshold_dev_rows,
        original_protocol_config_hash,
        refuse_historical_encode_report,
        refuse_pre_redesign_output,
        require_frozen_threshold_for_model_screen,
        sha256_file,
        write_json,
        write_jsonl,
    )
    from policy import COLLAPSE_FAMILY_FRACTION


HERE = Path(__file__).resolve().parent


def load_encoded(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    report_path = path.with_name("encode_report.json")
    if report_path.is_file():
        refuse_historical_encode_report(json.loads(report_path.read_text(encoding="utf-8")))
    return rows


def load_encoded_files(*paths: Path) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for path in paths:
        merged.extend(load_encoded(path))
    return merged


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    per_act = {}
    for act, stats in metrics["per_act"].items():
        per_act[act] = {
            "tp": stats["tp"],
            "fp": stats["fp"],
            "fn": stats["fn"],
            "tn": stats["tn"],
            "support": stats["support"],
            "unscored_extra": stats["unscored_extra"],
            "ambiguous_excluded": stats.get("ambiguous_excluded", 0),
            "precision": None if stats["precision"] is None else round(stats["precision"], 4),
            "recall": None if stats["recall"] is None else round(stats["recall"], 4),
            "f1": None if stats["f1"] is None else round(stats["f1"], 4),
        }
    return {
        "examples": metrics["examples"],
        "aggregation": metrics.get("aggregation"),
        "macro_precision": None if metrics["macro_precision"] is None else round(metrics["macro_precision"], 4),
        "macro_recall": None if metrics["macro_recall"] is None else round(metrics["macro_recall"], 4),
        "macro_f1": None if metrics["macro_f1"] is None else round(metrics["macro_f1"], 4),
        "macro_f0_5": None if metrics.get("macro_f0_5") is None else round(metrics["macro_f0_5"], 4),
        "total_tp": metrics["total_tp"],
        "total_fp": metrics["total_fp"],
        "total_fn": metrics["total_fn"],
        "unscored_extra_total": metrics["unscored_extra_total"],
        "ambiguous_excluded_total": metrics.get("ambiguous_excluded_total", 0),
        "family_fp": metrics["family_fp"],
        "family_fn": metrics["family_fn"],
        "family_fp_count": metrics.get("family_fp_count", len(metrics.get("family_fp") or {})),
        "family_fn_count": metrics.get("family_fn_count", len(metrics.get("family_fn") or {})),
        "per_act": per_act,
    }


def _score_summary(values: Sequence[float]) -> dict[str, float | int] | None:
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


def fyi_collapse_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
    scores_by_id: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    roots = english_root_rows(rows)
    n = len(roots)
    fired = []
    recovered = []
    definite_fp = []
    ambiguous_fires = []
    near_negative_fires = []
    for row in roots:
        predicted = list(predicted_by_id.get(row["example_id"], []))
        has_fyi = "FYI" in predicted
        status = gold_status(row, "FYI")
        family = row["scenario_family_id"]
        if has_fyi:
            fired.append(family)
        if status == "positive" and has_fyi:
            recovered.append(family)
        if status == "negative" and has_fyi:
            definite_fp.append(family)
        if status == "unscored" and has_fyi:
            ambiguous_fires.append(family)
        polarity = row.get("act_polarity") or row.get("polarity")
        if has_fyi and (
            polarity == "near_negative" or "near_negative" in family or "fyi_neg" in family
        ):
            near_negative_fires.append(family)
    fraction = (len(fired) / n) if n else None
    return {
        "independent_english_root_families": n,
        "families_receiving_fyi": fired,
        "n_families_receiving_fyi": len(fired),
        "fraction_families_receiving_fyi": fraction,
        "fyi_positive_family_recovery": recovered,
        "fyi_definite_negative_fires": definite_fp,
        "fyi_ambiguous_fires": ambiguous_fires,
        "fyi_near_negative_fires": near_negative_fires,
        "collapse_fraction_threshold": COLLAPSE_FAMILY_FRACTION,
        "catastrophic_fyi_collapse": bool(fraction is not None and fraction >= COLLAPSE_FAMILY_FRACTION),
        "note": (
            "Ambiguous FYI fires are listed and are not definite FP. "
            "Zero definite FP does not hide unscored/ambiguous FYI fires."
        ),
    }


def score_scale_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    scores_by_id: Mapping[str, Mapping[str, Mapping[str, Any]]],
    selected_threshold: float,
) -> dict[str, Any]:
    roots = english_root_rows(rows)
    by_act: dict[str, dict[str, Any]] = {}
    acts_that_cannot_fire = []
    acts_that_fire_all_negatives = []
    for act in ACTS:
        pos = []
        neg = []
        for row in roots:
            payload = (scores_by_id.get(row["example_id"]) or {}).get(act) or {}
            score = payload.get("score")
            if score is None:
                continue
            status = gold_status(row, act)
            if status == "positive":
                pos.append(float(score))
            elif status == "negative":
                neg.append(float(score))
        pos_summary = _score_summary(pos)
        neg_summary = _score_summary(neg)
        cannot_fire = bool(pos) and max(pos) < selected_threshold
        fire_all_neg = bool(neg) and min(neg) >= selected_threshold
        if cannot_fire:
            acts_that_cannot_fire.append(act)
        if fire_all_neg:
            acts_that_fire_all_negatives.append(act)
        overlap = None
        if pos and neg:
            overlap = not (max(neg) < min(pos) or max(pos) < min(neg))
        by_act[act] = {
            "gold_positive_scores": pos_summary,
            "gold_negative_scores": neg_summary,
            "pos_neg_range_overlap": overlap,
            "cannot_recover_any_positive_at_selected_threshold": cannot_fire,
            "fires_on_all_gold_negatives_at_selected_threshold": fire_all_neg,
        }
    severe = bool(acts_that_cannot_fire) and bool(acts_that_fire_all_negatives)
    return {
        "selected_threshold": selected_threshold,
        "by_act": by_act,
        "acts_that_cannot_recover_any_positive": acts_that_cannot_fire,
        "acts_that_fire_on_all_gold_negatives": acts_that_fire_all_negatives,
        "severe_common_threshold_incompatibility": severe,
        "note": (
            "One numeric threshold per model across seven acts is frozen. "
            "This diagnostic reports scale mismatch; it does not retune or split thresholds."
        ),
    }


def grid_point_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    scores_by_id: Mapping[str, Mapping[str, Mapping[str, Any]]],
    threshold: float,
) -> dict[str, Any]:
    predicted_by_id = {
        example_id: predict_acts(per_act, threshold) for example_id, per_act in scores_by_id.items()
    }
    family_metrics = evaluate_predictions_family_level(rows, predicted_by_id)
    families = family_level_useful_recoveries(rows, predicted_by_id)
    summaries = family_summaries_for_selection(rows, predicted_by_id)
    recovery_acts = sorted(
        {act for item in summaries if item["useful_recovery"] for act in item["expected_acts"]}
    )
    n_families = len(summaries)
    coverage = {
        act: sum(1 for item in summaries if act in set(item.get("predicted_acts") or []))
        for act in ACTS
    }
    return {
        "threshold": threshold,
        "definite_tp_families": [
            item["scenario_family_id"]
            for item in summaries
            if item["expected_acts"] and set(item["expected_acts"]) <= set(item["predicted_acts"])
        ],
        "definite_fp_families": families["forbidden_failures"],
        "fn_families": family_metrics.get("family_fn"),
        "family_metrics": compact_metrics(family_metrics),
        "useful_recoveries": families["useful_recoveries"],
        "useful_recovery_count": families["useful_recovery_count"],
        "useful_recovery_acts": recovery_acts,
        "near_negative_failures": families["near_negative_failures"],
        "act_collapse_signals": families["acts_predicted_on_every_family"],
        "prediction_coverage_families": coverage,
        "prediction_coverage_fraction": {
            act: (coverage[act] / n_families if n_families else None) for act in ACTS
        },
        "independent_families": n_families,
    }


def residual_degeneracy_checks(
    rows: Sequence[Mapping[str, Any]],
    predicted_by_id: Mapping[str, Sequence[str]],
    families: Mapping[str, Any],
    fyi: Mapping[str, Any],
) -> dict[str, Any]:
    summaries = family_summaries_for_selection(rows, predicted_by_id)
    n = len(summaries) or 1
    predicted_label_counts: dict[str, int] = {}
    for act in ACTS:
        predicted_label_counts[act] = sum(
            1 for item in summaries if act in set(item.get("predicted_acts") or [])
        )
    fractions = {act: predicted_label_counts[act] / n for act in ACTS}
    near_collapse = {
        act: fraction
        for act, fraction in fractions.items()
        if 0.70 <= fraction < COLLAPSE_FAMILY_FRACTION
    }
    recoveries = families.get("useful_recoveries") or []
    recovery_families = [item.get("scenario_family_id") for item in recoveries]
    recovery_acts = sorted({act for item in recoveries for act in (item.get("expected_acts") or [])})
    flags: list[str] = []
    if len(recovery_acts) == 1 and recoveries:
        flags.append("one_act_only_useful_recovery")
    if len(recovery_families) == 1:
        flags.append("recovery_entirely_from_one_family")
    if near_collapse:
        flags.append("near_collapse_below_80pct")
    if len(families.get("forbidden_failures") or []) > 4:
        flags.append("severe_definite_fp_spread")
    if recoveries and all(not item.get("expected_acts") for item in recoveries):
        flags.append("recovery_driven_only_by_empty_expected")
    return {
        "prediction_coverage_fraction": fractions,
        "near_collapse_acts_70_to_80": near_collapse,
        "useful_recovery_family_count": len(recovery_families),
        "useful_recovery_acts": recovery_acts,
        "one_act_only_prediction_dominance": (
            len([act for act, count in predicted_label_counts.items() if count > 0]) == 1
            and any(count > 0 for count in predicted_label_counts.values())
        ),
        "flags": flags,
        "note": "Residual degeneracy is reported and does not trigger another policy edit.",
    }


def require_fit_dev_encode(encode_report: Mapping[str, Any]) -> str:
    protocol_hash = original_protocol_config_hash()
    if encode_report.get("phase") != "fit_dev":
        raise ValueError("Phase B requires a fit_dev encode")
    if encode_report.get("model_screen_encoded") is not False:
        raise ValueError("Phase B must not use a model_screen encode")
    if sorted(encode_report.get("encoded_roles") or []) != ["prototype", "threshold_dev"]:
        raise ValueError("Phase B encode roles must be prototype + threshold_dev only")
    if encode_report.get("config_hash") != protocol_hash:
        raise ValueError("encode report config_hash does not match the original protocol freeze")
    return protocol_hash


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--stage", required=True, choices=["threshold_dev", "model_screen"])
    parser.add_argument("--encoded", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--threshold-file",
        type=Path,
        help="Frozen per-model threshold JSON from --stage threshold_dev. Required for model_screen.",
    )
    parser.add_argument(
        "--force-threshold",
        type=float,
        help="Optional sensitivity cut (e.g. control-selected threshold). Does not retune.",
    )
    args = parser.parse_args()

    encoded_path = args.encoded or (FIT_DEV_ENCODE_ROOT / args.model_key / "encoded_items.jsonl")
    encoded = load_encoded(encoded_path)
    encode_report_path = encoded_path.with_name("encode_report.json")
    encode_report = json.loads(encode_report_path.read_text(encoding="utf-8"))
    protocol_hash = require_fit_dev_encode(encode_report)
    vectors = {row["example_id"]: row["vector"] for row in encoded if row.get("supported")}
    if any(row.get("data_role") == "model_screen" for row in encoded):
        raise ValueError("encoded items include model_screen; Phase B must not load them")
    prototype = load_prototype_rows()
    bank = build_prototype_bank(prototype, vectors)

    if args.stage == "threshold_dev":
        rows = load_threshold_dev_rows()
        if any(row["data_role"] == "model_screen" for row in rows):
            raise ValueError("threshold_dev stage loaded model_screen rows")
        scores_by_id = {}
        records = []
        for row in rows:
            vector = vectors[row["example_id"]]
            per_act = score_vector_against_bank(vector, bank)
            scores_by_id[row["example_id"]] = per_act
            records.append(
                {
                    "example_id": row["example_id"],
                    "scenario_family_id": row["scenario_family_id"],
                    "language": row["language"],
                    "expected_acts": row["expected_acts"],
                    "forbidden_acts": row["forbidden_acts"],
                    "ambiguous_acts": row.get("ambiguous_acts") or [],
                    "act_polarity": row["act_polarity"],
                    "per_act": per_act,
                }
            )
        selected_bundle = select_threshold_on_threshold_dev(rows, scores_by_id)
        selected = selected_bundle["selection"]
        selection_mode = selected.get("selection_mode")
        status = selected.get("status") or "THRESHOLD_INCONCLUSIVE"
        if args.force_threshold is not None:
            threshold: float | None = float(args.force_threshold)
        elif selected.get("threshold") is None:
            threshold = None
        else:
            threshold = float(selected["threshold"])
        if threshold is None:
            predicted_by_id = {example_id: [] for example_id in scores_by_id}
        else:
            predicted_by_id = {
                example_id: predict_acts(per_act, threshold) for example_id, per_act in scores_by_id.items()
            }
        family_metrics = evaluate_predictions_family_level(rows, predicted_by_id)
        row_metrics = evaluate_predictions(rows, predicted_by_id)
        families = family_level_useful_recoveries(rows, predicted_by_id)
        consistency = language_consistency(rows, predicted_by_id)
        fyi = fyi_collapse_diagnostics(rows, predicted_by_id, scores_by_id)
        scale = (
            score_scale_diagnostics(rows, scores_by_id, threshold)
            if threshold is not None
            else {"selected_threshold": None, "note": "no threshold applied"}
        )
        residual = residual_degeneracy_checks(rows, predicted_by_id, families, fyi)
        grid_diagnostics = [
            grid_point_diagnostics(rows, scores_by_id, float(point["threshold"]))
            for point in selected_bundle["grid"]
        ]
        for record in records:
            record["predicted_acts"] = predicted_by_id[record["example_id"]]
        output_dir = args.output_dir or (FIT_DEV_CLASSIFIER_ROOT / args.model_key)
        refuse_pre_redesign_output(output_dir)
        implementation_hashes = {
            "classifier": sha256_file(CLASSIFIER_PATH),
            "representation": sha256_file(REPRESENTATION_PATH),
            "policy": sha256_file(POLICY_PATH),
        }
        timestamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        defensible = bool(selected.get("defensible")) if args.force_threshold is None else False
        if args.force_threshold is None:
            status = selected.get("status") or "THRESHOLD_INCONCLUSIVE"
        threshold_artifact = {
            "model_key": args.model_key,
            "model_id": encode_report.get("model_id"),
            "model_revision": encode_report.get("model_revision"),
            "tokenizer_revision": encode_report.get("tokenizer_revision"),
            "protocol_config_hash": protocol_hash,
            "original_pre_inference_config_hash": ORIGINAL_PRE_INFERENCE_CONFIG_HASH,
            "prototype_hash": encode_report.get("data_hashes", {}).get("prototype"),
            "threshold_dev_hash": encode_report.get("data_hashes", {}).get("threshold_dev"),
            "model_screen_hash_is_file_integrity_only": True,
            "model_screen_encoded": False,
            "bank_fingerprint": bank.fingerprint(),
            "selected_numeric_threshold": threshold,
            "threshold": threshold,
            "selection_mode": selection_mode,
            "preferred_precision_floor": selected.get("preferred_precision_floor", 0.90),
            "fallback_beta": selected.get("fallback_beta", 0.5),
            "threshold_selection_policy": selected.get("rule"),
            "threshold_selection_policy_hash": implementation_hashes["policy"],
            "amended_threshold_policy_hash": implementation_hashes["policy"],
            "grid_generation_rule": selected.get("grid_generation_rule"),
            "defensible": defensible,
            "classifier_implementation_hash": implementation_hashes["classifier"],
            "representation_implementation_hash": implementation_hashes["representation"],
            "cosine_implementation": "true_cosine_l2_renormalize_then_dot",
            "timestamp": timestamp,
            "status": status,
            "selection": selected,
            "selected_metrics": compact_metrics(family_metrics) if threshold is not None else None,
            "forced_threshold": args.force_threshold is not None,
            "phase": "fit_dev",
            "stage": "threshold_dev",
            "supersedes_never_fire_threshold": 0.40,
        }
        write_jsonl(output_dir / "threshold_dev_predictions.jsonl", records)
        write_json(output_dir / "threshold.json", threshold_artifact)
        write_json(output_dir / "threshold_grid.json", {"model_key": args.model_key, "grid": grid_diagnostics})
        report = {
            "model_key": args.model_key,
            "model_id": encode_report.get("model_id"),
            "model_revision": encode_report.get("model_revision"),
            "stage": "threshold_dev",
            "phase": "fit_dev",
            "scoring_formula": SCORING_FORMULA,
            "cosine_implementation": "true_cosine_l2_renormalize_then_dot",
            "protocol_config_hash": protocol_hash,
            "original_pre_inference_config_hash": ORIGINAL_PRE_INFERENCE_CONFIG_HASH,
            "encode_config_hash": encode_report.get("config_hash"),
            "encode_report_sha256": sha256_file(encode_report_path),
            "prototype_hash": encode_report.get("data_hashes", {}).get("prototype"),
            "threshold_dev_hash": encode_report.get("data_hashes", {}).get("threshold_dev"),
            "model_screen_hash_is_file_integrity_only": True,
            "model_screen_encoded": False,
            "prototype_bank_fingerprint": bank.fingerprint(),
            "support": bank.support_report(),
            "implementation_hashes": implementation_hashes,
            "threshold_grid": list(THRESHOLD_GRID),
            "threshold_grid_diagnostics": grid_diagnostics,
            "threshold_selection": selected,
            "selection_mode": selection_mode,
            "applied_threshold": threshold,
            "threshold_status": status,
            "forced_threshold": args.force_threshold is not None,
            "family_metrics": compact_metrics(family_metrics),
            "row_metrics_supplementary": compact_metrics(row_metrics),
            "family_level": families,
            "language_consistency": consistency,
            "fyi_collapse": fyi,
            "score_scale": scale,
            "residual_degeneracy": residual,
            "timestamp": timestamp,
        }
        write_json(output_dir / "classifier_report.json", report)
        print(
            json.dumps(
                {
                    "model_key": args.model_key,
                    "stage": "threshold_dev",
                    "threshold": threshold,
                    "selection_mode": selection_mode,
                    "status": status,
                    "defensible": selected.get("defensible") if args.force_threshold is None else None,
                    "family_metrics": compact_metrics(family_metrics),
                    "fyi_fraction": fyi["fraction_families_receiving_fyi"],
                    "residual_flags": residual["flags"],
                },
                indent=2,
            )
        )
        return

    threshold_path = require_frozen_threshold_for_model_screen(args.model_key, args.threshold_file)
    frozen = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(args.force_threshold) if args.force_threshold is not None else float(frozen["threshold"])

    screen_encoded_path = MODEL_SCREEN_ENCODE_ROOT / args.model_key / "encoded_items.jsonl"
    if not screen_encoded_path.is_file():
        raise ValueError(
            f"model_screen encode is missing at {screen_encoded_path}; "
            "complete Phase C encode after thresholds are frozen"
        )
    encoded = load_encoded_files(Path(encoded_path), screen_encoded_path)
    vectors = {row["example_id"]: row["vector"] for row in encoded if row.get("supported")}
    bank = build_prototype_bank(prototype, vectors)

    rows = load_model_screen_rows()
    if any(row["data_role"] == "threshold_dev" for row in rows):
        raise ValueError("model_screen stage loaded threshold_dev rows")
    scores_by_id = {}
    records = []
    for row in rows:
        vector = vectors[row["example_id"]]
        per_act = score_vector_against_bank(vector, bank)
        scores_by_id[row["example_id"]] = per_act
        records.append(
            {
                "example_id": row["example_id"],
                "scenario_family_id": row["scenario_family_id"],
                "language": row["language"],
                "expected_acts": row["expected_acts"],
                "forbidden_acts": row["forbidden_acts"],
                "ambiguous_acts": row.get("ambiguous_acts") or [],
                "act_polarity": row["act_polarity"],
                "per_act": per_act,
            }
        )
    predicted_by_id = {
        example_id: predict_acts(per_act, threshold) for example_id, per_act in scores_by_id.items()
    }
    for record in records:
        record["predicted_acts"] = predicted_by_id[record["example_id"]]
    selection = apply_model_screen_selection(
        rows,
        predicted_by_id,
        prototype,
        frozen_threshold=threshold,
    )
    output_dir = args.output_dir or (MODEL_SCREEN_CLASSIFIER_ROOT / args.model_key)
    refuse_pre_redesign_output(output_dir)
    write_jsonl(output_dir / "model_screen_predictions.jsonl", records)
    write_json(output_dir / "selection_verdict.json", selection)
    write_json(
        output_dir / "classifier_report.json",
        {
            "model_key": args.model_key,
            "stage": "model_screen",
            "scoring_formula": SCORING_FORMULA,
            "prototype_bank_fingerprint": bank.fingerprint(),
            "applied_threshold": threshold,
            "selection": selection,
        },
    )
    print(
        json.dumps(
            {
                "model_key": args.model_key,
                "stage": "model_screen",
                "threshold": threshold,
                "status": selection["status"],
                "reasons": selection["selection"]["reasons"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
