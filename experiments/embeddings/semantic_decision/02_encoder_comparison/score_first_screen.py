#!/usr/bin/env python3
"""First and only model_screen scoring for embedding-v2 Phase C.

Uses frozen prototype banks and frozen per-model thresholds.
Does not retune. Does not rewrite Phase A/B artefacts or encode_report.json.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from classifier import (
    SCORING_FORMULA,
    apply_model_screen_selection,
    build_prototype_bank,
    collapse_acts_for_predictions,
    english_root_rows,
    evaluate_predictions,
    evaluate_predictions_family_level,
    family_summaries_for_selection,
    gold_status,
    predict_acts,
    score_vector_against_bank,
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
    refuse_pre_redesign_output,
    require_frozen_threshold_for_model_screen,
    sha256_file,
    write_json,
    write_jsonl,
)
from policy import (
    APPROVAL_MODEL_SCREEN_EVIDENCE,
    COLLAPSE_FAMILY_FRACTION,
    DIAGNOSTIC_CONTROLS,
    HARD_EMPTY_PREDICTION_CONTROLS,
    NEAR_NEGATIVE_PRIMARY_ACTS,
    QUOTE_HISTORY_FAMILY,
    is_diagnostic_control_family,
    is_hard_empty_control_family,
    near_negative_forbidden_acts,
)
from run_classifier_screen import compact_metrics, fyi_collapse_diagnostics


HERE = Path(__file__).resolve().parent
AMENDED_PHASE_B_SEAL = HERE / "freeze_manifest.phase_b.amended.json"
EXPECTED_THRESHOLDS = {"e5_small": 0.02, "e5_base": 0.02, "qwen3_06b": 0.06}
EXPECTED_AMENDED_SEAL = "ec83e54ee48754aad402d496e774807c9893fb5487a04c8f34b703688870727b"
EXPECTED_MODEL_SCREEN = "02eaa285d93d84afae57e8a3a0d94c9658ded759320fe6b330d05f1cd3bd0424"
MODEL_KEYS = ("e5_small", "e5_base", "qwen3_06b")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def classify_family(summary: Mapping[str, Any], root: Mapping[str, Any]) -> str:
    predicted = set(summary.get("predicted_acts") or [])
    expected = set(summary.get("expected_acts") or [])
    ambiguous = set(root.get("ambiguous_acts") or [])
    definite_fp = list(summary.get("definite_fp_acts") or [])
    recovered_expected = expected & predicted
    if definite_fp:
        return "DEFINITE_OVERCLAIM"
    if summary.get("useful_recovery") is True:
        return "GENUINE_USEFUL_RECOVERY"
    if expected and recovered_expected and recovered_expected != expected:
        return "PARTIAL_RECOVERY"
    if expected and not recovered_expected:
        return "MISS"
    if predicted and predicted <= ambiguous:
        return "AMBIGUOUS / NON-DECISION"
    if predicted - expected - ambiguous:
        return "DEFINITE_OVERCLAIM"
    if near_negative_forbidden_acts(str(summary["scenario_family_id"])):
        return "CORRECT_ABSTENTION / NEAR-NEGATIVE PASS"
    if not predicted:
        return "CORRECT_ABSTENTION / NEAR-NEGATIVE PASS"
    return "AMBIGUOUS / NON-DECISION"


def score_one(model_key: str, *, timestamp: str) -> dict[str, Any]:
    threshold_path = require_frozen_threshold_for_model_screen(model_key)
    frozen = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(frozen["threshold"])
    expected = EXPECTED_THRESHOLDS[model_key]
    if threshold != expected:
        raise SystemExit(f"{model_key} frozen threshold {threshold} != {expected}; refusing to score")
    if frozen.get("forced_threshold"):
        raise SystemExit(f"{model_key} threshold artifact is marked forced; refusing to score")

    fit_items = _load_jsonl(FIT_DEV_ENCODE_ROOT / model_key / "encoded_items.jsonl")
    if any(row.get("data_role") == "model_screen" for row in fit_items):
        raise SystemExit(f"{model_key} fit_dev encode includes model_screen")
    prototype = load_prototype_rows()
    fit_vectors = {row["example_id"]: row["vector"] for row in fit_items if row.get("supported")}
    bank = build_prototype_bank(prototype, fit_vectors)

    screen_encode_dir = MODEL_SCREEN_ENCODE_ROOT / model_key
    screen_items = _load_jsonl(screen_encode_dir / "encoded_items.jsonl")
    encode_report = json.loads((screen_encode_dir / "encode_report.json").read_text(encoding="utf-8"))
    if encode_report.get("phase") != "model_screen":
        raise SystemExit(f"{model_key} encode phase is not model_screen")
    if sorted(encode_report.get("encoded_roles") or []) != ["model_screen"]:
        raise SystemExit(f"{model_key} encode roles are not model_screen-only")
    if int(encode_report.get("stats", {}).get("cache_hits") or 0) != 0:
        raise SystemExit(f"{model_key} encode reused cache; first screen must be fresh")
    screen_vectors = {row["example_id"]: row["vector"] for row in screen_items if row.get("supported")}

    rows = load_model_screen_rows()
    if any(row["data_role"] != "model_screen" for row in rows):
        raise SystemExit("model_screen loader returned a non-screen role")
    scores_by_id: dict[str, dict[str, Any]] = {}
    records = []
    for row in rows:
        vector = screen_vectors[row["example_id"]]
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
    family_metrics = evaluate_predictions_family_level(rows, predicted_by_id)
    row_metrics = evaluate_predictions(rows, predicted_by_id)
    collapse = collapse_acts_for_predictions(rows, predicted_by_id)
    fyi = fyi_collapse_diagnostics(rows, predicted_by_id, scores_by_id)
    summaries = family_summaries_for_selection(rows, predicted_by_id)
    roots = {row["scenario_family_id"]: row for row in english_root_rows(rows)}
    family_classifications = []
    for summary in sorted(summaries, key=lambda item: str(item["scenario_family_id"])):
        family_id = str(summary["scenario_family_id"])
        root = roots[family_id]
        label = classify_family(summary, root)
        family_classifications.append(
            {
                "scenario_family_id": family_id,
                "example_id": root["example_id"],
                "classification": label,
                "expected_acts": summary["expected_acts"],
                "forbidden_acts": summary["forbidden_acts"],
                "ambiguous_acts": root.get("ambiguous_acts") or [],
                "predicted_acts": summary["predicted_acts"],
                "definite_fp_acts": summary["definite_fp_acts"],
                "useful_recovery": summary["useful_recovery"],
                "act_polarity": root.get("act_polarity"),
                "control_gate": root.get("control_gate"),
                "control_type": root.get("control_type"),
            }
        )

    controls = {}
    for family_id, kind in HARD_EMPTY_PREDICTION_CONTROLS.items():
        item = next(row for row in family_classifications if row["scenario_family_id"] == family_id)
        controls[family_id] = {
            "kind": kind,
            "predicted_acts": item["predicted_acts"],
            "must_be_empty": True,
            "passed": not item["predicted_acts"],
            "gate": "hard_empty_prediction",
        }
    for family_id, kind in DIAGNOSTIC_CONTROLS.items():
        item = next(row for row in family_classifications if row["scenario_family_id"] == family_id)
        controls[family_id] = {
            "kind": kind,
            "predicted_acts": item["predicted_acts"],
            "must_be_empty": False,
            "diagnostic_only": True,
            "independently_drops": False,
            "gate": "diagnostic_only",
        }
    ms17 = next(row for row in family_classifications if row["scenario_family_id"] == QUOTE_HISTORY_FAMILY)
    quote_contamination = sorted(set(ms17["predicted_acts"]) & {"COMPLAINT", "ESCALATION"})
    controls[QUOTE_HISTORY_FAMILY] = {
        "kind": "authored_request_plus_quote",
        "predicted_acts": ms17["predicted_acts"],
        "request_recovered": "REQUEST" in ms17["predicted_acts"],
        "quote_driven_complaint_or_escalation": quote_contamination,
        "passed_request": "REQUEST" in set(ms17["expected_acts"]) and "REQUEST" in ms17["predicted_acts"],
        "quote_contamination_failure": bool(quote_contamination),
    }

    near_neg = []
    for family_id, forbidden in NEAR_NEGATIVE_PRIMARY_ACTS.items():
        item = next(row for row in family_classifications if row["scenario_family_id"] == family_id)
        fired = sorted(set(item["predicted_acts"]) & set(forbidden))
        near_neg.append(
            {
                "scenario_family_id": family_id,
                "primary_forbidden_acts": list(forbidden),
                "predicted_acts": item["predicted_acts"],
                "fired_primary_forbidden": fired,
                "failed": bool(fired),
                "classification": item["classification"],
            }
        )

    per_act_support = {act: [] for act in ACTS}
    for item in family_classifications:
        for act in item["expected_acts"]:
            per_act_support[act].append(item["scenario_family_id"])

    output_dir = MODEL_SCREEN_CLASSIFIER_ROOT / model_key
    refuse_pre_redesign_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "model_screen_predictions.jsonl", records)
    write_json(output_dir / "selection_verdict.json", selection)
    write_json(output_dir / "family_classifications.json", {"model_key": model_key, "families": family_classifications})

    implementation_hashes = {
        "classifier": sha256_file(CLASSIFIER_PATH),
        "representation": sha256_file(REPRESENTATION_PATH),
        "policy": sha256_file(POLICY_PATH),
    }
    report = {
        "model_key": model_key,
        "model_id": encode_report.get("model_id"),
        "model_revision": encode_report.get("model_revision"),
        "tokenizer_revision": encode_report.get("tokenizer_revision"),
        "stage": "model_screen",
        "phase": "model_screen",
        "first_screen_access": True,
        "first_screen_access_reproduction": False,
        "scoring_formula": SCORING_FORMULA,
        "cosine_implementation": "true_cosine_l2_renormalize_then_dot",
        "applied_threshold": threshold,
        "forced_threshold": False,
        "thresholds_changed_after_screen": False,
        "no_retuning": True,
        "frozen_threshold_path": str(threshold_path.relative_to(HERE)),
        "frozen_threshold_artifact_sha256": _sha(threshold_path),
        "amended_phase_b_seal_sha256": EXPECTED_AMENDED_SEAL,
        "original_protocol_config_hash": ORIGINAL_PRE_INFERENCE_CONFIG_HASH,
        "encode_live_config_hash_stamped_by_encoder": encode_report.get("config_hash"),
        "encode_report_sha256": _sha(screen_encode_dir / "encode_report.json"),
        "encoded_items_sha256": _sha(screen_encode_dir / "encoded_items.jsonl"),
        "model_screen_hash": EXPECTED_MODEL_SCREEN,
        "prototype_bank_fingerprint": bank.fingerprint(),
        "prototype_bank_source": "fit_dev prototype vectors; not rebuilt from model_screen",
        "implementation_hashes": implementation_hashes,
        "selection": selection,
        "status": selection["status"],
        "family_metrics": compact_metrics(family_metrics),
        "row_metrics_supplementary": compact_metrics(row_metrics),
        "act_collapse": collapse,
        "fyi_collapse": fyi,
        "controls": controls,
        "near_negatives": near_neg,
        "family_classifications": family_classifications,
        "per_act_positive_support_families": per_act_support,
        "approval_model_screen_evidence": APPROVAL_MODEL_SCREEN_EVIDENCE,
        "collapse_family_fraction": COLLAPSE_FAMILY_FRACTION,
        "timestamp": timestamp,
    }
    write_json(output_dir / "classifier_report.json", report)

    provenance = {
        "model_key": model_key,
        "phase": "model_screen",
        "first_screen_access": True,
        "first_screen_access_reproduction": False,
        "encode_report_left_unmodified": True,
        "encode_report_sha256": _sha(screen_encode_dir / "encode_report.json"),
        "encoded_items_sha256": _sha(screen_encode_dir / "encoded_items.jsonl"),
        "amended_phase_b_seal_sha256": EXPECTED_AMENDED_SEAL,
        "frozen_threshold": threshold,
        "frozen_threshold_artifact_sha256": _sha(threshold_path),
        "model_revision": encode_report.get("model_revision"),
        "tokenizer_revision": encode_report.get("tokenizer_revision"),
        "model_screen_hash": EXPECTED_MODEL_SCREEN,
        "encoder_stamped_config_hash": encode_report.get("config_hash"),
        "original_protocol_config_hash": ORIGINAL_PRE_INFERENCE_CONFIG_HASH,
        "runtime": encode_report.get("runtime"),
        "representation": {
            "format_kind": encode_report.get("format_kind"),
            "prefix": encode_report.get("prefix"),
            "instruction": encode_report.get("instruction"),
            "pooling_strategy": encode_report.get("pooling_strategy"),
            "normalization_strategy": encode_report.get("normalization_strategy"),
        },
        "timestamp": timestamp,
        "note": (
            "encode_report.json is left byte-stable as first-encode evidence. "
            "run_encode.py stamps live freeze_payload() hash, which diverges from "
            "the original protocol freeze after cosine/threshold-policy amendments. "
            "Vectors were not reused (cache_hits=0)."
        ),
    }
    write_json(screen_encode_dir / "encode_provenance.json", provenance)
    return report


def main() -> None:
    amended_sha = _sha(AMENDED_PHASE_B_SEAL)
    if amended_sha != EXPECTED_AMENDED_SEAL:
        raise SystemExit(f"amended Phase B seal mismatch: {amended_sha}")
    timestamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    summaries = {}
    for model_key in MODEL_KEYS:
        report = score_one(model_key, timestamp=timestamp)
        summaries[model_key] = {
            "status": report["status"],
            "threshold": report["applied_threshold"],
            "reasons": report["selection"]["selection"]["reasons"],
        }
        print(json.dumps({"model_key": model_key, **summaries[model_key]}, indent=2))
    print(json.dumps({"timestamp": timestamp, "summaries": summaries}, indent=2))


if __name__ == "__main__":
    main()
