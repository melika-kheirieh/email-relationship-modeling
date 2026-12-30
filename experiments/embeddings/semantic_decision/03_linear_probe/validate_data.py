#!/usr/bin/env python3
"""Validate embedding-v3 manifests. Standard library only. No model download."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from embedding_core import ACTS, ROOT, V1_FINAL, assert_no_confirmation_inference, config_hash, load_json, load_jsonl, sha256_file
from folds import assign_folds
from policy import (
    C_GRID,
    CONFIRMATION_STATUS,
    DEVELOPMENT_FIT_AUTHORISED,
    DEVELOPMENT_STATUS,
    FOLD_COUNT,
    INDEPENDENCE_FORBIDDEN,
    MODEL_REVISION,
    PREFERRED_PRECISION_FLOOR,
    PROTOCOL_STATUS,
    QWEN_INSTRUCTION,
    TOKENIZER_REVISION,
)
from representation import format_qwen_input

DATA = HERE / "data"
V2_INSTRUCTION = ROOT / "experiments" / "embedding" / "v2" / "qwen_instruction.txt"


def main() -> int:
    findings: list[str] = []
    development = load_jsonl(DATA / "development.jsonl")
    confirmation = load_jsonl(DATA / "confirmation.jsonl")
    freeze = load_json(HERE / "freeze_manifest.json")
    folds = load_json(DATA / "folds.json")
    confirmation_seal_path = HERE / "freeze_manifest.confirmation.json"
    confirmation_opened = confirmation_seal_path.is_file()
    if not confirmation_opened:
        assert_no_confirmation_inference(HERE)

    if freeze.get("confirmation_status") != CONFIRMATION_STATUS:
        findings.append("pre-fit freeze confirmation_status must remain SEALED_UNOPENED")
    if freeze.get("development_status") != DEVELOPMENT_STATUS:
        findings.append("development_status must be READY_FOR_OOF")
    if freeze.get("development_fit_authorised") is not False:
        findings.append("pre-fit freeze must keep development_fit_authorised false")
    if not confirmation_opened:
        if freeze.get("no_qwen_confirmation_embeddings_exist") is not True:
            findings.append("confirmation embeddings must not exist yet")
        if (HERE / "runs" / "confirmation").exists():
            findings.append("confirmation run directory must not exist")
    if freeze.get("config_hash") != config_hash():
        findings.append("freeze config_hash does not match live freeze_payload")
    if freeze.get("confirmation_sha256") != sha256_file(DATA / "confirmation.jsonl"):
        findings.append("confirmation SHA-256 mismatch")
    if freeze.get("protocol_status") != PROTOCOL_STATUS:
        findings.append("protocol_status mismatch")

    seal_path = HERE / "freeze_manifest.development_fit.json"
    if seal_path.is_file():
        seal = load_json(seal_path)
        if seal.get("confirmation_status") != CONFIRMATION_STATUS:
            findings.append("development-fit seal changed confirmation_status")
        if seal.get("confirmation_accessed") is not False:
            findings.append("confirmation_accessed must be false")
        if seal.get("confirmation_encoded") is not False:
            findings.append("confirmation_encoded must be false")
        if seal.get("confirmation_scored") is not False:
            findings.append("confirmation_scored must be false")
        if seal.get("pre_fit_config_hash") != freeze.get("config_hash"):
            findings.append("development-fit seal pre-fit hash mismatch")
        if seal.get("status") not in {"READY_FOR_CONFIRMATION", "STOP_V3"}:
            findings.append("development-fit seal missing READY/STOP status")
        if seal.get("selected_C") not in list(C_GRID):
            findings.append("selected_C outside frozen grid")

    final_path = HERE / "freeze_manifest.final_candidate.json"
    if final_path.is_file():
        final = load_json(final_path)
        if final.get("confirmation_status") != CONFIRMATION_STATUS:
            findings.append("final candidate changed confirmation_status")
        if final.get("confirmation_accessed") is not False:
            findings.append("final candidate confirmation_accessed must be false")
        if final.get("confirmation_encoded") is not False:
            findings.append("final candidate confirmation_encoded must be false")
        if final.get("confirmation_scored") is not False:
            findings.append("final candidate confirmation_scored must be false")
        if final.get("selected_C") != 1.0:
            findings.append("final candidate C must remain 1.0")
        if final.get("final_candidate_status") != "FROZEN_FOR_CONFIRMATION":
            findings.append("final_candidate_status mismatch")
        expected_thr = {
            "REQUEST": 0.55,
            "APPROVAL": 0.5,
            "FYI": 0.5,
            "APOLOGY": 0.5,
            "COMPLAINT": 0.55,
            "ESCALATION": 0.5,
            "SOCIAL": 0.5,
        }
        if final.get("thresholds") != expected_thr:
            findings.append("final candidate thresholds drifted from development-fit freeze")
        catalog = HERE / "final_candidate" / "heads.json"
        if not catalog.is_file():
            findings.append("final candidate heads catalog missing")
        else:
            heads = load_json(catalog)
            if heads.get("n_heads") != 7 or set(heads.get("acts") or []) != set(ACTS):
                findings.append("final candidate must have exactly seven act heads")
            if heads.get("C") != 1.0:
                findings.append("final heads C must be 1.0")
            for act in ACTS:
                spec_path = HERE / "final_candidate" / "heads" / f"{act}.json"
                if not spec_path.is_file():
                    findings.append(f"missing transparent head {act}")
                    continue
                spec = load_json(spec_path)
                if spec.get("C") != 1.0:
                    findings.append(f"{act} head C is not 1.0")
                if spec.get("threshold") != expected_thr[act]:
                    findings.append(f"{act} threshold drifted")
                if set(spec.get("included_example_ids") or []) & {
                    row["example_id"] for row in confirmation
                }:
                    findings.append(f"{act} training ids include confirmation")
                n_amb = spec.get("train_ambiguous_excluded")
                if n_amb != len(spec.get("excluded_ambiguous_example_ids") or []):
                    findings.append(f"{act} AMBIGUOUS exclusion count mismatch")
                if spec.get("n_development_rows") != 66:
                    findings.append(f"{act} was not trained against the full 66-family pool")
        if (HERE / "data" / "confirmation_vectors.jsonl").exists():
            findings.append("loose confirmation_vectors.jsonl must not exist; first-run path only")
        if not confirmation_opened and (HERE / "runs" / "confirmation").exists():
            findings.append("confirmation run directory must not exist before opening")

    if any(row.get("data_role") != "development" for row in development):
        findings.append("development rows must have data_role=development")
    if any(row.get("data_role") == "model_screen" for row in development):
        findings.append("v2 model_screen must not remain a holdout role")
    if any(row.get("data_role") != "confirmation" for row in confirmation):
        findings.append("confirmation role mismatch")
    if any(row.get("language") != "en" for row in development + confirmation):
        findings.append("primary v3 rows must be English roots")
    if any(row.get("is_translation_of") for row in development + confirmation):
        findings.append("translations must not be in the primary files")

    if len(development) != 66:
        findings.append(f"development English roots {len(development)} != 66")
    if not (21 <= len(confirmation) <= 28):
        findings.append(f"confirmation family count {len(confirmation)} outside 21-28")

    for row in development + confirmation:
        states = row.get("act_states") or {}
        if set(states) != set(ACTS):
            findings.append(f"{row.get('example_id')} incomplete act_states")
        for act in ACTS:
            if states.get(act) not in {"POSITIVE", "NEGATIVE", "AMBIGUOUS"}:
                findings.append(f"{row.get('example_id')} bad state for {act}")
        if row.get("expected_verdict") == "INSUFFICIENT_EVIDENCE" and row.get("expected_acts"):
            findings.append(f"{row.get('example_id')} insufficient row has positives")

    conf_pos = defaultdict(int)
    for row in confirmation:
        if row.get("independence_class") in INDEPENDENCE_FORBIDDEN:
            findings.append(f"{row['scenario_family_id']} independence forbidden")
        for act in row.get("expected_acts") or []:
            conf_pos[act] += 1
    for act in ACTS:
        if conf_pos[act] < 2:
            findings.append(f"confirmation {act} positive families {conf_pos[act]} < 2")
    if conf_pos["REQUEST"] < 3:
        findings.append("confirmation REQUEST needs multiple distinct positive forms")

    rebuilt = assign_folds(development)
    if rebuilt != folds.get("assignment"):
        findings.append("persisted folds do not match frozen assignment algorithm")
    if len(set(folds.get("assignment", {}).values())) != FOLD_COUNT:
        findings.append("fold count mismatch")
    families_in_folds = list(folds.get("assignment", {}))
    if sorted(families_in_folds) != sorted(row["scenario_family_id"] for row in development):
        findings.append("folds do not cover development families")
    if len(families_in_folds) != len(set(families_in_folds)):
        findings.append("family crossing folds")

    if tuple(freeze.get("c_grid") or []) != C_GRID:
        findings.append("C grid mismatch")
    if freeze.get("preferred_precision_floor") != PREFERRED_PRECISION_FLOOR:
        findings.append("precision floor mismatch")
    if freeze.get("model_revision") != MODEL_REVISION:
        findings.append("model revision mismatch")
    if freeze.get("tokenizer_revision") != TOKENIZER_REVISION:
        findings.append("tokenizer revision mismatch")
    if freeze.get("qwen_instruction") != QWEN_INSTRUCTION:
        findings.append("instruction mismatch")
    if V2_INSTRUCTION.is_file() and V2_INSTRUCTION.read_text(encoding="utf-8").strip() != QWEN_INSTRUCTION:
        findings.append("v3 instruction diverged from v2 Qwen instruction")

    if V1_FINAL.is_file():
        v1_texts = {json.loads(line)["text"] for line in V1_FINAL.read_text(encoding="utf-8").splitlines() if line.strip()}
        for row in confirmation:
            if row["text"] in v1_texts:
                findings.append(f"confirmation exact-copy of v1 final: {row['scenario_family_id']}")

    vectors = load_jsonl(DATA / "historical_qwen_development_vectors.jsonl")
    if len(vectors) != len(development):
        findings.append("historical vector count mismatch")
    for item in vectors:
        if item.get("model_revision") != MODEL_REVISION:
            findings.append("historical vector revision mismatch")
        if format_qwen_input(item["text"]) != item.get("formatted_text"):
            findings.append(f"formatted_text mismatch {item.get('example_id')}")

    if confirmation_opened:
        opened = load_json(confirmation_seal_path)
        first = HERE / "runs" / "confirmation" / "first"
        if opened.get("confirmation_status") != "OPENED_AND_SCORED_ONCE":
            findings.append("live confirmation seal must be OPENED_AND_SCORED_ONCE")
        if opened.get("confirmation_accessed") is not True:
            findings.append("confirmation_accessed must be true after opening")
        if opened.get("C_changed_after_confirmation") is not False:
            findings.append("C changed after confirmation")
        if opened.get("thresholds_changed_after_confirmation") is not False:
            findings.append("thresholds changed after confirmation")
        if opened.get("models_retrained_after_confirmation") is not False:
            findings.append("models retrained after confirmation")
        if opened.get("selected_C") != 1.0:
            findings.append("opened confirmation C is not 1.0")
        if opened.get("final_status") not in {"CONFIRMED_USEFUL", "INCONCLUSIVE", "REJECT"}:
            findings.append("final confirmation status is not one of the three allowed values")
        if opened.get("final_candidate_seal_hash") != sha256_file(HERE / "freeze_manifest.final_candidate.json"):
            findings.append("final-candidate seal hash drifted after confirmation")
        if opened.get("confirmation_data_hash") != sha256_file(DATA / "confirmation.jsonl"):
            findings.append("confirmation data hash drifted")
        if not (first / "encoded_items.jsonl").is_file():
            findings.append("first-confirmation vectors missing")
        if not (first / "predictions.jsonl").is_file():
            findings.append("first-confirmation predictions missing")
        if opened.get("cache_hits") not in {0, None} and opened.get("cache_hits") != 0:
            findings.append("confirmation encode should not use a pre-existing cache")
        extra_vector_files = list((HERE / "runs" / "confirmation").glob("**/encoded_items.jsonl"))
        if len(extra_vector_files) != 1:
            findings.append("confirmation vectors must exist only as the first-run artefact")

    if findings:
        print(json.dumps({"status": "FAIL", "findings": findings}, indent=2))
        return 1
    print(
        json.dumps(
            {
                "status": "PASS",
                "development": len(development),
                "confirmation": len(confirmation),
                "confirmation_sha256": sha256_file(DATA / "confirmation.jsonl"),
                "pre_fit_confirmation_status": freeze["confirmation_status"],
                "live_confirmation_status": (
                    load_json(confirmation_seal_path)["confirmation_status"]
                    if confirmation_opened
                    else freeze["confirmation_status"]
                ),
                "final_status": (
                    load_json(confirmation_seal_path).get("final_status") if confirmation_opened else None
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
