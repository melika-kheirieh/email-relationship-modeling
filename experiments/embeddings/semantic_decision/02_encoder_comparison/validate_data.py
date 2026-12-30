#!/usr/bin/env python3
"""Validate embedding-v2 screening manifests. Standard library only."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from policy import (
    ACTS,
    ACTIVE_ROLES,
    ADAPTIVE_QUARANTINE_FAMILIES,
    CONTAMINATED_FORMER_PROTOTYPE_FAMILIES,
    DIAGNOSTIC_CONTROLS,
    HARD_EMPTY_PREDICTION_CONTROLS,
    LANGUAGE_CONSISTENCY_IS_PROMISING_GATE,
    MIN_PROTOTYPE_NEGATIVE_FAMILIES,
    MIN_PROTOTYPE_POSITIVE_FAMILIES,
    MODEL_SCREEN_ROLE,
    MODEL_SCREEN_STATUS,
    PROTOCOL_REVISION,
    PROTOTYPE_SUPPORT_ADEQUATE,
    PROTOTYPE_SUPPORT_INCONCLUSIVE,
    SUPERSEDED_FREEZE_CONFIG_HASH,
    THRESHOLD_DEV_ROLE,
)

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
FAMILIES_FILE = DATA_DIR / "scenario_families.json"
V1_FINAL = ROOT / "experiments" / "embedding" / "v1" / "data" / "final_diagnostic.jsonl"
LOCKBOX_DIR = ROOT / "tests" / "fixtures" / "adversarial" / "lockbox"

LANGUAGES = ("en", "fr", "nl")
ROLES = ACTIVE_ROLES
REQUIRED_FIELDS = (
    "example_id",
    "scenario_family_id",
    "data_role",
    "language",
    "is_translation_of",
    "translation_reviewed",
    "synthetic",
    "text",
    "expected_verdict",
    "expected_acts",
    "forbidden_acts",
    "expected_tone",
    "act_polarity",
    "multi_label",
    "label_confidence",
    "label_rationale",
    "provenance",
)


def load_rows(path: Path, findings: list[str]) -> list[dict]:
    if not path.is_file():
        findings.append(f"missing manifest: {path.relative_to(ROOT)}")
        return []
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            findings.append(f"{path.name}:{i}: invalid JSON ({exc})")
    return rows


def support_for(rows: list[dict], role: str) -> dict[str, dict[str, set[str]]]:
    support = {act: {"positive": set(), "negative": set()} for act in ACTS}
    for row in rows:
        if row.get("data_role") != role:
            continue
        family = row["scenario_family_id"]
        for act in row.get("expected_acts") or []:
            if act in support:
                support[act]["positive"].add(family)
        for act in row.get("forbidden_acts") or []:
            if act in support:
                support[act]["negative"].add(family)
    return support


def _complete_act_state(row: dict) -> bool:
    expected = set(row.get("expected_acts") or [])
    forbidden = set(row.get("forbidden_acts") or [])
    ambiguous = set(row.get("ambiguous_acts") or [])
    return expected | forbidden | ambiguous == set(ACTS) and not (
        (expected & forbidden) or (expected & ambiguous) or (forbidden & ambiguous)
    )


def _source_mentions(path: Path, *needles: str) -> bool:
    source = path.read_text(encoding="utf-8")
    return any(needle in source for needle in needles)


def build_report() -> dict:
    findings: list[str] = []
    if (DATA_DIR / "final_diagnostic.jsonl").exists():
        findings.append("v2 data directory must not contain final_diagnostic.jsonl")
    if (DATA_DIR / "development.jsonl").exists():
        findings.append("active v2 data must not contain development.jsonl after redesign")

    by_role = {role: load_rows(DATA_DIR / f"{role}.jsonl", findings) for role in ROLES}
    all_rows = [row for rows in by_role.values() for row in rows]
    registry = json.loads(FAMILIES_FILE.read_text(encoding="utf-8")) if FAMILIES_FILE.is_file() else {}

    ids = [row.get("example_id") for row in all_rows]
    if len(ids) != len(set(ids)):
        findings.append("duplicate example_id values")

    family_roles: dict[str, set[str]] = defaultdict(set)
    texts: dict[str, str] = {}
    for row in all_rows:
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            findings.append(f"{row.get('example_id')}: missing {missing}")
            continue
        if row["data_role"] not in ROLES:
            findings.append(f"{row['example_id']}: illegal data_role {row['data_role']}")
        if str(row["scenario_family_id"]).startswith("FD"):
            findings.append(f"{row['example_id']}: v1 final family leaked")
        if row["language"] not in LANGUAGES:
            findings.append(f"{row['example_id']}: unexpected language")
        family = row["scenario_family_id"]
        family_roles[family].add(row["data_role"])
        key = row["text"].strip()
        if key in texts and texts[key] != row["example_id"]:
            findings.append(f"duplicate text across {texts[key]} and {row['example_id']}")
        texts[key] = row["example_id"]
        overlap = set(row["expected_acts"]) & set(row["forbidden_acts"])
        if overlap:
            findings.append(f"{row['example_id']}: expected/forbidden overlap {sorted(overlap)}")
        if "raw_body" in row:
            findings.append(f"{row['example_id']}: raw_body is not allowed")
        if row["provenance"].get("not_from_final_diagnostic") is not True:
            findings.append(f"{row['example_id']}: provenance must declare not_from_final_diagnostic")
        if "predicted_acts" in row:
            findings.append(f"{row['example_id']}: labels must be authored before predictions")
        if family in ADAPTIVE_QUARANTINE_FAMILIES and row["data_role"] in {"prototype", MODEL_SCREEN_ROLE}:
            findings.append(f"{row['example_id']}: adaptive family {family} cannot enter {row['data_role']}")
        if family in CONTAMINATED_FORMER_PROTOTYPE_FAMILIES and row["data_role"] != THRESHOLD_DEV_ROLE:
            findings.append(f"{row['example_id']}: contaminated former prototype {family} must be threshold_dev")
        if row["data_role"] in {"prototype", MODEL_SCREEN_ROLE} and not _complete_act_state(row):
            findings.append(f"{row['example_id']}: {row['data_role']} row lacks complete 7-act state coverage")

    for family, roles in family_roles.items():
        if len(roles) != 1:
            findings.append(f"{family}: spans roles {sorted(roles)}")

    by_family_members: dict[str, list[dict]] = defaultdict(list)
    for row in all_rows:
        by_family_members[row["scenario_family_id"]].append(row)
    for family, members in by_family_members.items():
        roots = [row for row in members if row["is_translation_of"] is None]
        if len(roots) != 1:
            findings.append(f"{family}: expected exactly one root, found {len(roots)}")
            continue
        root_id = roots[0]["example_id"]
        if roots[0]["language"] != "en":
            findings.append(f"{family}: independent root must be English")
        for row in members:
            if row["is_translation_of"] and row["is_translation_of"] != root_id:
                findings.append(f"{row['example_id']}: translation pointer does not match family root")

    proto_support = support_for(by_role["prototype"], "prototype")
    support_table = {}
    for act in ACTS:
        n_pos = len(proto_support[act]["positive"])
        n_neg = len(proto_support[act]["negative"])
        declared = (registry.get("prototype_support") or {}).get(act, {})
        if n_pos >= MIN_PROTOTYPE_POSITIVE_FAMILIES and n_neg >= MIN_PROTOTYPE_NEGATIVE_FAMILIES:
            status = PROTOTYPE_SUPPORT_ADEQUATE
        else:
            status = PROTOTYPE_SUPPORT_INCONCLUSIVE
            if declared.get("status") != PROTOTYPE_SUPPORT_INCONCLUSIVE:
                findings.append(
                    f"prototype {act} has pos={n_pos} neg={n_neg}; mark PROTOTYPE_SUPPORT_INCONCLUSIVE or add families"
                )
        if n_pos == 0 or n_neg == 0:
            findings.append(f"prototype missing positive or negative family for {act}")
        support_table[act] = {
            "positive_families": sorted(proto_support[act]["positive"]),
            "negative_families": sorted(proto_support[act]["negative"]),
            "n_positive": n_pos,
            "n_negative": n_neg,
            "status": status,
        }

    registry_ids = {entry["family_id"] for entry in registry.get("families", [])}
    data_ids = set(family_roles)
    if registry_ids != data_ids:
        findings.append(
            f"registry/data family mismatch extra={sorted(data_ids - registry_ids)} "
            f"missing={sorted(registry_ids - data_ids)}"
        )
    if registry.get("v1_final_diagnostic_excluded") is not True:
        findings.append("registry must declare v1_final_diagnostic_excluded")
    if registry.get("no_v2_final_confirmation_set") is not True:
        findings.append("registry must declare that no v2 final set exists yet")
    if registry.get("final_confirmation_exists") is True:
        findings.append("v2 final confirmation must not exist yet")
    if any(entry.get("role") == "final_diagnostic" for entry in registry.get("families", [])):
        findings.append("registry must not list a v2 final_diagnostic role")
    if registry.get("lockbox_excluded") is not True:
        findings.append("registry must exclude the lockbox")
    if registry.get("public_calibration_excluded_from_fit") is not True:
        findings.append("registry must exclude public calibration from fit/tuning")

    if V1_FINAL.is_file():
        v1_final_texts = set()
        for line in V1_FINAL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                v1_final_texts.add(json.loads(line)["text"])
        leaked = [row["example_id"] for row in all_rows if row["text"] in v1_final_texts]
        if leaked:
            findings.append(f"v1 final diagnostic texts reused: {leaked}")

    threshold_src = (HERE / "run_classifier_screen.py").read_text(encoding="utf-8")
    if "load_model_screen_rows" in threshold_src and "stage" not in threshold_src:
        findings.append("classifier screen must stage-isolate model_screen from threshold selection")
    classifier_src = (HERE / "classifier.py").read_text(encoding="utf-8")
    if "refuse_wrong_role_for_threshold" not in classifier_src:
        findings.append("classifier must refuse model_screen during threshold selection")
    if "refuse_wrong_role_for_model_selection" not in classifier_src:
        findings.append("classifier must refuse threshold_dev during model selection")
    if "evaluate_candidate_status" not in classifier_src:
        findings.append("model-selection policy must be machine-enforced")

    for path in HERE.glob("*.py"):
        if path.name == "validate_data.py":
            continue
        source = path.read_text(encoding="utf-8")
        if path.name not in {"embedding_core.py"} and "fixtures/adversarial/lockbox" in source:
            findings.append(f"{path.name} mentions lockbox")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("submission"):
                        findings.append(f"{path.name} imports production submission")
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("submission"):
                findings.append(f"{path.name} imports production submission")
        if path.name in {
            "run_encode.py",
            "run_representation_screen.py",
            "run_classifier_screen.py",
            "embedding_backend.py",
            "classifier.py",
            "representation.py",
            "policy.py",
        } and "final_diagnostic.jsonl" in source:
            findings.append(f"{path.name} must not reference v1 final for modelling")

    freeze_path = HERE / "freeze_manifest.json"
    if not freeze_path.is_file():
        findings.append("missing freeze_manifest.json")
    else:
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        if freeze.get("protocol_status") != "FROZEN_FOR_SCREENING":
            findings.append("freeze_manifest protocol_status must be FROZEN_FOR_SCREENING")
        if freeze.get("protocol_revision") != PROTOCOL_REVISION:
            findings.append("freeze_manifest protocol_revision must be POST_FINAL_PRE_INFERENCE_AUDIT")
        if freeze.get("final_confirmation_exists") is not False:
            findings.append("freeze_manifest must declare final_confirmation_exists false")
        if freeze.get("model_screen_status") != MODEL_SCREEN_STATUS:
            findings.append("freeze_manifest must declare model_screen SEALED_UNOPENED")
        if freeze.get("pre_redesign_encodes_invalid_for_comparison") is not True:
            findings.append("freeze_manifest must invalidate pre-redesign encodes")
        if freeze.get("historical_pre_redesign_encodes_cannot_satisfy_this_freeze") is not True:
            findings.append("freeze_manifest must refuse historical encodes as current evidence")
        if freeze.get("language_consistency_is_promising_gate") is not False:
            findings.append("FR/NL consistency must not be a PROMISING gate")
        if freeze.get("config_hash") == "58e51c0e9785baf8d1478998c55df6fd3e2c7278e5ba16c91364d2996602e06d":
            findings.append("post-redesign config_hash must not equal the pre-redesign encode hash")
        if freeze.get("config_hash") == SUPERSEDED_FREEZE_CONFIG_HASH:
            findings.append("canonical freeze must not equal the superseded pre-final-audit freeze")
        if freeze.get("supersedes") != SUPERSEDED_FREEZE_CONFIG_HASH:
            findings.append("canonical freeze must record the superseded pre-final-audit hash")
        sha_file = DATA_DIR / "DATA_SHA256.txt"
        if sha_file.is_file():
            listed = {}
            for line in sha_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    digest, name = line.split()
                    listed[name] = digest
            data_hashes = freeze.get("data") or {}
            for name, digest in data_hashes.items():
                filename = f"{name}.jsonl" if name != "scenario_families" else "scenario_families.json"
                if listed.get(filename) != digest:
                    findings.append(f"DATA_SHA256 mismatch for {filename}")

    if LANGUAGE_CONSISTENCY_IS_PROMISING_GATE:
        findings.append("language consistency must not be a PROMISING gate after the final audit")
    hard_ids = set(HARD_EMPTY_PREDICTION_CONTROLS)
    if "MS16_automated_ticket_receipt" in hard_ids:
        findings.append("MS16 must not be a hard empty-prediction control")
    if "MS14_no_act_index_plan" not in hard_ids or "MS15_insufficiency_greeting" not in hard_ids:
        findings.append("MS14 and MS15 must remain hard empty-prediction controls")
    if "MS16_automated_ticket_receipt" not in DIAGNOSTIC_CONTROLS:
        findings.append("MS16 must be recorded as a diagnostic control")

    recodes = {
        "V2P10_complaint_neg_neutral_registry_backlog": "FYI",
        "V2P11_escalation_partners_meeting_agenda": "COMPLAINT",
        "PF07_apology_fault": "FYI",
        "V2P07_apology_ownership_missed_exhibit": "FYI",
        "PF12_complaint_near_negative_third_party": "FYI",
        "MS18_withdrawn_occupancy_schedule": "FYI",
    }
    for family, act in recodes.items():
        members = [row for row in all_rows if row["scenario_family_id"] == family]
        if not members:
            findings.append(f"missing recoded family {family}")
            continue
        for row in members:
            if (row.get("act_states") or {}).get(act) != "AMBIGUOUS":
                findings.append(f"{row['example_id']}: {act} must be AMBIGUOUS after final audit")
            if act in (row.get("forbidden_acts") or []):
                findings.append(f"{row['example_id']}: {act} must not remain forbidden")
            if act in (row.get("expected_acts") or []):
                findings.append(f"{row['example_id']}: recode must not create POSITIVE gold")
    ms18_roots = [
        row
        for row in all_rows
        if row["scenario_family_id"] == "MS18_withdrawn_occupancy_schedule" and row.get("is_translation_of") is None
    ]
    if ms18_roots and "REQUEST" not in (ms18_roots[0].get("forbidden_acts") or []):
        findings.append("MS18 REQUEST must remain a hard near-negative")

    superseded = HERE / "freeze_manifest.pre_final_audit.json"
    if not superseded.is_file():
        findings.append("missing freeze_manifest.pre_final_audit.json historical freeze")
    else:
        old = json.loads(superseded.read_text(encoding="utf-8"))
        if old.get("protocol_status") != "SUPERSEDED_BEFORE_INFERENCE":
            findings.append("pre-final-audit freeze must be marked SUPERSEDED_BEFORE_INFERENCE")
        if old.get("historical_config_hash") != SUPERSEDED_FREEZE_CONFIG_HASH:
            findings.append("pre-final-audit freeze must preserve the historical config hash")

    encode_src = (HERE / "run_encode.py").read_text(encoding="utf-8")
    if "load_fit_dev_rows" not in encode_src:
        findings.append("run_encode must load fit_dev rows for Phase A")
    if "require_frozen_threshold_for_model_screen" not in encode_src:
        findings.append("model_screen encode must require frozen thresholds")

    return {
        "status": "PASS" if not findings else "FAIL",
        "findings": findings,
        "counts": {
            "prototype": len(by_role["prototype"]),
            "threshold_dev": len(by_role["threshold_dev"]),
            "model_screen": len(by_role["model_screen"]),
            "prototype_families": len({row["scenario_family_id"] for row in by_role["prototype"]}),
            "threshold_dev_families": len({row["scenario_family_id"] for row in by_role["threshold_dev"]}),
            "model_screen_families": len({row["scenario_family_id"] for row in by_role["model_screen"]}),
        },
        "prototype_support": support_table,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = build_report()
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.report:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
