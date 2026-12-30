#!/usr/bin/env python3
"""Build v3 development pool, confirmation set, folds, and freeze.

Does not fit a classifier. Does not encode confirmation. Reads v2 JSONL
and Qwen encodes as immutable historical inputs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from confirmation_spec import CONFIRMATION_FAMILIES
from embedding_core import (
    ACTS,
    sha256_file,
    write_json,
    write_jsonl,
)
from folds import assign_folds
from policy import (
    CONFIRMATION_STATUS,
    DEVELOPMENT_STATUS,
    FOLD_COUNT,
    FOLD_RANDOM_STATE,
    INDEPENDENCE_FORBIDDEN,
    PROTOCOL_REVISION,
    PROTOCOL_STATUS,
)
from representation import assert_historical_vector_matches_spec, format_qwen_input, representation_spec

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
V2_DATA = ROOT / "experiments" / "embedding" / "v2" / "data"
V2_QWEN_FIT = ROOT / "experiments" / "embedding" / "v2" / "runs" / "post_redesign" / "fit_dev" / "encode" / "qwen3_06b"
V2_QWEN_SCREEN = ROOT / "experiments" / "embedding" / "v2" / "runs" / "post_redesign" / "model_screen" / "encode" / "qwen3_06b"
OUT = HERE / "data"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def build_development() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, source_role in (
        ("prototype.jsonl", "prototype"),
        ("threshold_dev.jsonl", "threshold_dev"),
        ("model_screen.jsonl", "model_screen"),
    ):
        for row in _load_jsonl(V2_DATA / name):
            if row.get("is_translation_of") is not None:
                continue
            if row.get("language") != "en":
                continue
            item = dict(row)
            item["data_role"] = "development"
            item["v3_split"] = "development"
            item["historical_v2_role"] = source_role
            item["historical_source"] = "embedding-v2"
            item["opened_v2_model_screen_is_development"] = source_role == "model_screen"
            item["valid_for_v3_holdout"] = False
            item["english_root_only_primary"] = True
            rows.append(item)
    families = [row["scenario_family_id"] for row in rows]
    if len(families) != len(set(families)):
        raise ValueError("duplicate development families")
    if len(rows) != 66:
        raise ValueError(f"expected 66 English-root development families, found {len(rows)}")
    return rows


def build_confirmation() -> list[dict[str, Any]]:
    rows = []
    for spec in CONFIRMATION_FAMILIES:
        if spec["independence_class"] in INDEPENDENCE_FORBIDDEN:
            raise ValueError(f"{spec['scenario_family_id']} has forbidden independence class")
        family = spec["scenario_family_id"]
        example_id = f"conf_{family.split('_', 1)[0].lower()}_en"
        row = {
            **spec,
            "example_id": example_id,
            "data_role": "confirmation",
            "v3_split": "confirmation",
            "provenance": {
                "source_type": "authored_for_v3_confirmation",
                "stage": "pre_fit",
                "rubric_ref": "docs/TONE_RUBRIC.md#communicative-acts",
                "not_from_v1_final": True,
                "not_from_v2_copy": True,
                "authored_before_v3_fit": True,
            },
        }
        rows.append(row)
    return rows


def import_historical_vectors(development: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {}
    sources = {
        "fit_dev": V2_QWEN_FIT / "encoded_items.jsonl",
        "model_screen": V2_QWEN_SCREEN / "encoded_items.jsonl",
    }
    for source, path in sources.items():
        if not path.is_file():
            raise ValueError(f"missing historical Qwen encode {path}")
        for item in _load_jsonl(path):
            if item.get("language") != "en":
                continue
            payload = dict(item)
            payload["historical_encode_source"] = source
            payload["status"] = "HISTORICAL_DEVELOPMENT_REPRESENTATION"
            payload["not_fresh_evaluation_evidence"] = True
            assert_historical_vector_matches_spec(payload)
            expected = format_qwen_input(str(payload["text"]))
            if payload.get("formatted_text") != expected:
                raise ValueError(f"{payload['example_id']} formatted_text mismatch")
            by_id[payload["example_id"]] = payload
    missing = [row["example_id"] for row in development if row["example_id"] not in by_id]
    if missing:
        raise ValueError(f"missing historical Qwen vectors for {missing[:5]}")
    return [by_id[row["example_id"]] for row in development]


def support_table(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    table = {act: {"POSITIVE": 0, "NEGATIVE": 0, "AMBIGUOUS": 0} for act in ACTS}
    for row in rows:
        for act in ACTS:
            table[act][row["act_states"][act]] += 1
    return table


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    development = build_development()
    confirmation = build_confirmation()
    vectors = import_historical_vectors(development)
    assignment = assign_folds(development)
    if len(assignment) != len(development):
        raise ValueError("fold assignment incomplete")
    write_jsonl(OUT / "development.jsonl", development)
    write_jsonl(OUT / "confirmation.jsonl", confirmation)
    write_jsonl(OUT / "historical_qwen_development_vectors.jsonl", vectors)
    families = {
        "development_english_root_families": [row["scenario_family_id"] for row in development],
        "confirmation_families": [
            {
                "scenario_family_id": row["scenario_family_id"],
                "independence_class": row["independence_class"],
                "independence_note": row["independence_note"],
                "expected_acts": row["expected_acts"],
                "control_gate": row.get("control_gate"),
            }
            for row in confirmation
        ],
    }
    write_json(OUT / "scenario_families.json", families)
    fold_payload = {
        "n_splits": FOLD_COUNT,
        "random_state": FOLD_RANDOM_STATE,
        "unit": "english_root_family",
        "persisted_before_fit": True,
        "assignment": assignment,
        "stratum_by_family": {
            row["scenario_family_id"]: (
                row["expected_acts"][0] if len(row["expected_acts"]) == 1 else "OTHER"
            )
            for row in development
        },
    }
    write_json(OUT / "folds.json", fold_payload)
    spec = representation_spec()
    vector_prov = {
        "status": "HISTORICAL DEVELOPMENT REPRESENTATIONS",
        "not_fresh_evaluation_evidence": True,
        "n_english_roots": len(vectors),
        "representation": spec,
        "sources": {
            "fit_dev_encode_report": sha256_file(V2_QWEN_FIT / "encode_report.json"),
            "model_screen_encode_report": sha256_file(V2_QWEN_SCREEN / "encode_report.json"),
        },
    }
    write_json(OUT / "HISTORICAL_QWEN_DEVELOPMENT.json", vector_prov)
    from embedding_core import freeze_payload, config_hash as live_hash

    manifest = {
        **freeze_payload(),
        "data_hashes": {
            "development": sha256_file(OUT / "development.jsonl"),
            "confirmation": sha256_file(OUT / "confirmation.jsonl"),
            "folds": sha256_file(OUT / "folds.json"),
            "historical_qwen_vectors": sha256_file(OUT / "historical_qwen_development_vectors.jsonl"),
            "scenario_families": sha256_file(OUT / "scenario_families.json"),
        },
        "development_english_root_families": len(development),
        "confirmation_english_root_families": len(confirmation),
        "development_act_support": support_table(development),
        "confirmation_act_support": support_table(confirmation),
        "no_v3_classifier_predictions_exist": True,
        "no_qwen_confirmation_embeddings_exist": True,
        "confirmation_sha256": sha256_file(OUT / "confirmation.jsonl"),
        "v2_immutable": True,
        "v1_immutable": True,
    }
    digest = live_hash()
    manifest["config_hash"] = digest
    write_json(HERE / "freeze_manifest.json", manifest)
    sha_lines = [
        f"{manifest['data_hashes']['development']}  development.jsonl",
        f"{manifest['data_hashes']['confirmation']}  confirmation.jsonl",
        f"{manifest['data_hashes']['folds']}  folds.json",
    ]
    (OUT / "DATA_SHA256.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "development_families": len(development),
                "confirmation_families": len(confirmation),
                "vectors": len(vectors),
                "confirmation_status": CONFIRMATION_STATUS,
                "development_status": DEVELOPMENT_STATUS,
                "protocol_status": PROTOCOL_STATUS,
                "protocol_revision": PROTOCOL_REVISION,
                "config_hash": manifest["config_hash"],
                "confirmation_sha256": manifest["data_hashes"]["confirmation"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
