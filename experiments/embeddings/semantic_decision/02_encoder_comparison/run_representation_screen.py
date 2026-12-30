#!/usr/bin/env python3
"""Representation-separability screen for one encoded embedding-v2 candidate.

Diagnostic only. Does not select the winning model.
Do not run this script as part of the redesign task.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:  # pragma: no cover
    from .classifier import build_prototype_bank
    from .embedding_core import (
        CLASSIFIER_PATH,
        FIT_DEV_ENCODE_ROOT,
        FIT_DEV_REPRESENTATION_ROOT,
        ORIGINAL_PRE_INFERENCE_CONFIG_HASH,
        POLICY_PATH,
        REPRESENTATION_PATH,
        load_prototype_rows,
        load_threshold_dev_rows,
        original_protocol_config_hash,
        refuse_historical_encode_report,
        refuse_pre_redesign_output,
        sha256_file,
        write_json,
    )
    from .representation import representation_report
except ImportError:  # pragma: no cover
    from classifier import build_prototype_bank
    from embedding_core import (
        CLASSIFIER_PATH,
        FIT_DEV_ENCODE_ROOT,
        FIT_DEV_REPRESENTATION_ROOT,
        ORIGINAL_PRE_INFERENCE_CONFIG_HASH,
        POLICY_PATH,
        REPRESENTATION_PATH,
        load_prototype_rows,
        load_threshold_dev_rows,
        original_protocol_config_hash,
        refuse_historical_encode_report,
        refuse_pre_redesign_output,
        sha256_file,
        write_json,
    )
    from representation import representation_report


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--encoded", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    encoded_path = args.encoded or (FIT_DEV_ENCODE_ROOT / args.model_key / "encoded_items.jsonl")
    encoded = load_encoded(encoded_path)
    encode_report_path = encoded_path.with_name("encode_report.json")
    encode_report = json.loads(encode_report_path.read_text(encoding="utf-8"))
    if encode_report.get("phase") != "fit_dev":
        raise ValueError("representation diagnostics require a fit_dev encode")
    if encode_report.get("model_screen_encoded") is not False:
        raise ValueError("representation diagnostics must not use a model_screen encode")
    if sorted(encode_report.get("encoded_roles") or []) != ["prototype", "threshold_dev"]:
        raise ValueError("representation diagnostics allow only prototype + threshold_dev")
    protocol_hash = original_protocol_config_hash()
    if encode_report.get("config_hash") != protocol_hash:
        raise ValueError("encode report config_hash does not match the original protocol freeze")
    vectors = {row["example_id"]: row["vector"] for row in encoded if row.get("supported")}
    if any(row.get("data_role") == "model_screen" for row in encoded):
        raise ValueError("encoded items include model_screen; Phase B must not load them")
    prototype = load_prototype_rows()
    threshold_dev = load_threshold_dev_rows()
    if any(row["data_role"] == "model_screen" for row in prototype + threshold_dev):
        raise ValueError("representation screen must not load model_screen")
    bank = build_prototype_bank(prototype, vectors)
    report = {
        "model_key": args.model_key,
        "model_id": encode_report.get("model_id"),
        "model_revision": encode_report.get("model_revision"),
        "tokenizer_revision": encode_report.get("tokenizer_revision"),
        "phase": "fit_dev",
        "selects_winning_model": False,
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
        "implementation_hashes": {
            "classifier": sha256_file(CLASSIFIER_PATH),
            "representation": sha256_file(REPRESENTATION_PATH),
            "policy": sha256_file(POLICY_PATH),
        },
        "cosine_implementation": "true_cosine_l2_renormalize_then_dot",
        "representation": representation_report(prototype, threshold_dev, vectors, bank),
    }
    output_dir = args.output_dir or (FIT_DEV_REPRESENTATION_ROOT / args.model_key)
    refuse_pre_redesign_output(output_dir)
    write_json(output_dir / "representation_report.json", report)
    compact = {
        act: {
            "verdict": payload["verdict"],
            "gap": payload["near_negative_separation_gap"],
            "reason": payload["reason"],
        }
        for act, payload in report["representation"]["by_act"].items()
    }
    print(json.dumps({"model_key": args.model_key, "by_act": compact, "selects_winning_model": False}, indent=2))


if __name__ == "__main__":
    main()
