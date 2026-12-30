"""Evaluator pre-score freeze integrity. Does not execute Qwen or open final."""

from __future__ import annotations

import json

from evaluation.artifacts import EVALUATOR_SOURCE_FILES, sha256_file
from tests.helpers.embeddings.graph_identity_hybrid import EXPERIMENT

EVAL = EXPERIMENT / "evaluation"


def test_evaluator_manifest_sealed_before_execution() -> None:
    manifest_path = EVAL / "evaluator_manifest.json"
    sidecar = EVAL / "EVALUATOR_MANIFEST_SHA256.txt"
    listed = sidecar.read_text(encoding="utf-8").split()[0]
    assert sha256_file(manifest_path) == listed
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["experiment_id"] == "graph_identity_verified_retrieval_v1"
    assert manifest["final_access"] is False
    assert manifest["model_execution_not_yet_started"] is True
    assert manifest["protocol_sha256"] == "857d9da20401336bb45a74c3524576275353e461c74d07ed197b3fb6af332443"
    assert manifest["implementation_manifest_sha256"] == "a5083be93d2872a26ecfe723526725388a89efdfd17d5a606a2b1a1179432205"
    assert manifest["benchmark_manifest_sha256"] == "f17ee605b279e0a03804ba277523f739fe4eedcb04fa93a5aec22631b15f018b"
    for name in EVALUATOR_SOURCE_FILES:
        assert sha256_file(EVAL / name) == manifest["evaluator_source_sha256"][name]
