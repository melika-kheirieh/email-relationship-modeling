"""Hash-only benchmark seal tests. Do not parse sealed final content."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tests.helpers.embeddings.hybrid_vsd import EXPERIMENT, PROTOCOL_JSON, SRC

MANIFEST = EXPERIMENT / "benchmark_manifest.json"
MANIFEST_SHA = EXPERIMENT / "BENCHMARK_MANIFEST_SHA256.txt"
BLUEPRINT_SHA = EXPERIMENT / "BENCHMARK_BLUEPRINT_SHA256.txt"
DEV_SHA = EXPERIMENT / "DEVELOPMENT_SHA256.txt"
FINAL_SHA = EXPERIMENT / "FINAL_SHA256.txt"
IMPL_MANIFEST = EXPERIMENT / "implementation_manifest.json"
IMPL_MANIFEST_SHA = EXPERIMENT / "IMPLEMENTATION_MANIFEST_SHA256.txt"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_benchmark_manifest_hash_matches_disk() -> None:
    listed = MANIFEST_SHA.read_text(encoding="utf-8").split()[0]
    assert _sha(MANIFEST) == listed


def test_frozen_protocol_and_implementation_still_match() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert _sha(PROTOCOL_JSON) == manifest["protocol_sha256"]
    assert _sha(PROTOCOL_JSON) == "627b02c4791b9b33a6681d37b18eac3b71ff31fa90d320b4b39c865f0bce5135"
    assert _sha(IMPL_MANIFEST) == manifest["implementation_manifest_sha256"]
    assert _sha(IMPL_MANIFEST) == IMPL_MANIFEST_SHA.read_text(encoding="utf-8").split()[0]
    impl = json.loads(IMPL_MANIFEST.read_text(encoding="utf-8"))
    for name, expected in impl["source_sha256"].items():
        assert _sha(SRC / Path(name).name) == expected


def test_blueprint_and_development_hashes() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert _sha(EXPERIMENT / "benchmark_blueprint.json") == manifest["blueprint_sha256"]
    assert _sha(EXPERIMENT / "benchmark_blueprint.json") == BLUEPRINT_SHA.read_text(encoding="utf-8").split()[0]
    listed = {line.split()[-1]: line.split()[0] for line in DEV_SHA.read_text(encoding="utf-8").splitlines() if line.strip()}
    for rel, expected in listed.items():
        assert _sha(EXPERIMENT / rel) == expected
        assert manifest["file_sha256"][rel] == expected


def test_final_seal_is_hash_only() -> None:
    """Integrity check without parsing final JSONL content."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    listed = {line.split()[-1]: line.split()[0] for line in FINAL_SHA.read_text(encoding="utf-8").splitlines() if line.strip()}
    for rel, expected in listed.items():
        path = EXPERIMENT / rel
        assert path.is_file()
        digest = _sha(path)
        assert digest == expected
        assert manifest["file_sha256"][rel] == expected
        # Do not json.loads these files.
        assert "final" in rel


def test_development_structural_counts_only() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    gold_path = EXPERIMENT / "data" / "development" / "gold.jsonl"
    runtime_path = EXPERIMENT / "data" / "development" / "runtime.jsonl"
    gold = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    runtime = [json.loads(line) for line in runtime_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(gold) == manifest["development"]["n_families"] == 22
    assert len(runtime) == 22
    assert sum(1 for row in gold if row["label"] == "MATCH") == 12
    assert sum(1 for row in gold if row["label"] == "NO_MATCH") == 10
    assert all(len(row["candidates"]) == 8 for row in runtime)
    forbidden = {"gold_duplicate_record_id", "category", "dangerous_candidate_ids", "gold_label"}
    for row in runtime:
        assert not (set(row) & forbidden)
        assert not (set(row["incoming"]) & forbidden)


def test_benchmark_status_fields() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["benchmark_status"] == "BENCHMARK_FROZEN"
    assert manifest["development_status"] == "NOT_SCORED"
    assert manifest["final_status"] == "SEALED_UNOPENED"
    assert manifest["model_runs_before_freeze"] == 0
    assert manifest["embedding_runs_before_freeze"] == 0
    assert manifest["bm25_runs_before_freeze"] == 0
    assert manifest["verifier_runs_before_freeze"] == 0
    assert manifest["walk_runs_before_freeze"] == 0
    assert manifest["IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK"] is True
    assert manifest["old_sealed_final_access"] is False
