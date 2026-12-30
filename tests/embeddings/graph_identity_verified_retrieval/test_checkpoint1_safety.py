"""Checkpoint 1 safety tests. Hash-only on prior sealed finals. No model load."""

from __future__ import annotations

import hashlib
from pathlib import Path

from tests.helpers import ROOT
from tests.helpers.embeddings.graph_identity_hybrid import EXPERIMENT, PRIOR_HYBRID

SEALED_PRIOR_FINAL_RUNTIME = PRIOR_HYBRID / "data" / "final" / "runtime.jsonl"
SEALED_PRIOR_FINAL_GOLD = PRIOR_HYBRID / "data" / "final" / "gold.jsonl"
PUBLISHED_FINAL_RUNTIME_SHA = (
    "973f3840ed80bfbe7ed691b15dd0a74cdb815e3762f78bf29436f456a94cd93a"
)
PUBLISHED_FINAL_GOLD_SHA = (
    "8dec76ece7695d3ac713dd4a1283b39cf2e33eaedc378a488669fc9ef0bf7f18"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_prior_sealed_final_unopened_hash_only() -> None:
    """Confirm prior sealed files exist and match published hashes. Do not parse."""
    assert SEALED_PRIOR_FINAL_RUNTIME.is_file()
    assert SEALED_PRIOR_FINAL_GOLD.is_file()
    assert _sha256(SEALED_PRIOR_FINAL_RUNTIME) == PUBLISHED_FINAL_RUNTIME_SHA
    assert _sha256(SEALED_PRIOR_FINAL_GOLD) == PUBLISHED_FINAL_GOLD_SHA


def test_production_isolation_and_evaluation_namespace() -> None:
    assert (EXPERIMENT / "src").is_dir()
    data = EXPERIMENT / "data"
    assert data.is_dir()
    assert (data / "development" / "runtime.jsonl").is_file()
    assert (data / "final" / "runtime.jsonl").is_file()
    assert (EXPERIMENT / "evaluation" / "development_raw.jsonl").is_file()
    assert not (data / "final" / "evaluation").exists()


def test_dockerfile_and_run_full_still_present_unmodified_by_absence_of_experiment_import() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    run_full = (ROOT / "tools" / "run_full.sh").read_text(encoding="utf-8")
    assert "graph_identity_verified_retrieval" not in dockerfile
    assert "graph_identity_verified_retrieval" not in run_full
    submission_src = ROOT / "submission" / "src"
    for path in submission_src.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "graph_identity_verified_retrieval" not in text
        assert "graph_identity_hybrid" not in text
