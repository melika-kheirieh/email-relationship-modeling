"""Architecture, path, and provenance guards for the embedding migration. No model download."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

from tests.helpers.embeddings.semantic_decision import (
    DOCS,
    HISTORICAL_SD_FINAL_SHA256,
    ROOT,
    SD,
    SD01,
    SD02,
    SD03,
    SD_FINAL_JSON,
    UMBRELLA_FINAL_JSON,
)

MIGRATION = ROOT / "experiments" / "embeddings" / "MIGRATION.json"
PRODUCTION_REQS = ROOT / "requirements.txt"
SUBMISSION_SRC = ROOT / "submission" / "src"
CAND_EXP = ROOT / "experiments" / "embeddings" / "candidate_generation"
CAND_DOCS = ROOT / "docs" / "embeddings" / "candidate_generation"
FORBIDDEN_CAND_SUBDIRS = (
    "shared",
)


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_canonical_architecture_exists_without_old_trees():
    assert (ROOT / "experiments" / "embeddings" / "README.md").is_file()
    assert (ROOT / "docs" / "embeddings" / "README.md").is_file()
    assert (DOCS / "FINAL.md").is_file()
    assert (DOCS / "PORTABILITY.md").is_file()
    assert (SD / "README.md").is_file()
    assert SD01.is_dir() and SD02.is_dir() and SD03.is_dir()
    assert CAND_EXP.is_dir() and (CAND_EXP / "README.md").is_file()
    assert CAND_DOCS.is_dir() and (CAND_DOCS / "README.md").is_file()
    assert not (ROOT / "experiments" / "embedding").exists()
    assert not (ROOT / "docs" / "embedding").exists()
    assert not (ROOT / "experiments" / "embedding_shadow").exists()


def test_closed_candidate_tracks_remain_closed_and_shared_absent():
    payload = _load(UMBRELLA_FINAL_JSON)
    cand = payload["candidate_generation"]
    assert cand["semantic_linking"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert cand["evidence_retrieval"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert cand["semantic_deduplication"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert cand["further_experiments_planned"] is False
    for name in FORBIDDEN_CAND_SUBDIRS:
        assert not (CAND_EXP / name).exists(), name
        assert not (CAND_DOCS / name).exists(), name
    assert (CAND_EXP / "evidence_retrieval").is_dir()
    assert (CAND_DOCS / "evidence_retrieval").is_dir()
    assert (CAND_EXP / "semantic_linking").is_dir()
    assert (CAND_DOCS / "semantic_linking").is_dir()
    assert (CAND_EXP / "semantic_deduplication").is_dir()
    assert (CAND_DOCS / "semantic_deduplication").is_dir()
    text = (CAND_EXP / "README.md").read_text(encoding="utf-8")
    assert "high-recall candidate generators" in text or "semantically relevant candidates" in text
    assert "Semantic Linking" in text
    assert "Evidence Retrieval" in text
    assert "Semantic Deduplication" in text


def test_migration_manifest_records_preserved_hashes():
    manifest = _load(MIGRATION)
    assert manifest["migration_type"] == "provenance_preserving_path_migration"
    assert manifest["scientific_content_changed"] is False
    assert manifest["sealed_artifacts_rewritten"] is False
    assert manifest["historical_program"] == "semantic_decision"
    assert manifest["git_move_strategy"]["commit"] is False
    assert manifest["git_move_strategy"]["push"] is False
    checks = manifest["sealed_file_hash_checks"]
    assert len(checks) >= 60
    assert all(item["match"] is True for item in checks)
    historical = next(
        item for item in checks if item["new_path"].endswith("semantic_decision/FINAL.json")
    )
    # The migration record describes the historical event. Publication changes
    # local-path metadata, so its original digest is distinct from release bytes.
    assert manifest["record_scope"].startswith("Historical architecture migration.")
    assert historical["sha256_before"] == historical["sha256_after"] == (
        "a504d267df04dfb224fdb426e0bbb2c4438d1fb1fb3030455ddf685398d50685"
    )
    assert _sha(SD_FINAL_JSON) == HISTORICAL_SD_FINAL_SHA256


def test_production_isolation_unchanged_by_migration():
    assert PRODUCTION_REQS.read_text(encoding="utf-8").strip() == "pytest==9.1.1"
    assert SUBMISSION_SRC.is_dir()
    for path in SUBMISSION_SRC.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "experiments.embeddings" not in source
        assert "experiments.embedding" not in source
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("experiments.embedding")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("experiments.embedding")


def test_navigation_docs_use_conceptual_names():
    readme = (ROOT / "docs" / "embeddings" / "README.md").read_text(encoding="utf-8")
    exp = (ROOT / "experiments" / "embeddings" / "README.md").read_text(encoding="utf-8")
    for text in (readme, exp):
        assert "01 Prototype Margin" in text
        assert "02 Encoder Comparison" in text
        assert "03 Linear Probe" in text
        assert "Candidate Generation" in text
        assert "CLOSED_NO_INTEGRATION" in text or "CLOSED_NO_INTEGRATION" in _load(UMBRELLA_FINAL_JSON)["semantic_decision"]["status"]
    assert "embedding_authority = CANDIDATE_ONLY" not in (DOCS / "FINAL.md").read_text(encoding="utf-8")
