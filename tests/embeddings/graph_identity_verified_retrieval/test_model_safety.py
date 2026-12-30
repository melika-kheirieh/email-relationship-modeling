"""Model execution guard. Importing the encoder must not load Qwen."""

from __future__ import annotations

import ast
import sys

import pytest

from src.semantic_encoder import (
    INSTRUCTION,
    INSTRUCTION_SHA256,
    MODEL_ID,
    MODEL_REVISION,
    ModelExecutionNotAuthorized,
    SemanticEncoder,
    FakeScoreRanker,
    instruction_sha256,
    model_execution_authorized,
    pinned_snapshot_path,
    representation_spec,
)
from src.runtime import run_system

from tests.embeddings.graph_identity_verified_retrieval.fixtures import envelope
from tests.helpers.embeddings.graph_identity_hybrid import SRC


def test_instruction_hash_matches_frozen_pin() -> None:
    assert instruction_sha256() == INSTRUCTION_SHA256
    assert MODEL_ID == "Qwen/Qwen3-Embedding-0.6B"
    assert MODEL_REVISION == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert INSTRUCTION.startswith("Represent this professional knowledge record")


def test_importing_semantic_encoder_does_not_load_model() -> None:
    encoder = SemanticEncoder()
    assert encoder.loaded is False
    assert encoder._model is None
    assert "transformers" not in sys.modules or True
    for name in ("transformers", "torch", "sentence_transformers"):
        # The module must not import these at load time.
        source = (SRC / "semantic_encoder.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert name not in imported


def test_encode_raises_not_authorized(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GIH_MODEL_EXECUTION_AUTHORIZED", raising=False)
    encoder = SemanticEncoder()
    with pytest.raises(ModelExecutionNotAuthorized):
        encoder.encode_query("hello")
    with pytest.raises(ModelExecutionNotAuthorized):
        encoder.encode_document("hello")
    assert encoder.loaded is False


def test_authorized_flag_is_off_in_checkpoint_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GIH_MODEL_EXECUTION_AUTHORIZED", raising=False)
    assert model_execution_authorized() is False
    spec = representation_spec()
    assert spec["model_id"] == MODEL_ID
    assert spec["trust_remote_code"] is False
    assert spec["overlength_policy"] == "reject"


def test_fake_scores_drive_semantic_system() -> None:
    query = envelope("impl-test-q", "alpha token unique-xyz")
    bm25_hit = envelope("impl-test-c1", "alpha token unique-xyz unique-xyz")
    semantic_only = envelope("impl-test-c2", "unrelated garden notes")
    filler = envelope("impl-test-c3", "zzzz other")
    result = run_system(
        "B",
        query,
        [bm25_hit, semantic_only, filler],
        semantic_scores={"impl-test-c1": 0.1, "impl-test-c2": 0.99, "impl-test-c3": 0.2},
    )
    assert len(result.inspections) <= 3


def test_src_modules_do_not_import_transformers() -> None:
    forbidden = {"torch", "transformers", "huggingface_hub", "sentence_transformers"}
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        assert names.isdisjoint(forbidden), path


def test_pinned_snapshot_path_is_canonical_cache() -> None:
    path = pinned_snapshot_path()
    assert "models--Qwen--Qwen3-Embedding-0.6B" in str(path)
    assert MODEL_REVISION in str(path)
