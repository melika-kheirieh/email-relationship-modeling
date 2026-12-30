"""Program-level closeout consistency guards. Never parse sealed final datasets."""

from __future__ import annotations

import json
from pathlib import Path

from tests.helpers import ROOT

README = ROOT / "README.md"
HUMAN_CLOSEOUT = ROOT / "docs" / "embeddings" / "FINAL.md"
MACHINE_CLOSEOUT = ROOT / "experiments" / "embeddings" / "FINAL.json"


def _load_closeout() -> dict:
    return json.loads(MACHINE_CLOSEOUT.read_text(encoding="utf-8"))


def test_program_closeout_is_consistent_across_canonical_surfaces() -> None:
    payload = _load_closeout()
    readme = README.read_text(encoding="utf-8")
    closeout = HUMAN_CLOSEOUT.read_text(encoding="utf-8")

    assert payload["program_status"] == "CLOSED_NO_INTEGRATION"
    assert payload["semantic_decision"]["status"] == "CLOSED_NO_INTEGRATION"
    assert payload["candidate_generation"]["status"] == "CLOSED_NO_INTEGRATION"
    assert payload["hybrid_verification"]["status"] == "CLOSED_NO_INTEGRATION"
    assert payload["production_changed"] is False

    assert "CLOSED_NO_INTEGRATION" in readme
    assert "CLOSED_NO_INTEGRATION" in closeout
    assert "docs/embeddings/FINAL.md" in readme
    assert "tested designs" in closeout.lower()
    assert "Production remains deterministic, offline, and evidence-gated." in closeout


def test_canonical_document_paths_exist() -> None:
    payload = _load_closeout()

    for rel in payload["canonical_documents"].values():
        assert (ROOT / Path(rel)).is_file(), rel

    experiment_root = ROOT / "experiments" / "embeddings"
    assert (experiment_root / payload["semantic_decision"]["canonical_closeout"]).is_file()

    hybrids = payload["hybrid_verification"]
    for key in ("verified_semantic_deduplication", "graph_identity_verified_retrieval"):
        track = hybrids[key]
        assert track["status"] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
        assert track["final_status"] == "SEALED_UNOPENED"
        assert track["final_opened"] is False
        assert (experiment_root / track["canonical_closeout"]).is_file()


def test_candidate_generation_finals_remain_declared_unopened() -> None:
    candidate = _load_closeout()["candidate_generation"]

    for key in ("evidence_retrieval", "semantic_linking", "semantic_deduplication"):
        assert candidate[key] == "CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED"
    assert candidate["further_experiments_planned"] is False
