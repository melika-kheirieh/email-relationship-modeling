"""Path helper for Evidence Retrieval v1 tests. No model load."""

from __future__ import annotations

import sys

from tests.helpers import ROOT
EXPERIMENT = (
    ROOT
    / "experiments"
    / "embeddings"
    / "candidate_generation"
    / "evidence_retrieval"
)
DOCS = ROOT / "docs" / "embeddings" / "candidate_generation" / "evidence_retrieval"
CAND_EXP = ROOT / "experiments" / "embeddings" / "candidate_generation"
CAND_DOCS = ROOT / "docs" / "embeddings" / "candidate_generation"
SD = ROOT / "experiments" / "embeddings" / "semantic_decision"
SL = CAND_EXP / "semantic_linking"
SDUP = CAND_EXP / "semantic_deduplication"


def activate_src() -> None:
    """Put this experiment first and drop competing candidate-generation src."""
    experiment = str(EXPERIMENT)
    competing = [str(SL), str(SDUP)]
    for path in competing:
        if path in sys.path:
            sys.path.remove(path)
    for key in list(sys.modules):
        if key != "src" and not key.startswith("src."):
            continue
        origin = getattr(sys.modules[key], "__file__", "") or ""
        rendered = origin.replace("\\", "/")
        if any(item.replace("\\", "/") in rendered for item in competing):
            del sys.modules[key]
    if experiment in sys.path:
        sys.path.remove(experiment)
    sys.path.insert(0, experiment)


activate_src()
