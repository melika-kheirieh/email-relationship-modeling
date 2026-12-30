"""Path helper for Graph Identity Hybrid tests. Does not load models."""

from __future__ import annotations

import sys

from tests.helpers import ROOT

EXPERIMENT = (
    ROOT
    / "experiments"
    / "embeddings"
    / "hybrid"
    / "graph_identity_verified_retrieval"
)
PROTOCOL_JSON = EXPERIMENT / "protocol.json"
PROTOCOL_SHA256_TXT = EXPERIMENT / "PROTOCOL_SHA256.txt"
BLUEPRINT_JSON = EXPERIMENT / "benchmark_blueprint.json"
BLUEPRINT_SHA256_TXT = EXPERIMENT / "BENCHMARK_BLUEPRINT_SHA256.txt"
SRC = EXPERIMENT / "src"
DOCS = ROOT / "docs" / "embeddings" / "hybrid" / "graph_identity_verified_retrieval"
PRIOR_HYBRID = (
    ROOT
    / "experiments"
    / "embeddings"
    / "hybrid"
    / "verified_semantic_deduplication"
)
PRODUCTION_SRC = ROOT / "submission" / "src"
PRODUCTION_OUTPUT = ROOT / "submission" / "output"
PROGRAM_SYNTHESIS = ROOT / "experiments" / "embeddings" / "FINAL.json"


def activate_src() -> None:
    experiment = str(EXPERIMENT)
    for key in list(sys.modules):
        if key != "src" and not key.startswith("src."):
            continue
        origin = getattr(sys.modules[key], "__file__", "") or ""
        rendered = origin.replace("\\", "/")
        if "/graph_identity_verified_retrieval/" not in rendered:
            del sys.modules[key]
    if experiment in sys.path:
        sys.path.remove(experiment)
    sys.path.insert(0, experiment)
