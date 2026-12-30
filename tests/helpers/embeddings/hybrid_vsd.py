"""Path helper for Hybrid VSD tests. Does not load models."""

from __future__ import annotations

import sys

from tests.helpers import ROOT

EXPERIMENT = (
    ROOT
    / "experiments"
    / "embeddings"
    / "hybrid"
    / "verified_semantic_deduplication"
)
PROTOCOL_JSON = EXPERIMENT / "protocol.json"
PROTOCOL_SHA256_TXT = EXPERIMENT / "PROTOCOL_SHA256.txt"
SRC = EXPERIMENT / "src"
DOCS = ROOT / "docs" / "embeddings" / "hybrid" / "verified_semantic_deduplication"


def activate_src() -> None:
    experiment = str(EXPERIMENT)
    for key in list(sys.modules):
        if key != "src" and not key.startswith("src."):
            continue
        origin = getattr(sys.modules[key], "__file__", "") or ""
        rendered = origin.replace("\\", "/")
        if "/verified_semantic_deduplication/" not in rendered:
            del sys.modules[key]
    if experiment in sys.path:
        sys.path.remove(experiment)
    sys.path.insert(0, experiment)


activate_src()
