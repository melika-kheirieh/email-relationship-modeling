"""Prospective development comparators for embedding-v3.

Defined before fit. Not used to tune C, thresholds, or labels.
"""

from __future__ import annotations

COMPARATOR_A = {
    "id": "v2_qwen_prototype_margin_historical",
    "description": (
        "v2 Qwen3-Embedding-0.6B prototype-centroid cosine-margin behaviour on "
        "the same historical English-root families, treated as development "
        "context only. v2 model_screen scores are opened historical evidence, "
        "not a second holdout."
    ),
    "tunes_v3": False,
}

COMPARATOR_B = {
    "id": "deterministic_score_acts_text_only",
    "description": (
        "Production text-only score_acts on the authored body where the v3 row "
        "text is aligned enough to run. This is not equivalence to full "
        "production (no headers, identity, or thread context)."
    ),
    "module": "submission.src.tone",
    "function": "score_acts",
    "tunes_v3": False,
}

COMPARATORS = (COMPARATOR_A, COMPARATOR_B)
