"""Frozen gate and metric constants. Not the scorer; values from protocol.json."""

from __future__ import annotations

EXPERIMENT_ID = "graph_identity_verified_retrieval_v1"
INSPECTION_K = 3
N_DEVELOPMENT_FAMILIES = 28
N_MATCH = 16
N_NOMATCH = 12
MAX_REVIEW_BURDEN_NUMERATOR = 8
MAX_REVIEW_BURDEN_DENOMINATOR = 28
MAX_REVIEW_DELTA_NUMERATOR = 4
MIN_USEFUL_REVIEW_PRECISION = 0.5
MIN_D_VS_A = 3
MIN_D_VS_C = 2
MIN_SEMANTIC_USEFUL = 3
MIN_HARD_CATEGORIES = 2
MIN_AUTO_RESCUE = 1
MIN_REVIEW_RESCUE_ALT = 2

HARD_SEMANTIC_CATEGORIES = frozenset(
    {
        "strong_paraphrase_duplicate",
        "vocabulary_shift_duplicate",
        "low_lexical_overlap_duplicate",
        "sparse_semantic_reference_duplicate",
        "indirect_prior_event_reference_duplicate",
        "cross_structure_wording_duplicate",
        "weak_shared_vocabulary_relation_duplicate",
        "asymmetric_detail_presentation_duplicate",
    }
)
EASY_MATCH_CATEGORIES = frozenset({"lexical_duplicate", "explicit_event_id_duplicate"})
MATERIAL_INSTANCE_CATEGORIES = frozenset(
    {
        "same_amount_different_event",
        "same_deadline_different_decision",
        "same_amount_same_deadline_different_event",
    }
)
REPEATED_INSTANCE_CATEGORIES = frozenset(
    {
        "repeated_weekly_event",
        "repeated_monthly_event",
        "same_series_different_occurrence",
        "semantically_near_identical_distinct_instances",
    }
)
HARD_CONFLICT_CATEGORIES = frozenset(
    {
        "same_series_different_occurrence",
        "revised_version_vs_prior_event",
        "superseded_current_mismatch",
        "neighboring_temporal_events",
    }
)
SYSTEMS = ("A", "B", "C", "D")
SEMANTIC_SYSTEMS = frozenset({"B", "D"})
GRAPH_SYSTEMS = frozenset({"C", "D"})
FINAL_PATH_MARKERS = ("/final/", "\\final\\")
