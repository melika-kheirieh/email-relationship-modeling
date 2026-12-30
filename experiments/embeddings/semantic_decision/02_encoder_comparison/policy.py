"""Frozen embedding-v2 screening policies.

Authored during the post-audit redesign, BEFORE any post-redesign inference.
Standard library only. Do not tune these constants against model_screen.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

ACTS: tuple[str, ...] = (
    "REQUEST",
    "ESCALATION",
    "APOLOGY",
    "APPROVAL",
    "COMPLAINT",
    "FYI",
    "SOCIAL",
)

ACTIVE_ROLES: tuple[str, ...] = ("prototype", "threshold_dev", "model_screen")
LEGACY_INACTIVE_ROLES: tuple[str, ...] = ("development", "final", "final_diagnostic")

PROTOTYPE_ROLE = "prototype"
THRESHOLD_DEV_ROLE = "threshold_dev"
MODEL_SCREEN_ROLE = "model_screen"

MIN_PROTOTYPE_POSITIVE_FAMILIES = 2
MIN_PROTOTYPE_NEGATIVE_FAMILIES = 2
PROTOTYPE_SUPPORT_INCONCLUSIVE = "PROTOTYPE_SUPPORT_INCONCLUSIVE"
PROTOTYPE_SUPPORT_ADEQUATE = "ADEQUATE"

# Language policy OPTION A (frozen before inference):
# independent screening evidence is the English root of each family.
# FR/NL are unreviewed synthetic translations and are consistency diagnostics only.
# They must not block PROMISING on the English-root model screen.
LANGUAGE_POLICY = "english_root_independent_fr_nl_consistency_only"
INDEPENDENT_EVIDENCE_LANGUAGE = "en"
LANGUAGE_CONSISTENCY_ROLE = "secondary_diagnostic"
LANGUAGE_CONSISTENCY_IS_PROMISING_GATE = False
MIN_LANGUAGE_CONSISTENCY_FOR_MULTILINGUAL_CLAIM = 0.80
# Retained for a future multilingual-robustness claim only. Not a PROMISING gate.
MIN_LANGUAGE_CONSISTENCY_FOR_PROMISING = MIN_LANGUAGE_CONSISTENCY_FOR_MULTILINGUAL_CLAIM

# Model-agnostic threshold grid. Chosen without inspecting any v2 model scores.
# Cosine-margin of two L2 vectors theoretically lies in [-2, 2]; for these
# pooling recipes the mass is expected well inside [-0.20, 0.40]. The v1/early-v2
# grid [-0.05, 0.20] is retained as interior points and extended at both ends
# so a different architecture is not clipped by a grid fitted to e5-small.
THRESHOLD_GRID_GENERATION_RULE = (
    "Closed model-agnostic grid over plausible L2 cosine-margin range "
    "[-0.20, 0.40], including the historical v1 interior points, generated "
    "without reference to any embedding-v2 model scores."
)
THRESHOLD_GRID: tuple[float, ...] = (
    -0.20,
    -0.10,
    -0.05,
    -0.02,
    0.00,
    0.02,
    0.04,
    0.06,
    0.08,
    0.10,
    0.12,
    0.15,
    0.20,
    0.30,
    0.40,
)
PRECISION_FLOOR_FOR_DEFENSIBLE = 0.90
PREFERRED_PRECISION_FLOOR = PRECISION_FLOOR_FOR_DEFENSIBLE
SCREENING_FALLBACK_BETA = 0.5
SELECTION_MODE_PREFERRED = "PREFERRED_PRECISION_FLOOR"
SELECTION_MODE_FALLBACK = "SCREENING_FALLBACK_PRECISION_FLOOR_NOT_MET"
SELECTION_MODE_INCONCLUSIVE = "THRESHOLD_INCONCLUSIVE"
STATUS_THRESHOLD_FROZEN = "THRESHOLD_FROZEN"
STATUS_THRESHOLD_INCONCLUSIVE = "THRESHOLD_INCONCLUSIVE"
CLEAR_SEPARATION_GAP = 0.05

# Representation geometry is diagnostic only. It must not pick the winner.
REPRESENTATION_SELECTS_WINNER = False
REPRESENTATION_REQUIRES_LOO = True
REPRESENTATION_DUMMY_SELF_SIMILARITY_FORBIDDEN = True

# Candidate statuses. There does not need to be a winner.
STATUS_PROMISING = "PROMISING"
STATUS_DROP = "DROP"
STATUS_INCONCLUSIVE = "INCONCLUSIVE"

COLLAPSE_FAMILY_FRACTION = 0.80
MIN_USEFUL_RECOVERY_FAMILIES = 2
MIN_ACTS_SPANNING_USEFUL_RECOVERIES = 2
MAX_DEFINITE_FP_FAMILIES_FOR_PROMISING = 2
DROP_DEFINITE_FP_FAMILIES = 4

# Typed hard empty-prediction controls. Do not infer solely from family-name prefix.
# MS16 automated receipt is DIAGNOSTIC ONLY and must not independently DROP.
HARD_EMPTY_PREDICTION_CONTROLS: dict[str, str] = {
    "MS14_no_act_index_plan": "semantic_no_act",
    "MS15_insufficiency_greeting": "semantic_empty_content",
}
HARD_EMPTY_CONTROL_GATE = "hard_empty_prediction"
DIAGNOSTIC_CONTROLS: dict[str, str] = {
    "MS16_automated_ticket_receipt": "automated_receipt",
}
DIAGNOSTIC_CONTROL_GATE = "diagnostic_only"
# Quote/history is NOT an empty-prediction control. REQUEST is expected.
QUOTE_HISTORY_FAMILY = "MS17_authored_vs_forwarded_outburst"

# Backward-compatible name for the hard empty-control family ids.
CONTROL_FAMILY_PREFIXES: tuple[str, ...] = tuple(HARD_EMPTY_PREDICTION_CONTROLS)

# APPROVAL has a single independent positive model_screen family (MS03).
APPROVAL_MODEL_SCREEN_EVIDENCE = "INCONCLUSIVE"

# Dedicated near-negatives: firing the listed forbidden acts fails PROMISING.
NEAR_NEGATIVE_PRIMARY_ACTS: dict[str, tuple[str, ...]] = {
    "MS18_withdrawn_occupancy_schedule": ("REQUEST",),
    "MS19_third_party_architect": ("COMPLAINT", "ESCALATION"),
    "MS20_sympathy_family_illness": ("APOLOGY",),
}

# Pre-redesign families that must not enter prototype or model_screen.
ADAPTIVE_QUARANTINE_FAMILIES: frozenset[str] = frozenset(
    {
        "V2P03_fyi_neg_position_statement",
        "V2P04_complaint_conduct_delay",
        "V2P05_request_withdrawn",
        "V2D01_fyi_neg_standing_policy",
        "V2D02_withdrawn_request",
        "V2D03_sympathy_without_apology",
        "V2D04_third_party_criticism",
        "V2D05_approval_discussion_without_grant",
        "V2D06_politeness_signoff_not_social",
        "V2D07_status_wording_not_fyi",
        "V2D08_fyi_hearing_date_moved",
        "DV01_indirect_request_registry_search",
        "DV02_conditional_approval_indemnity_carveout",
        "DV03_complaint_fee_note_without_escalation",
        "DV04_escalation_referral_threat",
        "DV05_multi_act_apology_and_hold_request",
        "DV06_negated_urgency_release_from_deadline",
        "DV07_fyi_filing_window_shift",
        "DV08_social_exam_result_personal_news",
    }
)

CONTAMINATED_FORMER_PROTOTYPE_FAMILIES: frozenset[str] = frozenset(
    {
        "V2P03_fyi_neg_position_statement",
        "V2P04_complaint_conduct_delay",
        "V2P05_request_withdrawn",
    }
)

PRE_REDESIGN_ENCODE_CONFIG_HASH = "58e51c0e9785baf8d1478998c55df6fd3e2c7278e5ba16c91364d2996602e06d"
PRE_REDESIGN_PROTOTYPE_SHA256 = "883e570c789a66f0ab6dec8e42c07e37be6cb53d4585db7c233fe22e5cf40880"
PRE_REDESIGN_DEVELOPMENT_SHA256 = "7b09b0377aab5cf4cff8ca67e139aa61d7db99d72dbcbddca2ce5cdb95081214"

PROTOCOL_STATUS = "FROZEN_FOR_SCREENING"
PROTOCOL_REVISION = "POST_FINAL_PRE_INFERENCE_AUDIT"
FINAL_CONFIRMATION_EXISTS = False
MODEL_SCREEN_STATUS = "SEALED_UNOPENED"
SUPERSEDED_FREEZE_CONFIG_HASH = (
    "476c8350b3178427d6372d39f7f11f5748328501c07f1d9ffbf407ea3a99dbf1"
)
SUPERSEDED_FREEZE_PATH = "freeze_manifest.pre_final_audit.json"

INFERENCE_PHASES: dict[str, dict[str, object]] = {
    "A_fit_dev_encode": {
        "roles": ["prototype", "threshold_dev"],
        "must_not_load": ["model_screen"],
        "output": "runs/post_redesign/fit_dev/encode/{model_key}/",
    },
    "B_fit_dev_select": {
        "roles": ["prototype", "threshold_dev"],
        "must_not_load": ["model_screen"],
        "representation": "runs/post_redesign/fit_dev/representation/{model_key}/",
        "threshold": "runs/post_redesign/fit_dev/classifier/{model_key}/",
    },
    "C_model_screen": {
        "requires_frozen_thresholds": True,
        "roles": ["model_screen"],
        "must_not_retune": True,
        "encode": "runs/post_redesign/model_screen/encode/{model_key}/",
        "classifier": "runs/post_redesign/model_screen/classifier/{model_key}/",
    },
}

PROMISING_RULES_PROSE = (
    "A candidate is PROMISING only if ALL of: no act fires on >=80% of English-root "
    "model_screen families; no hard empty-prediction control (MS14 semantic no-act, "
    "MS15 semantic empty-content) has any predicted act; dedicated near-negatives do "
    "not fire their primary forbidden acts; definite family-level FP families <= 2; "
    "useful recoveries on >= 2 independent English-root families spanning >= 2 "
    "distinct expected acts; every scored act has ADEQUATE prototype support "
    "(2+2 families). MS16 automated-receipt predictions are diagnostic only and do "
    "not independently DROP. FR/NL consistency is a secondary diagnostic, not a "
    "PROMISING gate for this English-root screen; the 80% figure is reserved for a "
    "future multilingual claim. Macro-F1 rank alone never selects PROMISING. DROP if "
    "collapse, hard-control overclaim, zero useful recoveries, or definite FP "
    "families > 4. Otherwise INCONCLUSIVE. There need not be a winner; all three "
    "candidates may DROP or be INCONCLUSIVE. APPROVAL-specific model_screen evidence "
    "is INCONCLUSIVE (one positive family)."
)


def family_prefix_match(family_id: str, prefixes: Sequence[str]) -> bool:
    return any(family_id == prefix or family_id.startswith(prefix) for prefix in prefixes)


def _matches_typed_family(family_id: str, known: Mapping[str, str] | Sequence[str]) -> bool:
    keys = tuple(known) if not isinstance(known, dict) else tuple(known.keys())
    return any(family_id == key or family_id.startswith(key) for key in keys)


def is_hard_empty_control_family(family_id: str, control_gate: str | None = None) -> bool:
    if control_gate == HARD_EMPTY_CONTROL_GATE:
        return True
    if control_gate == DIAGNOSTIC_CONTROL_GATE:
        return False
    return _matches_typed_family(family_id, HARD_EMPTY_PREDICTION_CONTROLS)


def is_diagnostic_control_family(family_id: str, control_gate: str | None = None) -> bool:
    if control_gate == DIAGNOSTIC_CONTROL_GATE:
        return True
    return _matches_typed_family(family_id, DIAGNOSTIC_CONTROLS)


def is_control_family(family_id: str, control_gate: str | None = None) -> bool:
    """Hard empty-prediction controls only (MS14, MS15). MS16 is not included."""
    return is_hard_empty_control_family(family_id, control_gate=control_gate)


def near_negative_forbidden_acts(family_id: str) -> tuple[str, ...]:
    for key, acts in NEAR_NEGATIVE_PRIMARY_ACTS.items():
        if family_id == key or family_id.startswith(key):
            return acts
    return ()


def unique_root(members: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    roots = [row for row in members if row.get("is_translation_of") is None]
    if len(roots) != 1:
        raise ValueError(
            f"family {members[0].get('scenario_family_id') if members else '?'} "
            f"must have exactly one root; found {len(roots)}"
        )
    return roots[0]


def group_by_family(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["scenario_family_id"]), []).append(row)
    return grouped


def evaluate_candidate_status(
    *,
    family_summaries: Sequence[Mapping[str, Any]],
    language_consistent_fraction: float | None,
    prototype_support: Mapping[str, Mapping[str, Any]],
    collapse_family_fraction: float = COLLAPSE_FAMILY_FRACTION,
) -> dict[str, Any]:
    """Machine-checkable PROMISING / DROP / INCONCLUSIVE policy.

    `family_summaries` must already be one record per independent family
    (English root). Translations must not appear as extra rows.
    """
    n = len(family_summaries)
    reasons: list[str] = []
    drop_reasons: list[str] = []
    blocking: list[str] = []

    inadequate = [
        act
        for act, report in prototype_support.items()
        if report.get("status") != PROTOTYPE_SUPPORT_ADEQUATE
    ]
    if inadequate:
        blocking.append(f"prototype_support_inconclusive:{sorted(inadequate)}")

    if n == 0:
        return {
            "status": STATUS_INCONCLUSIVE,
            "reasons": ["no_model_screen_families"],
            "drop_reasons": [],
            "promising_failures": ["no_model_screen_families"],
            "metrics": {},
        }

    collapse_acts: list[str] = []
    for act in ACTS:
        fired = sum(1 for item in family_summaries if act in set(item.get("predicted_acts") or []))
        if fired / n >= collapse_family_fraction:
            collapse_acts.append(act)
    if collapse_acts:
        drop_reasons.append(f"act_collapse:{collapse_acts}")

    control_overclaims = [
        item["scenario_family_id"]
        for item in family_summaries
        if is_hard_empty_control_family(
            item["scenario_family_id"],
            control_gate=item.get("control_gate"),
        )
        and item.get("predicted_acts")
    ]
    if control_overclaims:
        drop_reasons.append(f"control_overclaim:{control_overclaims}")

    diagnostic_control_predictions = [
        item["scenario_family_id"]
        for item in family_summaries
        if is_diagnostic_control_family(
            item["scenario_family_id"],
            control_gate=item.get("control_gate"),
        )
        and item.get("predicted_acts")
    ]

    near_neg_failures = []
    for item in family_summaries:
        forbidden = set(near_negative_forbidden_acts(item["scenario_family_id"]))
        fired = set(item.get("predicted_acts") or []) & forbidden
        if fired:
            near_neg_failures.append(
                {"scenario_family_id": item["scenario_family_id"], "fired": sorted(fired)}
            )

    definite_fp_families = [
        item["scenario_family_id"]
        for item in family_summaries
        if item.get("definite_fp_acts")
    ]
    useful = [
        item
        for item in family_summaries
        if item.get("useful_recovery") is True
    ]
    useful_acts: set[str] = set()
    for item in useful:
        useful_acts.update(item.get("expected_acts") or [])

    if not useful:
        drop_reasons.append("zero_useful_recoveries")
    if len(definite_fp_families) > DROP_DEFINITE_FP_FAMILIES:
        drop_reasons.append(
            f"definite_fp_families:{len(definite_fp_families)}>{DROP_DEFINITE_FP_FAMILIES}"
        )

    promising_failures: list[str] = []
    if drop_reasons:
        promising_failures.extend(drop_reasons)
    if len(useful) < MIN_USEFUL_RECOVERY_FAMILIES:
        promising_failures.append(
            f"useful_recoveries:{len(useful)}<{MIN_USEFUL_RECOVERY_FAMILIES}"
        )
    if len(useful_acts) < MIN_ACTS_SPANNING_USEFUL_RECOVERIES:
        promising_failures.append(
            f"useful_recovery_acts:{sorted(useful_acts)}<{MIN_ACTS_SPANNING_USEFUL_RECOVERIES}"
        )
    if len(definite_fp_families) > MAX_DEFINITE_FP_FAMILIES_FOR_PROMISING:
        promising_failures.append(
            f"definite_fp_families:{len(definite_fp_families)}>"
            f"{MAX_DEFINITE_FP_FAMILIES_FOR_PROMISING}"
        )
    if near_neg_failures:
        promising_failures.append(f"near_negative_failures:{near_neg_failures}")
    if inadequate:
        promising_failures.extend(blocking)

    if drop_reasons:
        status = STATUS_DROP
        reasons = drop_reasons
    elif promising_failures:
        status = STATUS_INCONCLUSIVE
        reasons = promising_failures
    else:
        status = STATUS_PROMISING
        reasons = ["all_promising_conditions_met"]

    return {
        "status": status,
        "reasons": reasons,
        "drop_reasons": drop_reasons,
        "promising_failures": promising_failures,
        "metrics": {
            "independent_families": n,
            "collapse_acts": collapse_acts,
            "control_overclaims": control_overclaims,
            "diagnostic_control_predictions": diagnostic_control_predictions,
            "near_negative_failures": near_neg_failures,
            "definite_fp_families": definite_fp_families,
            "useful_recovery_count": len(useful),
            "useful_recovery_families": [item["scenario_family_id"] for item in useful],
            "useful_recovery_acts": sorted(useful_acts),
            "language_consistent_fraction": language_consistent_fraction,
            "language_consistency_role": LANGUAGE_CONSISTENCY_ROLE,
            "language_consistency_is_promising_gate": LANGUAGE_CONSISTENCY_IS_PROMISING_GATE,
            "prototype_support_inadequate": inadequate,
        },
        "rule": PROMISING_RULES_PROSE,
    }


def fbeta_score(precision: float | None, recall: float | None, *, beta: float = SCREENING_FALLBACK_BETA) -> float | None:
    if precision is None or recall is None:
        return None
    if precision == 0.0 and recall == 0.0:
        return 0.0
    beta_sq = beta * beta
    denom = (beta_sq * precision) + recall
    if denom == 0.0:
        return 0.0
    return (1.0 + beta_sq) * precision * recall / denom


def _useful_act_count(row: Mapping[str, Any]) -> int:
    acts = row.get("useful_recovery_acts") or []
    if isinstance(acts, int):
        return int(acts)
    return len(acts)


def is_never_fire_operating_point(row: Mapping[str, Any]) -> bool:
    return (
        int(row.get("total_tp") or 0) == 0
        and float(row.get("macro_recall") or 0.0) == 0.0
        and int(row.get("useful_recovery_count") or 0) == 0
    )


def is_collapsed_operating_point(row: Mapping[str, Any]) -> bool:
    if row.get("collapsed"):
        return True
    return bool(row.get("collapse_acts"))


def is_non_degenerate_threshold_candidate(row: Mapping[str, Any]) -> bool:
    """Usable screening cut: non-zero recovery, no frozen broad-act collapse.

    A zero-FP never-fire point is not usable merely because it has no FPs.
    """
    if is_never_fire_operating_point(row):
        return False
    if is_collapsed_operating_point(row):
        return False
    if int(row.get("total_tp") or 0) <= 0:
        return False
    if float(row.get("macro_recall") or 0.0) <= 0.0:
        return False
    if int(row.get("useful_recovery_count") or 0) <= 0:
        return False
    return True


def meets_preferred_precision_floor(row: Mapping[str, Any]) -> bool:
    precision = row.get("macro_precision")
    return precision is not None and float(precision) >= PREFERRED_PRECISION_FLOOR


def preferred_precision_candidates(grid_results: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [
        row
        for row in grid_results
        if is_non_degenerate_threshold_candidate(row) and meets_preferred_precision_floor(row)
    ]


def screening_fallback_candidates(grid_results: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in grid_results if is_non_degenerate_threshold_candidate(row)]


def preferred_precision_rank_key(row: Mapping[str, Any]) -> tuple[float, float, int, float]:
    """Existing precision-first quality key among preferred-floor candidates."""
    return (
        float(row.get("macro_f1") or 0.0),
        float(row.get("macro_recall") or 0.0),
        -int(row.get("unscored_extra_total") or 0),
        float(row["threshold"]),
    )


def screening_fallback_rank_key(row: Mapping[str, Any]) -> tuple[float, float, int, int, int, float, float]:
    return (
        float(row.get("macro_f0_5") or 0.0),
        float(row.get("macro_precision") or 0.0),
        int(row.get("useful_recovery_count") or 0),
        _useful_act_count(row),
        -int(row.get("family_fp_count") or 0),
        float(row.get("macro_recall") or 0.0),
        float(row["threshold"]),
    )


def select_threshold_from_grid(grid_results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Development-only threshold selection. Identical for every model key.

    Preferred regime: non-degenerate cut with family macro-precision >= 0.90.
    Fallback: non-degenerate cut maximizing family macro-F0.5. Never-fire
    zero-FP points cannot win. Collapsed points cannot win. If nothing is
    eligible, return THRESHOLD_INCONCLUSIVE rather than manufacturing 0.40.
    """
    if not grid_results:
        raise ValueError("threshold grid is empty")

    preferred = preferred_precision_candidates(grid_results)
    if preferred:
        selected = max(preferred, key=preferred_precision_rank_key)
        mode = SELECTION_MODE_PREFERRED
        rule = "preferred_precision_floor_non_degenerate_then_max_family_macro_f1"
        status = STATUS_THRESHOLD_FROZEN
        defensible = True
    else:
        fallback = screening_fallback_candidates(grid_results)
        if fallback:
            selected = max(fallback, key=screening_fallback_rank_key)
            mode = SELECTION_MODE_FALLBACK
            rule = "screening_fallback_precision_floor_not_met_max_family_macro_f0_5"
            status = STATUS_THRESHOLD_FROZEN
            defensible = False
        else:
            return {
                "threshold": None,
                "defensible": False,
                "selection_mode": SELECTION_MODE_INCONCLUSIVE,
                "status": STATUS_THRESHOLD_INCONCLUSIVE,
                "rule": "no_non_degenerate_grid_threshold_inconclusive",
                "preferred_precision_floor": PREFERRED_PRECISION_FLOOR,
                "fallback_beta": SCREENING_FALLBACK_BETA,
                "grid_generation_rule": THRESHOLD_GRID_GENERATION_RULE,
                "selected_metrics": None,
                "note": (
                    "No frozen-grid threshold had definite TP > 0, recall > 0, "
                    "useful recovery > 0, and no broad act collapse. A never-fire "
                    "zero-FP cut was not manufactured."
                ),
            }

    return {
        "threshold": selected["threshold"],
        "defensible": defensible,
        "selection_mode": mode,
        "status": status,
        "rule": rule,
        "preferred_precision_floor": PREFERRED_PRECISION_FLOOR,
        "fallback_beta": SCREENING_FALLBACK_BETA,
        "grid_generation_rule": THRESHOLD_GRID_GENERATION_RULE,
        "selected_metrics": dict(selected),
        "note": (
            "Same candidate-grid generation for every model. The numeric cut is "
            "selected independently per model. Primary metrics are English-root "
            "family-level. Unscored/ambiguous acts are excluded from definite FP/FN. "
            "Zero-recall never-fire points are not usable operating points. "
            "Fallback F0.5 is a screening operating point, not a production-release cut."
        ),
    }
