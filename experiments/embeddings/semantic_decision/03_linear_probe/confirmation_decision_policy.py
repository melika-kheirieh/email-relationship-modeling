"""Frozen one-time confirmation decision policy.

Authored and hashed BEFORE confirmation embeddings or scores exist.
Do not edit after confirmation opens.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

ACTS = (
    "REQUEST",
    "ESCALATION",
    "APOLOGY",
    "APPROVAL",
    "COMPLAINT",
    "FYI",
    "SOCIAL",
)

FROZEN_C = 1.0
FROZEN_THRESHOLDS = {
    "REQUEST": 0.55,
    "APPROVAL": 0.50,
    "FYI": 0.50,
    "APOLOGY": 0.50,
    "COMPLAINT": 0.55,
    "ESCALATION": 0.50,
    "SOCIAL": 0.50,
}

N_CONFIRMATION_FAMILIES = 25
COLLAPSE_FAMILY_FRACTION = 0.80
HARD_CONTROLS = {
    "CF23_no_act_retainer_stands": "semantic_no_act",
    "CF24_greeting_only_first_name": "semantic_empty_content",
}
DIAGNOSTIC_ONLY = {
    "CF26_automated_out_of_office_ticket": "automated_receipt",
}
REQUEST_POSITIVE_FORMS = {
    "CF01_request_direct_board_pack": "direct_request",
    "CF02_request_indirect_inspection_slot": "indirect_request",
    "CF03_request_permission_to_file": "permission_request",
    "CF16_multi_apology_and_request_timesheets": "multi_act_request",
    "CF25_authored_request_above_quoted_rant": "quote_history_request",
}
BOUNDARY_FAMILIES = (
    "CF18_withdrawn_request_ignore_calendar",
    "CF19_sympathy_not_apology_surgery",
    "CF20_third_party_translator_criticism",
    "CF21_standing_vat_rate_not_fyi",
    "CF22_process_discussion_not_approval",
    "CF25_authored_request_above_quoted_rant",
)
MULTI_ACT_FAMILIES = {
    "CF16_multi_apology_and_request_timesheets": ("APOLOGY", "REQUEST"),
    "CF17_multi_complaint_and_escalation_access": ("COMPLAINT", "ESCALATION"),
}

FAMILY_CLASSES = (
    "GENUINE_USEFUL_RECOVERY",
    "PARTIAL_RECOVERY",
    "CORRECT_ABSTENTION",
    "DEFINITE_OVERCLAIM",
    "MISS",
)

CONFIRMED_USEFUL = "CONFIRMED_USEFUL"
INCONCLUSIVE = "INCONCLUSIVE"
REJECT = "REJECT"

CONFIRMED_USEFUL_RULES = {
    "no_broad_act_collapse": True,
    "cf23_predicts_empty": True,
    "cf24_predicts_empty": True,
    "max_definite_fp_families": 5,
    "max_definite_fp_family_fraction": 0.20,
    "min_genuine_useful_recovery_families": 5,
    "min_useful_recovery_acts": 4,
    "min_genuine_request_recoveries": 1,
    "min_macro_precision": 0.80,
    "min_macro_f0_5": 0.60,
    "min_firing_acts_precision_ge_0_75": 4,
}

REJECT_RULES = {
    "broad_act_collapse": True,
    "cf23_overclaim": True,
    "cf24_overclaim": True,
    "min_definite_fp_families_exclusive": 6,
    "max_genuine_useful_recovery_families_exclusive": 3,
    "max_useful_recovery_acts_exclusive": 3,
    "max_macro_precision_exclusive": 0.60,
}

FAMILY_CLASS_RULES_PROSE = (
    "Exactly one class per family, applied in this order: "
    "(1) DEFINITE_OVERCLAIM if any predicted act is forbidden/NEGATIVE; "
    "(2) GENUINE_USEFUL_RECOVERY if the expected positive act-set is non-empty, "
    "fully recovered, and no forbidden act is predicted; "
    "(3) PARTIAL_RECOVERY if at least one expected positive is recovered, "
    "the full expected set is not recovered, and no forbidden act is predicted; "
    "(4) CORRECT_ABSTENTION if expected is empty and predicted is empty; "
    "(5) MISS if expected is non-empty, none of the expected positives are "
    "predicted, and no forbidden act is predicted. "
    "A family is not useful merely because one expected TP fired."
)

GENUINE_REQUEST_RECOVERY_PROSE = (
    "REQUEST is predicted on a REQUEST-positive family and no definite "
    "forbidden act is predicted on that family. Full expected-set recovery is "
    "not required for this REQUEST count."
)

QUESTION = (
    "Did the frozen Qwen + linear-probe semantic signal generalize "
    "sufficiently on a new independent confirmation set?"
)

PRODUCTION_INTEGRATION_AUTHORISED = False


def classify_family(
    expected: Sequence[str],
    predicted: Sequence[str],
    forbidden: Sequence[str],
) -> str:
    expected_set = set(expected)
    predicted_set = set(predicted)
    forbidden_set = set(forbidden)
    if predicted_set & forbidden_set:
        return "DEFINITE_OVERCLAIM"
    if expected_set and expected_set <= predicted_set:
        return "GENUINE_USEFUL_RECOVERY"
    if expected_set and (predicted_set & expected_set):
        return "PARTIAL_RECOVERY"
    if not expected_set and not predicted_set:
        return "CORRECT_ABSTENTION"
    return "MISS"


def genuine_request_recovery(expected: Sequence[str], predicted: Sequence[str], forbidden: Sequence[str]) -> bool:
    predicted_set = set(predicted)
    if "REQUEST" not in set(expected):
        return False
    if "REQUEST" not in predicted_set:
        return False
    if predicted_set & set(forbidden):
        return False
    return True


def decide_final_status(evidence: Mapping[str, Any]) -> dict[str, Any]:
    collapse = list(evidence.get("collapse_acts") or [])
    cf23_empty = bool(evidence.get("cf23_empty"))
    cf24_empty = bool(evidence.get("cf24_empty"))
    fp_count = int(evidence.get("definite_fp_family_count") or 0)
    useful_n = int(evidence.get("genuine_useful_recovery_count") or 0)
    useful_acts = list(evidence.get("useful_recovery_acts") or [])
    request_n = int(evidence.get("genuine_request_recoveries") or 0)
    macro_p = evidence.get("macro_precision")
    macro_f05 = evidence.get("macro_f0_5")
    firing_precise = int(evidence.get("firing_acts_precision_ge_0_75") or 0)

    reject_reasons: list[str] = []
    if collapse:
        reject_reasons.append(f"broad_act_collapse:{collapse}")
    if not cf23_empty:
        reject_reasons.append("cf23_hard_no_act_overclaim")
    if not cf24_empty:
        reject_reasons.append("cf24_hard_empty_greeting_overclaim")
    if fp_count > REJECT_RULES["min_definite_fp_families_exclusive"]:
        reject_reasons.append("definite_fp_families_gt_6")
    if useful_n < REJECT_RULES["max_genuine_useful_recovery_families_exclusive"]:
        reject_reasons.append("fewer_than_3_genuine_useful_recoveries")
    if len(useful_acts) < REJECT_RULES["max_useful_recovery_acts_exclusive"]:
        reject_reasons.append("useful_recovery_acts_lt_3")
    if macro_p is None or float(macro_p) < REJECT_RULES["max_macro_precision_exclusive"]:
        reject_reasons.append("macro_precision_lt_0_60")

    confirmed_failures: list[str] = []
    if collapse:
        confirmed_failures.append(f"broad_act_collapse:{collapse}")
    if not cf23_empty:
        confirmed_failures.append("cf23_not_empty")
    if not cf24_empty:
        confirmed_failures.append("cf24_not_empty")
    if fp_count > CONFIRMED_USEFUL_RULES["max_definite_fp_families"]:
        confirmed_failures.append("definite_fp_families_gt_5")
    if fp_count / N_CONFIRMATION_FAMILIES > CONFIRMED_USEFUL_RULES["max_definite_fp_family_fraction"]:
        confirmed_failures.append("definite_fp_fraction_gt_0_20")
    if useful_n < CONFIRMED_USEFUL_RULES["min_genuine_useful_recovery_families"]:
        confirmed_failures.append("genuine_useful_recoveries_lt_5")
    if len(useful_acts) < CONFIRMED_USEFUL_RULES["min_useful_recovery_acts"]:
        confirmed_failures.append("useful_recovery_acts_lt_4")
    if request_n < CONFIRMED_USEFUL_RULES["min_genuine_request_recoveries"]:
        confirmed_failures.append("no_genuine_request_recovery")
    if macro_p is None or float(macro_p) < CONFIRMED_USEFUL_RULES["min_macro_precision"]:
        confirmed_failures.append("macro_precision_lt_0_80")
    if macro_f05 is None or float(macro_f05) < CONFIRMED_USEFUL_RULES["min_macro_f0_5"]:
        confirmed_failures.append("macro_f0_5_lt_0_60")
    if firing_precise < CONFIRMED_USEFUL_RULES["min_firing_acts_precision_ge_0_75"]:
        confirmed_failures.append("firing_acts_precision_ge_0_75_lt_4")

    if reject_reasons:
        status = REJECT
    elif not confirmed_failures:
        status = CONFIRMED_USEFUL
    else:
        status = INCONCLUSIVE
    return {
        "status": status,
        "reject_reasons": reject_reasons,
        "confirmed_useful_failures": confirmed_failures,
        "question": QUESTION,
        "production_integration_authorised": PRODUCTION_INTEGRATION_AUTHORISED,
    }


def policy_payload() -> dict[str, Any]:
    return {
        "policy_id": "embedding_v3_one_time_confirmation_decision_policy",
        "authored_before_confirmation_encode": True,
        "authored_before_confirmation_scores": True,
        "question": QUESTION,
        "production_integration_authorised": PRODUCTION_INTEGRATION_AUTHORISED,
        "selected_C": FROZEN_C,
        "thresholds": dict(FROZEN_THRESHOLDS),
        "n_confirmation_families": N_CONFIRMATION_FAMILIES,
        "collapse_family_fraction": COLLAPSE_FAMILY_FRACTION,
        "hard_controls": dict(HARD_CONTROLS),
        "diagnostic_only": dict(DIAGNOSTIC_ONLY),
        "request_positive_forms": dict(REQUEST_POSITIVE_FORMS),
        "boundary_families": list(BOUNDARY_FAMILIES),
        "multi_act_families": {key: list(value) for key, value in MULTI_ACT_FAMILIES.items()},
        "family_classes": list(FAMILY_CLASSES),
        "family_class_rules": FAMILY_CLASS_RULES_PROSE,
        "genuine_request_recovery_rule": GENUINE_REQUEST_RECOVERY_PROSE,
        "allowed_final_status": [CONFIRMED_USEFUL, INCONCLUSIVE, REJECT],
        "confirmed_useful_rules": dict(CONFIRMED_USEFUL_RULES),
        "reject_rules": dict(REJECT_RULES),
        "inconclusive_rule": "Anything between CONFIRMED_USEFUL and REJECT is INCONCLUSIVE. No fourth status.",
        "no_retuning": True,
        "scoring_representation": "transparent_json_coef_intercept",
        "no_argmax": True,
        "no_lexical_correction": True,
        "no_hybrid": True,
        "no_threshold_sweep": True,
        "no_probability_calibration": True,
        "no_retraining": True,
    }
