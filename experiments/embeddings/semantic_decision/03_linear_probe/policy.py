"""Frozen embedding-v3 policies.

Authored BEFORE any v3 logistic fit, OOF score, C choice, threshold choice,
or confirmation encode. Standard library only.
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

DEVELOPMENT_ROLE = "development"
CONFIRMATION_ROLE = "confirmation"
ACTIVE_ROLES: tuple[str, ...] = (DEVELOPMENT_ROLE, CONFIRMATION_ROLE)

SCIENTIFIC_QUESTION = (
    "Was the major bottleneck the frozen embedding representation, "
    "or the prototype-margin decision rule?"
)

PROTOCOL_STATUS = "FROZEN_PRE_FIT"
PROTOCOL_REVISION = "V3_BOUNDED_LOGISTIC_PROBE"
DEVELOPMENT_STATUS = "READY_FOR_OOF"
CONFIRMATION_STATUS = "SEALED_UNOPENED"
FINAL_CONFIRMATION_EXISTS = True
DEVELOPMENT_FIT_AUTHORISED = False
CONFIRMATION_ENCODE_AUTHORISED = False
V2_MODEL_SCREEN_IS_HOLDOUT = False
V2_MODEL_SCREEN_ROLE_IN_V3 = "disclosed_historical_development"

LANGUAGE_POLICY = "english_root_independent_fr_nl_consistency_only"
INDEPENDENT_EVIDENCE_LANGUAGE = "en"
LANGUAGE_CONSISTENCY_ROLE = "secondary_diagnostic"
CONFIRMATION_INCLUDES_TRANSLATIONS = False

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
TOKENIZER_REVISION = MODEL_REVISION
FORMAT_KIND = "qwen_instruct_query"
POOLING_STRATEGY = "last_token"
NORMALIZATION_STRATEGY = "l2"
TOKENIZER_PADDING_SIDE = "left"
EXPECTED_DIMENSION = 1024
MAX_INPUT_LENGTH = 8192
DEVICE = "cpu"
QWEN_INSTRUCTION = (
    "Represent the communicative acts the sender performs toward the recipient "
    "in this professional email."
)

CLASSIFIER_FAMILY = "ovr_l2_logistic_regression"
N_HEADS = 7
ARGMAX_FORBIDDEN = True
HANDCRAFTED_FEATURES_FORBIDDEN = True
STANDARDIZE_EMBEDDINGS = False
LOGISTIC_PENALTY = "l2"
LOGISTIC_SOLVER = "lbfgs"
LOGISTIC_CLASS_WEIGHT = "balanced"
LOGISTIC_MAX_ITER = 2000
LOGISTIC_RANDOM_STATE = 0
C_GRID: tuple[float, ...] = (0.1, 1.0, 10.0)
ONE_GLOBAL_C = True
PER_ACT_THRESHOLDS = True

FOLD_COUNT = 4
FOLD_RANDOM_STATE = 0
FOLD_STRATUM_RULE = (
    "English-root family is the unit. Stratum is the single POSITIVE act if the "
    "family has exactly one positive act, otherwise OTHER (none or multi-act). "
    "Families are sorted by id; each stratum is shuffled with Random(0) and "
    "assigned round-robin to four folds. No family appears in two folds. "
    "APPROVAL has four positives, which is the rarest act and the reason four "
    "folds is the maximum prospectively supported split."
)

PREFERRED_PRECISION_FLOOR = 0.90
SCREENING_FALLBACK_BETA = 0.5
SELECTION_MODE_PREFERRED = "PREFERRED_PRECISION_FLOOR"
SELECTION_MODE_FALLBACK = "SCREENING_FALLBACK_PRECISION_FLOOR_NOT_MET"
SELECTION_MODE_INCONCLUSIVE = "THRESHOLD_INCONCLUSIVE"

THRESHOLD_GRID_GENERATION_RULE = (
    "Closed model-agnostic grid over logistic positive-class probability "
    "(0, 1), generated without reference to any v3 model scores."
)
THRESHOLD_GRID: tuple[float, ...] = (
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
)

C_SELECTION_PRIMARY = "macro_f0_5"
C_SELECTION_TIEBREAK: tuple[str, ...] = (
    "higher_macro_precision",
    "fewer_definite_fp_families",
    "more_acts_with_nonzero_useful_recovery",
    "higher_macro_recall",
    "stronger_regularization_smaller_c",
)

COLLAPSE_FAMILY_FRACTION = 0.80
MIN_USEFUL_RECOVERY_ACTS_FOR_READY = 3
MIN_USEFUL_RECOVERY_FAMILIES_FOR_READY = 3
MIN_REQUEST_GENUINE_OOF_RECOVERIES_FOR_READY = 1
MAX_DEFINITE_FP_FAMILY_FRACTION_FOR_READY = 0.20
MAX_DEFINITE_FP_FAMILIES_FOR_READY = 13
MIN_ACTS_PRECISION_GE_0_50_FOR_READY = 3
MIN_ACTS_WITH_TP_AND_TN_FOR_READY = 3
V2_QWEN_SCREEN_DEFINITE_FP_FAMILIES = 9
V2_QWEN_SCREEN_FAMILIES = 21

HARD_EMPTY_PREDICTION_CONTROLS: dict[str, str] = {
    "MS14_no_act_index_plan": "semantic_no_act",
    "MS15_insufficiency_greeting": "semantic_empty_content",
    "CF23_no_act_retainer_stands": "semantic_no_act",
    "CF24_greeting_only_first_name": "semantic_empty_content",
}
DIAGNOSTIC_CONTROLS: dict[str, str] = {
    "MS16_automated_ticket_receipt": "automated_receipt",
    "CF26_automated_out_of_office_ticket": "automated_receipt",
}
QUOTE_HISTORY_FAMILIES: tuple[str, ...] = (
    "MS17_authored_vs_forwarded_outburst",
    "CF25_authored_request_above_quoted_rant",
)

STATUS_READY_FOR_CONFIRMATION = "READY_FOR_CONFIRMATION"
STATUS_STOP_V3 = "STOP_V3"

INDEPENDENCE_ALLOWED: tuple[str, ...] = (
    "CLEARLY_INDEPENDENT",
    "RELATED_BUT_ACCEPTABLE",
)
INDEPENDENCE_FORBIDDEN: tuple[str, ...] = ("QUESTIONABLE", "LEAKED")

READY_FOR_CONFIRMATION_RULES_PROSE = (
    "On OOF development predictions at the single selected global C and the "
    "seven per-act OOF thresholds, READY_FOR_CONFIRMATION requires ALL of: "
    "useful recoveries on >= 3 distinct families spanning >= 3 distinct expected "
    "acts; at least one genuine REQUEST recovery (REQUEST predicted on a "
    "REQUEST-positive family with no definite forbidden-act fires); no act "
    "fires on >= 80% of English-root development families; OOF predictions on "
    "MS14 and MS15 are empty; definite-FP families <= 13 and fraction <= 0.20 "
    "(materially below v2 Qwen screen 9/21); at least 3 acts with precision "
    ">= 0.50 among heads that fire; at least 3 acts with both TP and TN > 0; "
    "REQUEST threshold is not THRESHOLD_INCONCLUSIVE; no never-fire threshold "
    "was selected. Otherwise STOP_V3. Macro-F1 rank versus v2 is not a rule."
)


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


def family_stratum(positive_acts: Sequence[str]) -> str:
    positives = [act for act in ACTS if act in set(positive_acts)]
    if len(positives) == 1:
        return positives[0]
    return "OTHER"


def is_never_fire_operating_point(row: Mapping[str, Any]) -> bool:
    return (
        int(row.get("tp") or 0) == 0
        and float(row.get("recall") or 0.0) == 0.0
    )


def is_non_degenerate_act_threshold(row: Mapping[str, Any]) -> bool:
    if is_never_fire_operating_point(row):
        return False
    if int(row.get("tp") or 0) <= 0:
        return False
    if float(row.get("recall") or 0.0) <= 0.0:
        return False
    return True
