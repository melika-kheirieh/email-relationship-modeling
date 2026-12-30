"""Frozen embedding-v3 policy contracts. No model download."""

from __future__ import annotations

from tests.helpers.embeddings.semantic_decision import load_sd_module

_v3_policy = load_sd_module('sd03_linear_probe', 'policy')
ACTS = _v3_policy.ACTS
ARGMAX_FORBIDDEN = _v3_policy.ARGMAX_FORBIDDEN
C_GRID = _v3_policy.C_GRID
C_SELECTION_PRIMARY = _v3_policy.C_SELECTION_PRIMARY
C_SELECTION_TIEBREAK = _v3_policy.C_SELECTION_TIEBREAK
CLASSIFIER_FAMILY = _v3_policy.CLASSIFIER_FAMILY
CONFIRMATION_ENCODE_AUTHORISED = _v3_policy.CONFIRMATION_ENCODE_AUTHORISED
CONFIRMATION_STATUS = _v3_policy.CONFIRMATION_STATUS
DEVELOPMENT_FIT_AUTHORISED = _v3_policy.DEVELOPMENT_FIT_AUTHORISED
DEVELOPMENT_STATUS = _v3_policy.DEVELOPMENT_STATUS
FOLD_COUNT = _v3_policy.FOLD_COUNT
HANDCRAFTED_FEATURES_FORBIDDEN = _v3_policy.HANDCRAFTED_FEATURES_FORBIDDEN
LOGISTIC_CLASS_WEIGHT = _v3_policy.LOGISTIC_CLASS_WEIGHT
LOGISTIC_MAX_ITER = _v3_policy.LOGISTIC_MAX_ITER
LOGISTIC_PENALTY = _v3_policy.LOGISTIC_PENALTY
LOGISTIC_RANDOM_STATE = _v3_policy.LOGISTIC_RANDOM_STATE
LOGISTIC_SOLVER = _v3_policy.LOGISTIC_SOLVER
MAX_DEFINITE_FP_FAMILIES_FOR_READY = _v3_policy.MAX_DEFINITE_FP_FAMILIES_FOR_READY
MAX_DEFINITE_FP_FAMILY_FRACTION_FOR_READY = _v3_policy.MAX_DEFINITE_FP_FAMILY_FRACTION_FOR_READY
MIN_REQUEST_GENUINE_OOF_RECOVERIES_FOR_READY = _v3_policy.MIN_REQUEST_GENUINE_OOF_RECOVERIES_FOR_READY
MIN_USEFUL_RECOVERY_ACTS_FOR_READY = _v3_policy.MIN_USEFUL_RECOVERY_ACTS_FOR_READY
MODEL_ID = _v3_policy.MODEL_ID
MODEL_REVISION = _v3_policy.MODEL_REVISION
N_HEADS = _v3_policy.N_HEADS
ONE_GLOBAL_C = _v3_policy.ONE_GLOBAL_C
PER_ACT_THRESHOLDS = _v3_policy.PER_ACT_THRESHOLDS
PREFERRED_PRECISION_FLOOR = _v3_policy.PREFERRED_PRECISION_FLOOR
PROTOCOL_STATUS = _v3_policy.PROTOCOL_STATUS
QWEN_INSTRUCTION = _v3_policy.QWEN_INSTRUCTION
READY_FOR_CONFIRMATION_RULES_PROSE = _v3_policy.READY_FOR_CONFIRMATION_RULES_PROSE
SCIENTIFIC_QUESTION = _v3_policy.SCIENTIFIC_QUESTION
SCREENING_FALLBACK_BETA = _v3_policy.SCREENING_FALLBACK_BETA
STANDARDIZE_EMBEDDINGS = _v3_policy.STANDARDIZE_EMBEDDINGS
TOKENIZER_REVISION = _v3_policy.TOKENIZER_REVISION
V2_MODEL_SCREEN_IS_HOLDOUT = _v3_policy.V2_MODEL_SCREEN_IS_HOLDOUT
V2_QWEN_SCREEN_DEFINITE_FP_FAMILIES = _v3_policy.V2_QWEN_SCREEN_DEFINITE_FP_FAMILIES
family_stratum = _v3_policy.family_stratum
is_never_fire_operating_point = _v3_policy.is_never_fire_operating_point
is_non_degenerate_act_threshold = _v3_policy.is_non_degenerate_act_threshold


# loaded v3.policy via tests.helpers.embeddings.semantic_decision


def test_scientific_question_and_representation_are_frozen():
    assert "prototype-margin decision rule" in SCIENTIFIC_QUESTION
    assert MODEL_ID == "Qwen/Qwen3-Embedding-0.6B"
    assert MODEL_REVISION == TOKENIZER_REVISION == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert QWEN_INSTRUCTION == (
        "Represent the communicative acts the sender performs toward the recipient "
        "in this professional email."
    )


def test_classifier_family_is_seven_independent_logistic_heads():
    assert CLASSIFIER_FAMILY == "ovr_l2_logistic_regression"
    assert N_HEADS == 7 == len(ACTS)
    assert ARGMAX_FORBIDDEN is True
    assert HANDCRAFTED_FEATURES_FORBIDDEN is True
    assert STANDARDIZE_EMBEDDINGS is False
    assert LOGISTIC_PENALTY == "l2"
    assert LOGISTIC_SOLVER == "lbfgs"
    assert LOGISTIC_CLASS_WEIGHT == "balanced"
    assert LOGISTIC_MAX_ITER == 2000
    assert LOGISTIC_RANDOM_STATE == 0
    assert PER_ACT_THRESHOLDS is True
    assert ONE_GLOBAL_C is True


def test_c_grid_is_exactly_three_values():
    assert C_GRID == (0.1, 1.0, 10.0)
    assert C_SELECTION_PRIMARY == "macro_f0_5"
    assert C_SELECTION_TIEBREAK == (
        "higher_macro_precision",
        "fewer_definite_fp_families",
        "more_acts_with_nonzero_useful_recovery",
        "higher_macro_recall",
        "stronger_regularization_smaller_c",
    )


def test_threshold_and_ready_rules_are_prospective():
    assert PREFERRED_PRECISION_FLOOR == 0.90
    assert SCREENING_FALLBACK_BETA == 0.5
    assert MIN_USEFUL_RECOVERY_ACTS_FOR_READY == 3
    assert MIN_REQUEST_GENUINE_OOF_RECOVERIES_FOR_READY == 1
    assert MAX_DEFINITE_FP_FAMILIES_FOR_READY == 13
    assert MAX_DEFINITE_FP_FAMILY_FRACTION_FOR_READY == 0.20
    assert V2_QWEN_SCREEN_DEFINITE_FP_FAMILIES == 9
    assert "Macro-F1 rank versus v2 is not a rule" in READY_FOR_CONFIRMATION_RULES_PROSE
    assert DEVELOPMENT_FIT_AUTHORISED is False
    assert CONFIRMATION_ENCODE_AUTHORISED is False
    assert DEVELOPMENT_STATUS == "READY_FOR_OOF"
    assert CONFIRMATION_STATUS == "SEALED_UNOPENED"
    assert PROTOCOL_STATUS == "FROZEN_PRE_FIT"
    assert V2_MODEL_SCREEN_IS_HOLDOUT is False
    assert FOLD_COUNT == 4


def test_family_stratum_and_never_fire_helpers():
    assert family_stratum(["REQUEST"]) == "REQUEST"
    assert family_stratum(["REQUEST", "APOLOGY"]) == "OTHER"
    assert family_stratum([]) == "OTHER"
    assert is_never_fire_operating_point({"tp": 0, "recall": 0.0}) is True
    assert is_non_degenerate_act_threshold({"tp": 0, "recall": 0.0}) is False
    assert is_non_degenerate_act_threshold({"tp": 2, "recall": 0.5}) is True
