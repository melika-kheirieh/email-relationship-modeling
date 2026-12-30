"""Logistic-head, threshold, and C-selection contracts for embedding-v3."""

from __future__ import annotations

from tests.helpers.embeddings.semantic_decision import load_sd_module, SD03

_v3_classifier = load_sd_module('sd03_linear_probe', 'classifier')
act_confusion = _v3_classifier.act_confusion
evaluate_ready_for_confirmation = _v3_classifier.evaluate_ready_for_confirmation
family_level_from_predictions = _v3_classifier.family_level_from_predictions
independent_head_acts = _v3_classifier.independent_head_acts
labels_for_act = _v3_classifier.labels_for_act
logistic_kwargs = _v3_classifier.logistic_kwargs
make_independent_estimators = _v3_classifier.make_independent_estimators
make_logistic_estimator = _v3_classifier.make_logistic_estimator
predict_acts = _v3_classifier.predict_acts
select_act_threshold = _v3_classifier.select_act_threshold
select_global_c = _v3_classifier.select_global_c

_v3_policy = load_sd_module('sd03_linear_probe', 'policy')
ACTS = _v3_policy.ACTS
C_GRID = _v3_policy.C_GRID
PREFERRED_PRECISION_FLOOR = _v3_policy.PREFERRED_PRECISION_FLOOR
SELECTION_MODE_FALLBACK = _v3_policy.SELECTION_MODE_FALLBACK
SELECTION_MODE_INCONCLUSIVE = _v3_policy.SELECTION_MODE_INCONCLUSIVE
SELECTION_MODE_PREFERRED = _v3_policy.SELECTION_MODE_PREFERRED
STATUS_READY_FOR_CONFIRMATION = _v3_policy.STATUS_READY_FOR_CONFIRMATION
STATUS_STOP_V3 = _v3_policy.STATUS_STOP_V3


import pytest

# loaded v3.classifier via tests.helpers.embeddings.semantic_decision
# loaded v3.policy via tests.helpers.embeddings.semantic_decision


def _row(example_id, family, expected, forbidden, states=None, role="development"):
    acts = ACTS
    if states is None:
        states = {act: ("POSITIVE" if act in expected else "NEGATIVE") for act in acts}
    return {
        "example_id": example_id,
        "scenario_family_id": family,
        "data_role": role,
        "expected_acts": list(expected),
        "forbidden_acts": list(forbidden),
        "act_states": states,
    }


def test_seven_independent_heads_and_no_argmax():
    assert independent_head_acts() == ACTS
    assert len(independent_head_acts()) == 7
    scores = {act: 0.99 for act in ACTS}
    thresholds = {act: 0.90 for act in ACTS}
    predicted = predict_acts(scores, thresholds)
    assert predicted == list(ACTS)
    none = predict_acts({act: 0.1 for act in ACTS}, thresholds)
    assert none == []
    mixed = predict_acts(
        {**{act: 0.1 for act in ACTS}, "REQUEST": 0.95, "FYI": 0.94},
        thresholds,
    )
    assert mixed == ["REQUEST", "FYI"]


def test_ambiguous_excluded_from_each_head():
    rows = [
        _row("a", "A", ["REQUEST"], [act for act in ACTS if act != "REQUEST"]),
        _row(
            "b",
            "B",
            [],
            [act for act in ACTS if act != "FYI"],
            states={act: ("AMBIGUOUS" if act == "FYI" else "NEGATIVE") for act in ACTS},
        ),
        _row("c", "C", ["FYI"], [act for act in ACTS if act != "FYI"]),
    ]
    request_labels = labels_for_act(rows, "REQUEST")
    fyi_labels = labels_for_act(rows, "FYI")
    assert [y for _, y in request_labels] == [1, 0, 0]
    assert [idx for idx, _ in fyi_labels] == [0, 2]
    assert [y for _, y in fyi_labels] == [0, 1]


def test_confirmation_rows_cannot_enter_head_labels():
    rows = [_row("x", "CF", ["REQUEST"], [], role="confirmation")]
    with pytest.raises(ValueError, match="unavailable to training/CV"):
        labels_for_act(rows, "REQUEST")


def test_c_grid_and_one_global_c():
    assert C_GRID == (0.1, 1.0, 10.0)
    for C in C_GRID:
        kwargs = logistic_kwargs(C)
        assert kwargs["C"] == C
        assert kwargs["penalty"] == "l2"
        assert kwargs["solver"] == "lbfgs"
        assert kwargs["class_weight"] == "balanced"
    with pytest.raises(ValueError, match="outside the frozen grid"):
        logistic_kwargs(3.0)
    ranked = select_global_c(
        [
            {"C": 0.1, "macro_f0_5": 0.40, "macro_precision": 0.9, "definite_fp_family_count": 2, "acts_with_nonzero_useful_recovery": 3, "macro_recall": 0.2},
            {"C": 1.0, "macro_f0_5": 0.40, "macro_precision": 0.9, "definite_fp_family_count": 2, "acts_with_nonzero_useful_recovery": 3, "macro_recall": 0.2},
            {"C": 10.0, "macro_f0_5": 0.39, "macro_precision": 1.0, "definite_fp_family_count": 0, "acts_with_nonzero_useful_recovery": 7, "macro_recall": 1.0},
        ]
    )
    assert ranked["one_global_c"] is True
    assert ranked["selected_C"] == 0.1


def test_fit_estimators_are_gated():
    with pytest.raises(ValueError, match="not authorised yet"):
        make_logistic_estimator(1.0)
    with pytest.raises(ValueError, match="not authorised yet"):
        make_independent_estimators(1.0)


def test_never_fire_threshold_cannot_win():
    y_true = [1, 1, 0, 0]
    scores = [0.05, 0.04, 0.03, 0.02]
    result = select_act_threshold(y_true, scores)
    assert result["selected"]["selection_mode"] == SELECTION_MODE_INCONCLUSIVE
    assert result["selected"]["threshold"] is None
    assert result["selected"]["status"] == "THRESHOLD_INCONCLUSIVE"
    for row in result["grid"]:
        if row["tp"] == 0 and row["recall"] == 0.0:
            assert row["non_degenerate"] is False


def test_preferred_precision_floor_beats_lower_precision_f0_5():
    y_true = [1, 1, 0, 0, 0]
    scores = [0.96, 0.91, 0.89, 0.20, 0.10]
    result = select_act_threshold(y_true, scores)
    selected = result["selected"]
    assert selected["selection_mode"] == SELECTION_MODE_PREFERRED
    assert selected["precision"] >= PREFERRED_PRECISION_FLOOR
    assert selected["tp"] > 0
    assert selected["threshold"] >= 0.90


def test_f0_5_fallback_when_precision_floor_not_met():
    y_true = [1, 1, 0, 0]
    scores = [0.70, 0.60, 0.80, 0.65]
    result = select_act_threshold(y_true, scores)
    selected = result["selected"]
    assert selected["selection_mode"] == SELECTION_MODE_FALLBACK
    assert selected["precision_floor_not_met"] is True
    assert selected["non_degenerate"] is True
    assert selected["tp"] > 0
    assert selected["precision"] < PREFERRED_PRECISION_FLOOR


def test_ready_for_confirmation_machine_checkable_rule():
    rows = [
        _row("r1", "F1", ["REQUEST"], [act for act in ACTS if act != "REQUEST"]),
        _row("a1", "F2", ["APOLOGY"], [act for act in ACTS if act != "APOLOGY"]),
        _row("c1", "F3", ["COMPLAINT"], [act for act in ACTS if act != "COMPLAINT"]),
        _row("n1", "MS14_no_act_index_plan", [], list(ACTS)),
        _row("n2", "MS15_insufficiency_greeting", [], list(ACTS)),
    ]
    predicted = {
        "r1": ["REQUEST"],
        "a1": ["APOLOGY"],
        "c1": ["COMPLAINT"],
        "n1": [],
        "n2": [],
    }
    family = family_level_from_predictions(rows, predicted)
    per_act = {
        "REQUEST": {"tp": 1, "fp": 0, "tn": 4, "precision": 1.0},
        "APOLOGY": {"tp": 1, "fp": 0, "tn": 4, "precision": 1.0},
        "COMPLAINT": {"tp": 1, "fp": 0, "tn": 4, "precision": 1.0},
        "FYI": {"tp": 0, "fp": 0, "tn": 5, "precision": None},
        "APPROVAL": {"tp": 0, "fp": 0, "tn": 5, "precision": None},
        "ESCALATION": {"tp": 0, "fp": 0, "tn": 5, "precision": None},
        "SOCIAL": {"tp": 0, "fp": 0, "tn": 5, "precision": None},
    }
    ready = evaluate_ready_for_confirmation(
        family_metrics=family,
        per_act=per_act,
        predicted_by_id=predicted,
        development_rows=rows,
        request_threshold_status="THRESHOLD_FROZEN",
    )
    assert ready["status"] == STATUS_READY_FOR_CONFIRMATION
    collapsed = evaluate_ready_for_confirmation(
        family_metrics={**family, "collapse_acts": ["FYI"]},
        per_act=per_act,
        predicted_by_id=predicted,
        development_rows=rows,
        request_threshold_status="THRESHOLD_FROZEN",
    )
    assert collapsed["status"] == STATUS_STOP_V3
    overclaim = dict(predicted)
    overclaim["n1"] = ["FYI"]
    failed = evaluate_ready_for_confirmation(
        family_metrics=family_level_from_predictions(rows, overclaim),
        per_act=per_act,
        predicted_by_id=overclaim,
        development_rows=rows,
        request_threshold_status="THRESHOLD_FROZEN",
    )
    assert failed["status"] == STATUS_STOP_V3
    assert any("hard_control_overclaim:MS14" in item for item in failed["failures"])


def test_act_confusion_does_not_argmax():
    metrics = act_confusion([1, 0, 1], [1, 1, 0])
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tn"] == 0
