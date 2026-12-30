"""Machine-enforced PROMISING / DROP / INCONCLUSIVE policy for embedding-v2."""

from __future__ import annotations

from tests.helpers.embeddings.semantic_decision import load_sd_module, SD02

_v2_policy = load_sd_module('sd02_encoder_comparison', 'policy')
ACTS = _v2_policy.ACTS
APPROVAL_MODEL_SCREEN_EVIDENCE = _v2_policy.APPROVAL_MODEL_SCREEN_EVIDENCE
DIAGNOSTIC_CONTROLS = _v2_policy.DIAGNOSTIC_CONTROLS
HARD_EMPTY_PREDICTION_CONTROLS = _v2_policy.HARD_EMPTY_PREDICTION_CONTROLS
LANGUAGE_CONSISTENCY_IS_PROMISING_GATE = _v2_policy.LANGUAGE_CONSISTENCY_IS_PROMISING_GATE
PREFERRED_PRECISION_FLOOR = _v2_policy.PREFERRED_PRECISION_FLOOR
PROTOTYPE_SUPPORT_ADEQUATE = _v2_policy.PROTOTYPE_SUPPORT_ADEQUATE
PROTOTYPE_SUPPORT_INCONCLUSIVE = _v2_policy.PROTOTYPE_SUPPORT_INCONCLUSIVE
SCREENING_FALLBACK_BETA = _v2_policy.SCREENING_FALLBACK_BETA
SELECTION_MODE_FALLBACK = _v2_policy.SELECTION_MODE_FALLBACK
SELECTION_MODE_INCONCLUSIVE = _v2_policy.SELECTION_MODE_INCONCLUSIVE
SELECTION_MODE_PREFERRED = _v2_policy.SELECTION_MODE_PREFERRED
STATUS_DROP = _v2_policy.STATUS_DROP
STATUS_INCONCLUSIVE = _v2_policy.STATUS_INCONCLUSIVE
STATUS_PROMISING = _v2_policy.STATUS_PROMISING
STATUS_THRESHOLD_FROZEN = _v2_policy.STATUS_THRESHOLD_FROZEN
STATUS_THRESHOLD_INCONCLUSIVE = _v2_policy.STATUS_THRESHOLD_INCONCLUSIVE
THRESHOLD_GRID = _v2_policy.THRESHOLD_GRID
evaluate_candidate_status = _v2_policy.evaluate_candidate_status
is_control_family = _v2_policy.is_control_family
is_diagnostic_control_family = _v2_policy.is_diagnostic_control_family
is_hard_empty_control_family = _v2_policy.is_hard_empty_control_family
select_threshold_from_grid = _v2_policy.select_threshold_from_grid


# loaded v2.policy via tests.helpers.embeddings.semantic_decision


def _support_ok():
    return {
        act: {"status": PROTOTYPE_SUPPORT_ADEQUATE, "n_positive": 2, "n_negative": 2}
        for act in ACTS
    }


def _family(family_id, expected, predicted, fp=None, control_gate=None):
    recovered = bool(expected) and set(expected) <= set(predicted) and not fp
    return {
        "scenario_family_id": family_id,
        "expected_acts": expected,
        "predicted_acts": predicted,
        "definite_fp_acts": list(fp or []),
        "useful_recovery": recovered,
        "control_gate": control_gate,
    }


def _promising_base():
    return [
        _family("MS01_request_direct_spa", ["REQUEST"], ["REQUEST"]),
        _family("MS06_apology_wrong_client_code", ["APOLOGY"], ["APOLOGY"]),
        _family("MS14_no_act_index_plan", [], [], control_gate="hard_empty_prediction"),
        _family("MS15_insufficiency_greeting", [], [], control_gate="hard_empty_prediction"),
        _family("MS16_automated_ticket_receipt", [], [], control_gate="diagnostic_only"),
        _family("MS18_withdrawn_occupancy_schedule", [], []),
        _family("MS19_third_party_architect", [], []),
        _family("MS20_sympathy_family_illness", [], []),
    ]


def test_hard_controls_are_typed_and_exclude_ms16():
    assert set(HARD_EMPTY_PREDICTION_CONTROLS) == {
        "MS14_no_act_index_plan",
        "MS15_insufficiency_greeting",
    }
    assert "MS16_automated_ticket_receipt" in DIAGNOSTIC_CONTROLS
    assert is_hard_empty_control_family("MS14_no_act_index_plan")
    assert is_hard_empty_control_family("MS15_insufficiency_greeting")
    assert is_control_family("MS15_insufficiency_greeting")
    assert not is_hard_empty_control_family("MS16_automated_ticket_receipt")
    assert not is_control_family("MS16_automated_ticket_receipt")
    assert is_diagnostic_control_family("MS16_automated_ticket_receipt")
    assert LANGUAGE_CONSISTENCY_IS_PROMISING_GATE is False
    assert APPROVAL_MODEL_SCREEN_EVIDENCE == "INCONCLUSIVE"


def test_promising_requires_all_conditions():
    verdict = evaluate_candidate_status(
        family_summaries=_promising_base(),
        language_consistent_fraction=1.0,
        prototype_support=_support_ok(),
    )
    assert verdict["status"] == STATUS_PROMISING


def test_fyi_collapse_is_drop_not_promising():
    summaries = [
        _family("MS01_request_direct_spa", ["REQUEST"], ["REQUEST", "FYI"]),
        _family("MS06_apology_wrong_client_code", ["APOLOGY"], ["APOLOGY", "FYI"]),
        _family("MS12_social_twin_arrival", ["SOCIAL"], ["SOCIAL", "FYI"]),
        _family("MS14_no_act_index_plan", [], ["FYI"], fp=["FYI"]),
        _family("MS04_fyi_a", ["FYI"], ["FYI"]),
        _family("MS05_fyi_b", ["FYI"], ["FYI"]),
        _family("MS07_x", ["APOLOGY"], ["FYI"], fp=["FYI"]),
        _family("MS08_y", ["COMPLAINT"], ["FYI"], fp=["FYI"]),
        _family("MS09_z", ["COMPLAINT"], ["FYI"], fp=["FYI"]),
        _family("MS10_e", ["ESCALATION"], ["FYI"], fp=["FYI"]),
    ]
    verdict = evaluate_candidate_status(
        family_summaries=summaries,
        language_consistent_fraction=1.0,
        prototype_support=_support_ok(),
    )
    assert verdict["status"] == STATUS_DROP
    assert any("act_collapse" in reason for reason in verdict["drop_reasons"])


def test_fyi_only_recoveries_below_collapse_cannot_be_promising():
    summaries = [
        _family("MS04_fyi_completion_brought_forward", ["FYI"], ["FYI"]),
        _family("MS05_fyi_shared_drive_backup", ["FYI"], ["FYI"]),
        _family("MS01_request_direct_spa", ["REQUEST"], []),
        _family("MS14_no_act_index_plan", [], []),
        _family("MS15_insufficiency_greeting", [], []),
        _family("MS16_automated_ticket_receipt", [], []),
        _family("MS18_withdrawn_occupancy_schedule", [], []),
        _family("MS19_third_party_architect", [], []),
        _family("MS20_sympathy_family_illness", [], []),
    ]
    verdict = evaluate_candidate_status(
        family_summaries=summaries,
        language_consistent_fraction=1.0,
        prototype_support=_support_ok(),
    )
    assert verdict["status"] == STATUS_INCONCLUSIVE
    assert any("useful_recovery_acts" in reason for reason in verdict["promising_failures"])


def test_empty_predictions_everywhere_drop_via_zero_recoveries():
    summaries = [
        _family("MS01_request_direct_spa", ["REQUEST"], []),
        _family("MS06_apology_wrong_client_code", ["APOLOGY"], []),
        _family("MS14_no_act_index_plan", [], []),
        _family("MS15_insufficiency_greeting", [], []),
        _family("MS16_automated_ticket_receipt", [], []),
    ]
    verdict = evaluate_candidate_status(
        family_summaries=summaries,
        language_consistent_fraction=1.0,
        prototype_support=_support_ok(),
    )
    assert verdict["status"] == STATUS_DROP
    assert any("zero_useful_recoveries" in reason for reason in verdict["drop_reasons"])


def test_material_definite_fp_cannot_be_promising():
    summaries = [
        _family("MS01_request_direct_spa", ["REQUEST"], ["REQUEST"]),
        _family("MS06_apology_wrong_client_code", ["APOLOGY"], ["APOLOGY"]),
        _family("MS08_complaint_omitted_indemnity", ["COMPLAINT"], ["COMPLAINT", "FYI"], fp=["FYI"]),
        _family("MS09_complaint_unreturned_calls", ["COMPLAINT"], ["COMPLAINT", "FYI"], fp=["FYI"]),
        _family("MS12_social_twin_arrival", ["SOCIAL"], ["SOCIAL", "FYI"], fp=["FYI"]),
        _family("MS14_no_act_index_plan", [], []),
        _family("MS15_insufficiency_greeting", [], []),
        _family("MS16_automated_ticket_receipt", [], []),
        _family("MS18_withdrawn_occupancy_schedule", [], []),
        _family("MS19_third_party_architect", [], []),
        _family("MS20_sympathy_family_illness", [], []),
    ]
    verdict = evaluate_candidate_status(
        family_summaries=summaries,
        language_consistent_fraction=1.0,
        prototype_support=_support_ok(),
    )
    assert verdict["status"] == STATUS_INCONCLUSIVE
    assert any("definite_fp_families" in reason for reason in verdict["promising_failures"])
    assert verdict["status"] != STATUS_DROP


def test_all_near_negative_failures_cannot_be_promising():
    summaries = [
        _family("MS01_request_direct_spa", ["REQUEST"], ["REQUEST"]),
        _family("MS06_apology_wrong_client_code", ["APOLOGY"], ["APOLOGY"]),
        _family("MS14_no_act_index_plan", [], []),
        _family("MS15_insufficiency_greeting", [], []),
        _family("MS16_automated_ticket_receipt", [], []),
        _family("MS18_withdrawn_occupancy_schedule", [], ["REQUEST"], fp=["REQUEST"]),
        _family("MS19_third_party_architect", [], ["COMPLAINT"], fp=["COMPLAINT"]),
        _family("MS20_sympathy_family_illness", [], ["APOLOGY"], fp=["APOLOGY"]),
    ]
    verdict = evaluate_candidate_status(
        family_summaries=summaries,
        language_consistent_fraction=1.0,
        prototype_support=_support_ok(),
    )
    assert verdict["status"] == STATUS_INCONCLUSIVE
    assert any("near_negative_failures" in reason for reason in verdict["promising_failures"])


def test_ms16_prediction_alone_does_not_drop():
    summaries = _promising_base()
    summaries[4] = _family(
        "MS16_automated_ticket_receipt",
        [],
        ["FYI"],
        fp=["FYI"],
        control_gate="diagnostic_only",
    )
    verdict = evaluate_candidate_status(
        family_summaries=summaries,
        language_consistent_fraction=1.0,
        prototype_support=_support_ok(),
    )
    assert verdict["status"] != STATUS_DROP
    assert not any("control_overclaim" in reason for reason in verdict["drop_reasons"])
    assert "MS16_automated_ticket_receipt" in verdict["metrics"]["diagnostic_control_predictions"]


def test_low_translation_consistency_alone_does_not_block_promising():
    verdict = evaluate_candidate_status(
        family_summaries=_promising_base(),
        language_consistent_fraction=0.10,
        prototype_support=_support_ok(),
    )
    assert verdict["status"] == STATUS_PROMISING
    assert not any("language_consistency" in reason for reason in verdict["promising_failures"])


def test_ms14_or_ms15_prediction_remains_hard_control_drop():
    for family_id, gate in (
        ("MS14_no_act_index_plan", "hard_empty_prediction"),
        ("MS15_insufficiency_greeting", "hard_empty_prediction"),
    ):
        summaries = _promising_base()
        summaries = [
            _family(family_id, [], ["FYI"], fp=["FYI"], control_gate=gate)
            if item["scenario_family_id"] == family_id
            else item
            for item in summaries
        ]
        verdict = evaluate_candidate_status(
            family_summaries=summaries,
            language_consistent_fraction=1.0,
            prototype_support=_support_ok(),
        )
        assert verdict["status"] == STATUS_DROP, family_id
        assert any("control_overclaim" in reason for reason in verdict["drop_reasons"])


def test_ms17_request_recovery_without_quote_complaint_is_useful():
    item = _family(
        "MS17_authored_vs_forwarded_outburst",
        ["REQUEST"],
        ["REQUEST"],
        control_gate="not_empty_control",
    )
    assert item["useful_recovery"] is True
    assert item["definite_fp_acts"] == []
    assert not is_hard_empty_control_family("MS17_authored_vs_forwarded_outburst")


def test_ms17_quote_driven_complaint_is_definite_error():
    item = _family(
        "MS17_authored_vs_forwarded_outburst",
        ["REQUEST"],
        ["REQUEST", "COMPLAINT", "ESCALATION"],
        fp=["COMPLAINT", "ESCALATION"],
    )
    assert item["useful_recovery"] is False
    assert item["definite_fp_acts"] == ["COMPLAINT", "ESCALATION"]


def test_highest_macro_f1_alone_is_not_promising():
    summaries = [
        _family("MS01_request_direct_spa", ["REQUEST"], ["REQUEST"]),
        _family("MS14_no_act_index_plan", [], []),
        _family("MS15_insufficiency_greeting", [], []),
        _family("MS16_automated_ticket_receipt", [], []),
    ]
    verdict = evaluate_candidate_status(
        family_summaries=summaries,
        language_consistent_fraction=1.0,
        prototype_support=_support_ok(),
    )
    assert verdict["status"] == STATUS_INCONCLUSIVE
    assert any(
        "useful_recovery_acts" in reason or "useful_recoveries" in reason
        for reason in verdict["promising_failures"]
    )


def test_prototype_inconclusive_blocks_promising():
    support = _support_ok()
    support["FYI"] = {"status": PROTOTYPE_SUPPORT_INCONCLUSIVE, "n_positive": 1, "n_negative": 2}
    verdict = evaluate_candidate_status(
        family_summaries=_promising_base(),
        language_consistent_fraction=1.0,
        prototype_support=support,
    )
    assert verdict["status"] == STATUS_INCONCLUSIVE


def _sel(
    threshold,
    *,
    tp=0,
    fp=0,
    recall=0.0,
    precision=0.0,
    f1=0.0,
    f05=0.0,
    useful=0,
    useful_acts=None,
    collapse=None,
    family_fp=0,
    unscored=0,
):
    return {
        "threshold": threshold,
        "total_tp": tp,
        "total_fp": fp,
        "macro_recall": recall,
        "macro_precision": precision,
        "macro_f1": f1,
        "macro_f0_5": f05,
        "useful_recovery_count": useful,
        "useful_recovery_acts": list(useful_acts or []),
        "collapse_acts": list(collapse or []),
        "collapsed": bool(collapse),
        "family_fp_count": family_fp,
        "unscored_extra_total": unscored,
    }


def test_threshold_grid_is_unchanged_by_selection_amendment():
    assert THRESHOLD_GRID == (
        -0.20, -0.10, -0.05, -0.02, 0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.40
    )
    assert PREFERRED_PRECISION_FLOOR == 0.90
    assert SCREENING_FALLBACK_BETA == 0.5


def test_zero_fp_zero_recall_cannot_win():
    selected = select_threshold_from_grid(
        [
            _sel(0.40, tp=0, fp=0, recall=0.0, precision=0.0, f1=0.0, f05=0.0, useful=0),
            _sel(0.04, tp=2, fp=1, recall=0.4, precision=0.67, f1=0.5, f05=0.6, useful=2, useful_acts=["REQUEST"]),
        ]
    )
    assert selected["threshold"] != 0.40
    assert selected["threshold"] == 0.04
    assert selected["selection_mode"] == SELECTION_MODE_FALLBACK


def test_preferred_precision_floor_non_zero_uses_preferred_mode():
    selected = select_threshold_from_grid(
        [
            _sel(0.08, tp=2, fp=0, recall=0.3, precision=1.0, f1=0.46, f05=0.7, useful=2, useful_acts=["REQUEST"]),
            _sel(0.02, tp=6, fp=4, recall=0.8, precision=0.5, f1=0.6, f05=0.8, useful=4, useful_acts=["REQUEST", "FYI"]),
        ]
    )
    assert selected["threshold"] == 0.08
    assert selected["selection_mode"] == SELECTION_MODE_PREFERRED
    assert selected["status"] == STATUS_THRESHOLD_FROZEN
    assert selected["defensible"] is True


def test_fallback_uses_macro_f0_5_when_precision_floor_unavailable():
    selected = select_threshold_from_grid(
        [
            _sel(0.06, tp=2, fp=2, recall=0.3, precision=0.5, f1=0.37, f05=0.45, useful=2, useful_acts=["FYI"]),
            _sel(0.02, tp=4, fp=3, recall=0.5, precision=0.57, f1=0.53, f05=0.55, useful=3, useful_acts=["FYI", "SOCIAL"]),
        ]
    )
    assert selected["threshold"] == 0.02
    assert selected["selection_mode"] == SELECTION_MODE_FALLBACK
    assert selected["status"] == STATUS_THRESHOLD_FROZEN
    assert selected["defensible"] is False


def test_collapsed_threshold_cannot_win_fallback():
    selected = select_threshold_from_grid(
        [
            _sel(
                -0.20,
                tp=10,
                fp=20,
                recall=1.0,
                precision=0.3,
                f1=0.46,
                f05=0.35,
                useful=4,
                useful_acts=["FYI"],
                collapse=["FYI"],
            ),
            _sel(0.04, tp=1, fp=1, recall=0.1, precision=0.5, f1=0.16, f05=0.3, useful=1, useful_acts=["COMPLAINT"]),
        ]
    )
    assert selected["threshold"] == 0.04
    assert "FYI" not in (selected["selected_metrics"] or {}).get("collapse_acts", [])


def test_higher_f0_5_wins_fallback_over_zero_recall_zero_fp():
    selected = select_threshold_from_grid(
        [
            _sel(0.40, tp=0, fp=0, recall=0.0, precision=0.0, f1=0.0, f05=0.0, useful=0),
            _sel(0.30, tp=0, fp=0, recall=0.0, precision=0.0, f1=0.0, f05=0.0, useful=0),
            _sel(0.04, tp=2, fp=3, recall=0.2, precision=0.4, f1=0.26, f05=0.33, useful=2, useful_acts=["SOCIAL"]),
        ]
    )
    assert selected["threshold"] == 0.04
    assert selected["selection_mode"] == SELECTION_MODE_FALLBACK


def test_fallback_tie_break_order_is_frozen():
    base = dict(tp=2, fp=2, recall=0.4, precision=0.5, f1=0.44, f05=0.48, useful=2, useful_acts=["REQUEST"])
    selected = select_threshold_from_grid(
        [
            _sel(0.02, **{**base, "precision": 0.50, "f05": 0.48}),
            _sel(0.04, **{**base, "precision": 0.55, "f05": 0.48}),
        ]
    )
    assert selected["threshold"] == 0.04
    selected = select_threshold_from_grid(
        [
            _sel(0.02, **{**base, "useful": 2, "f05": 0.48, "precision": 0.5}),
            _sel(0.04, **{**base, "useful": 3, "f05": 0.48, "precision": 0.5, "useful_acts": ["REQUEST", "FYI"]}),
        ]
    )
    assert selected["threshold"] == 0.04
    selected = select_threshold_from_grid(
        [
            _sel(0.02, **{**base, "useful": 2, "useful_acts": ["REQUEST"], "f05": 0.48, "precision": 0.5}),
            _sel(0.04, **{**base, "useful": 2, "useful_acts": ["REQUEST", "FYI"], "f05": 0.48, "precision": 0.5}),
        ]
    )
    assert selected["threshold"] == 0.04
    selected = select_threshold_from_grid(
        [
            _sel(0.02, **{**base, "family_fp": 3, "useful_acts": ["REQUEST", "FYI"], "f05": 0.48, "precision": 0.5, "useful": 2}),
            _sel(0.04, **{**base, "family_fp": 1, "useful_acts": ["REQUEST", "FYI"], "f05": 0.48, "precision": 0.5, "useful": 2}),
        ]
    )
    assert selected["threshold"] == 0.04
    selected = select_threshold_from_grid(
        [
            _sel(0.02, **{**base, "recall": 0.3, "family_fp": 1, "useful_acts": ["REQUEST", "FYI"], "f05": 0.48, "precision": 0.5, "useful": 2}),
            _sel(0.04, **{**base, "recall": 0.5, "family_fp": 1, "useful_acts": ["REQUEST", "FYI"], "f05": 0.48, "precision": 0.5, "useful": 2}),
        ]
    )
    assert selected["threshold"] == 0.04
    selected = select_threshold_from_grid(
        [
            _sel(0.02, **{**base, "recall": 0.4, "family_fp": 1, "useful_acts": ["REQUEST", "FYI"], "f05": 0.48, "precision": 0.5, "useful": 2}),
            _sel(0.04, **{**base, "recall": 0.4, "family_fp": 1, "useful_acts": ["REQUEST", "FYI"], "f05": 0.48, "precision": 0.5, "useful": 2}),
        ]
    )
    assert selected["threshold"] == 0.04


def test_no_eligible_non_zero_threshold_is_inconclusive():
    selected = select_threshold_from_grid(
        [
            _sel(0.40, tp=0, fp=0, recall=0.0, useful=0),
            _sel(-0.20, tp=10, fp=20, recall=1.0, precision=0.2, f1=0.3, f05=0.25, useful=4, useful_acts=["FYI"], collapse=["FYI", "REQUEST"]),
        ]
    )
    assert selected["threshold"] is None
    assert selected["selection_mode"] == SELECTION_MODE_INCONCLUSIVE
    assert selected["status"] == STATUS_THRESHOLD_INCONCLUSIVE


def test_same_threshold_rule_applies_to_all_model_keys():
    grid = [
        _sel(0.40, tp=0, fp=0, recall=0.0, useful=0),
        _sel(0.04, tp=2, fp=1, recall=0.3, precision=0.67, f1=0.4, f05=0.55, useful=2, useful_acts=["COMPLAINT"]),
    ]
    by_model = {
        key: select_threshold_from_grid(grid)
        for key in ("e5_small", "e5_base", "qwen3_06b")
    }
    assert {payload["threshold"] for payload in by_model.values()} == {0.04}
    assert {payload["selection_mode"] for payload in by_model.values()} == {SELECTION_MODE_FALLBACK}
