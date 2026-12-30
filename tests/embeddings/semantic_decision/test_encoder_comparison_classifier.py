"""Unit tests for the shared embedding-v2 classifier and formatting.

Ordinary pytest must not download a model or import torch.
"""

from __future__ import annotations

from tests.helpers.embeddings.semantic_decision import SD01, SD02, load_sd_module

_v2_classifier = load_sd_module('sd02_encoder_comparison', 'classifier')
SCORING_FORMULA = _v2_classifier.SCORING_FORMULA
THRESHOLD_GRID = _v2_classifier.THRESHOLD_GRID
cosine = _v2_classifier.cosine
apply_model_screen_selection = _v2_classifier.apply_model_screen_selection
build_prototype_bank = _v2_classifier.build_prototype_bank
evaluate_predictions = _v2_classifier.evaluate_predictions
evaluate_predictions_family_level = _v2_classifier.evaluate_predictions_family_level
family_centroid = _v2_classifier.family_centroid
family_level_useful_recoveries = _v2_classifier.family_level_useful_recoveries
l2_normalize = _v2_classifier.l2_normalize
predict_acts = _v2_classifier.predict_acts
refuse_wrong_role_for_model_selection = _v2_classifier.refuse_wrong_role_for_model_selection
refuse_wrong_role_for_threshold = _v2_classifier.refuse_wrong_role_for_threshold
score_vector_against_bank = _v2_classifier.score_vector_against_bank
select_shared_threshold = _v2_classifier.select_shared_threshold
select_threshold_on_threshold_dev = _v2_classifier.select_threshold_on_threshold_dev

_v2_embedding_core = load_sd_module('sd02_encoder_comparison', 'embedding_core')
ORIGINAL_PRE_INFERENCE_CONFIG_HASH = _v2_embedding_core.ORIGINAL_PRE_INFERENCE_CONFIG_HASH
format_model_input = _v2_embedding_core.format_model_input
load_model_specs = _v2_embedding_core.load_model_specs
load_prototype_rows = _v2_embedding_core.load_prototype_rows
load_qwen_instruction = _v2_embedding_core.load_qwen_instruction
prefix_once = _v2_embedding_core.prefix_once
refuse_forbidden_path = _v2_embedding_core.refuse_forbidden_path
refuse_historical_encode_report = _v2_embedding_core.refuse_historical_encode_report

_v2_policy = load_sd_module('sd02_encoder_comparison', 'policy')
POLICY_GRID = _v2_policy.THRESHOLD_GRID

_v2_representation = load_sd_module('sd02_encoder_comparison', 'representation')
act_separability = _v2_representation.act_separability


import json

import pytest

# loaded v2.classifier via tests.helpers.embeddings.semantic_decision
# loaded v2.embedding_core via tests.helpers.embeddings.semantic_decision
# loaded v2.policy via tests.helpers.embeddings.semantic_decision
# loaded v2.representation via tests.helpers.embeddings.semantic_decision


EXPERIMENT = SD02


def _vec(*values: float, dim: int = 4) -> list[float]:
    filled = list(values) + [0.0] * (dim - len(values))
    return l2_normalize(filled[:dim])


def _row(
    example_id,
    family,
    *,
    expected=None,
    forbidden=None,
    ambiguous=None,
    language="en",
    role="prototype",
    translation_of=None,
    verdict="SCORED",
):
    return {
        "example_id": example_id,
        "scenario_family_id": family,
        "data_role": role,
        "language": language,
        "is_translation_of": translation_of,
        "expected_acts": list(expected or []),
        "forbidden_acts": list(forbidden or []),
        "ambiguous_acts": list(ambiguous or []),
        "expected_verdict": verdict,
    }


def _balanced_rows():
    return [
        _row("p_req_en", "PF_REQ", expected=["REQUEST"], language="en"),
        _row("p_req_fr", "PF_REQ", expected=["REQUEST"], language="fr", translation_of="p_req_en"),
        _row("p_req_neg", "PF_REQ_NEG", forbidden=["REQUEST"]),
        _row("p_apo", "PF_APO", expected=["APOLOGY"]),
        _row("p_apo_neg", "PF_APO_NEG", forbidden=["APOLOGY"]),
        _row("p_esc", "PF_ESC", expected=["ESCALATION"]),
        _row("p_esc_neg", "PF_ESC_NEG", forbidden=["ESCALATION"]),
        _row("p_app", "PF_APP", expected=["APPROVAL"]),
        _row("p_app_neg", "PF_APP_NEG", forbidden=["APPROVAL"]),
        _row("p_cmp", "PF_CMP", expected=["COMPLAINT"]),
        _row("p_cmp_neg", "PF_CMP_NEG", forbidden=["COMPLAINT"]),
        _row("p_fyi", "PF_FYI", expected=["FYI"]),
        _row("p_fyi_neg", "PF_FYI_NEG", forbidden=["FYI"]),
        _row("p_soc", "PF_SOC", expected=["SOCIAL"]),
        _row("p_soc_neg", "PF_SOC_NEG", forbidden=["SOCIAL"]),
    ]


def _vectors():
    return {
        "p_req_en": _vec(1.0, 0.1),
        "p_req_fr": _vec(1.0, 0.0),
        "p_req_neg": _vec(0.0, 1.0),
        "p_apo": _vec(0.0, 0.0, 1.0),
        "p_apo_neg": _vec(0.0, 1.0),
        "p_esc": _vec(0.0, 0.0, 0.0, 1.0),
        "p_esc_neg": _vec(0.2, 0.8),
        "p_app": _vec(0.7, 0.7),
        "p_app_neg": _vec(0.1, 0.9),
        "p_cmp": _vec(0.2, 0.0, 0.0, 0.9),
        "p_cmp_neg": _vec(0.9, 0.2),
        "p_fyi": _vec(0.3, 0.3, 0.8),
        "p_fyi_neg": _vec(0.8, 0.1, 0.2),
        "p_soc": _vec(0.1, 0.1, 0.1, 0.9),
        "p_soc_neg": _vec(0.8, 0.1, 0.1),
    }


@pytest.fixture
def bank():
    return build_prototype_bank(_balanced_rows(), _vectors())


def test_cosine_is_invariant_to_non_unit_stored_norms():
    """RUNTIME NUMERICAL CORRECTNESS FIX: cosine must not inherit L2 drift."""
    unit_left = [0.6, 0.8, 0.0, 0.0]
    unit_right = [0.8, 0.6, 0.0, 0.0]
    scaled_left = [x * 0.997686 for x in unit_left]
    scaled_right = [x * 1.002661 for x in unit_right]
    expected = cosine(unit_left, unit_right)
    assert cosine(scaled_left, scaled_right) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert cosine(scaled_left, unit_right) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    raw_dot = sum(a * b for a, b in zip(scaled_left, scaled_right))
    assert raw_dot != pytest.approx(expected, abs=1e-6)


def test_identical_margin_formula_for_every_act(bank):
    scores = score_vector_against_bank(_vec(1.0, 0.0), bank)
    assert {payload["score_kind"] for payload in scores.values()} == {"margin"}
    assert {payload["formula"] for payload in scores.values()} == {SCORING_FORMULA}
    for payload in scores.values():
        assert payload["score"] == pytest.approx(payload["pos_sim"] - payload["neg_sim"])


def test_missing_negative_bank_is_inconclusive_not_a_scale_fallback():
    rows = [row for row in _balanced_rows() if row["example_id"] != "p_fyi_neg"]
    vectors = {key: value for key, value in _vectors().items() if key != "p_fyi_neg"}
    with pytest.raises(ValueError, match="INCONCLUSIVE"):
        build_prototype_bank(rows, vectors)


def test_family_centroids_are_deterministic(bank):
    again = build_prototype_bank(_balanced_rows(), _vectors())
    assert bank.fingerprint() == again.fingerprint()
    left = family_centroid([_vec(1.0, 0.0), _vec(0.0, 1.0)])
    right = family_centroid([_vec(0.0, 1.0), _vec(1.0, 0.0)])
    assert left == right


def test_seven_independent_decisions_no_argmax(bank):
    scores = score_vector_against_bank(_vec(1.0, 0.0), bank)
    predicted = predict_acts(scores, threshold=-1.0)
    assert predicted == list(scores)
    high = predict_acts(scores, threshold=10.0)
    assert high == []


def test_threshold_grid_is_shared_and_predeclared():
    assert THRESHOLD_GRID == POLICY_GRID
    assert THRESHOLD_GRID[0] == -0.20
    assert THRESHOLD_GRID[-1] == 0.40
    assert 0.04 in THRESHOLD_GRID
    assert list(THRESHOLD_GRID) == [
        -0.20, -0.10, -0.05, -0.02, 0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.40
    ]
    selected = select_shared_threshold(
        [
            {
                "threshold": 0.04,
                "macro_f1": 0.2,
                "macro_f0_5": 0.3,
                "macro_recall": 0.1,
                "total_tp": 2,
                "total_fp": 0,
                "useful_recovery_count": 2,
                "useful_recovery_acts": ["REQUEST"],
                "macro_precision": 1.0,
                "unscored_extra_total": 3,
                "collapse_acts": [],
                "family_fp_count": 0,
            },
            {
                "threshold": 0.02,
                "macro_f1": 0.4,
                "macro_f0_5": 0.5,
                "macro_recall": 0.4,
                "total_tp": 4,
                "total_fp": 2,
                "useful_recovery_count": 2,
                "useful_recovery_acts": ["REQUEST"],
                "macro_precision": 0.5,
                "unscored_extra_total": 0,
                "collapse_acts": [],
                "family_fp_count": 1,
            },
        ]
    )
    assert selected["threshold"] == 0.04
    assert selected["selection_mode"] == "PREFERRED_PRECISION_FLOOR"
    assert selected["defensible"] is True


def test_e5_and_qwen_formatting_follow_frozen_specs():
    specs = load_model_specs()["candidates"]
    text = "The bundle can go."
    e5 = format_model_input(text, specs["e5_small"])
    assert e5 == "query: The bundle can go."
    assert format_model_input(text, specs["e5_base"]) == e5
    instruction = load_qwen_instruction()
    qwen = format_model_input(text, specs["qwen3_06b"])
    assert qwen == f"Instruct: {instruction}\nQuery:{text}"
    assert instruction.startswith("Represent the communicative acts")
    with pytest.raises(ValueError):
        prefix_once("query: already", "query: ")


def test_pinned_revisions_are_immutable_hex():
    specs = load_model_specs()["candidates"]
    assert set(specs) == {"e5_small", "e5_base", "qwen3_06b"}
    for spec in specs.values():
        assert len(spec["model_revision"]) == 40
        assert spec["model_revision"] == spec["tokenizer_revision"]


def test_real_v2_prototype_bank_is_balanced():
    rows = load_prototype_rows()
    fake_vectors = {row["example_id"]: _vec(1.0, 0.0, 0.0, 0.0) for row in rows}
    bank = build_prototype_bank(rows, fake_vectors)
    for act, report in bank.support_report().items():
        assert report["positive"]["families"] >= 2, act
        assert report["negative"]["families"] >= 2, act


def test_refuse_v1_final_path():
    with pytest.raises(ValueError, match="final_diagnostic"):
        refuse_forbidden_path(SD01 / "data" / "final_diagnostic.jsonl")


def test_evaluate_predictions_does_not_count_unscored_extras_as_fp():
    rows = [
        {
            "example_id": "d1",
            "scenario_family_id": "DV",
            "expected_acts": ["REQUEST"],
            "forbidden_acts": ["FYI"],
            "expected_verdict": "SCORED",
        }
    ]
    metrics = evaluate_predictions(rows, {"d1": ["REQUEST", "SOCIAL"]})
    assert metrics["per_act"]["REQUEST"]["tp"] == 1
    assert metrics["per_act"]["FYI"]["fp"] == 0
    assert metrics["per_act"]["SOCIAL"]["unscored_extra"] == 1
    assert metrics["total_fp"] == 0


def test_ambiguous_acts_are_excluded_from_definite_scoring():
    rows = [
        _row(
            "a1",
            "FAM",
            expected=["REQUEST"],
            forbidden=["FYI"],
            ambiguous=["SOCIAL"],
            role="model_screen",
        )
    ]
    metrics = evaluate_predictions(rows, {"a1": ["REQUEST", "SOCIAL"]})
    assert metrics["per_act"]["SOCIAL"]["fp"] == 0
    assert metrics["per_act"]["SOCIAL"]["unscored_extra"] == 0
    assert metrics["per_act"]["SOCIAL"]["ambiguous_excluded"] == 1


def test_complete_negative_fyi_is_a_definite_fp():
    rows = [
        _row(
            "n1",
            "FAM",
            expected=["REQUEST"],
            forbidden=["FYI", "APOLOGY", "APPROVAL", "COMPLAINT", "ESCALATION", "SOCIAL"],
            role="model_screen",
        )
    ]
    metrics = evaluate_predictions(rows, {"n1": ["REQUEST", "FYI"]})
    assert metrics["per_act"]["FYI"]["fp"] == 1
    assert metrics["total_fp"] == 1


def test_family_level_counting_does_not_treat_translations_as_independent():
    rows = [
        _row("r_en", "FAM1", expected=["REQUEST"], forbidden=["FYI"], role="threshold_dev"),
        _row("r_fr", "FAM1", expected=["REQUEST"], forbidden=["FYI"], language="fr", translation_of="r_en", role="threshold_dev"),
        _row("r_nl", "FAM1", expected=["REQUEST"], forbidden=["FYI"], language="nl", translation_of="r_en", role="threshold_dev"),
    ]
    predicted = {"r_en": ["REQUEST"], "r_fr": ["REQUEST"], "r_nl": ["REQUEST"]}
    family = evaluate_predictions_family_level(rows, predicted)
    assert family["family_count"] == 1
    assert family["per_act"]["REQUEST"]["tp"] == 1
    recoveries = family_level_useful_recoveries(rows, predicted)
    assert recoveries["independent_families"] == 1
    assert recoveries["useful_recovery_count"] == 1


def test_threshold_selection_refuses_model_screen_and_allows_per_model_numeric_cut():
    with pytest.raises(ValueError, match="model_screen"):
        refuse_wrong_role_for_threshold([_row("x", "F", role="model_screen")])
    rows = [
        _row("a", "FA", expected=["REQUEST"], forbidden=["FYI"], role="threshold_dev"),
        _row("b", "FB", expected=["APOLOGY"], forbidden=["FYI"], role="threshold_dev"),
    ]
    scores = {
        "a": {
            act: {"score": 0.2 if act == "REQUEST" else -0.2, "eligible": True, "score_kind": "margin"}
            for act in (
                "REQUEST",
                "ESCALATION",
                "APOLOGY",
                "APPROVAL",
                "COMPLAINT",
                "FYI",
                "SOCIAL",
            )
        },
        "b": {
            act: {"score": 0.2 if act == "APOLOGY" else -0.2, "eligible": True, "score_kind": "margin"}
            for act in (
                "REQUEST",
                "ESCALATION",
                "APOLOGY",
                "APPROVAL",
                "COMPLAINT",
                "FYI",
                "SOCIAL",
            )
        },
    }
    first = select_threshold_on_threshold_dev(rows, scores)
    second = select_threshold_on_threshold_dev(rows, scores)
    assert first["selection"]["threshold"] == second["selection"]["threshold"]
    assert first["selection"]["grid_generation_rule"]


def test_model_selection_refuses_threshold_dev():
    with pytest.raises(ValueError, match="threshold_dev"):
        refuse_wrong_role_for_model_selection([_row("x", "F", role="threshold_dev")])


def test_fyi_all_family_collapse_cannot_be_promising():
    acts = ("REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL")
    screen_rows = []
    predicted = {}
    for i in range(4):
        family = f"MS_FAM{i}"
        expected = ["REQUEST"] if i < 2 else []
        forbidden = [act for act in acts if act not in expected]
        row = _row(f"ms{i}", family, expected=expected, forbidden=forbidden, role="model_screen")
        screen_rows.append(row)
        predicted[f"ms{i}"] = ["FYI"] + expected
    proto = [
        _row(f"p_pos_{act}", f"P_{act}", expected=[act], role="prototype")
        for act in acts
    ] + [
        _row(f"p_neg_{act}", f"N_{act}", forbidden=[act], role="prototype")
        for act in acts
    ]
    proto += [
        _row(f"p_pos2_{act}", f"P2_{act}", expected=[act], role="prototype")
        for act in acts
    ] + [
        _row(f"p_neg2_{act}", f"N2_{act}", forbidden=[act], role="prototype")
        for act in acts
    ]
    verdict = apply_model_screen_selection(screen_rows, predicted, proto, frozen_threshold=0.04)
    assert verdict["status"] == "DROP"
    assert "act_collapse" in str(verdict["selection"]["drop_reasons"])


def test_weak_vs_clear_verdict_rule(bank):
    report = act_separability("REQUEST", bank)
    assert report["verdict"] in {"CLEAR", "WEAK", "INVERTED", "INCONCLUSIVE"}
    assert report["gap_threshold"] == 0.05
    assert report["dummy_self_similarity_used"] is False
    assert report["selects_winning_model"] is False
