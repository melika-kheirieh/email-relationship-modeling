"""Representation-screen methodological contracts for embedding-v2."""

from __future__ import annotations

from tests.helpers.embeddings.semantic_decision import load_sd_module, SD02

_v2_representation = load_sd_module('sd02_encoder_comparison', 'representation')
DUMMY_SELF_SIMILARITY = _v2_representation.DUMMY_SELF_SIMILARITY
act_separability = _v2_representation.act_separability
leave_one_family_out_positive_comparisons = _v2_representation.leave_one_family_out_positive_comparisons

_v2_classifier = load_sd_module('sd02_encoder_comparison', 'classifier')
build_prototype_bank = _v2_classifier.build_prototype_bank
l2_normalize = _v2_classifier.l2_normalize


import pytest

# loaded v2.classifier via tests.helpers.embeddings.semantic_decision
# loaded v2.representation via tests.helpers.embeddings.semantic_decision


def _vec(*values: float, dim: int = 4) -> list[float]:
    filled = list(values) + [0.0] * (dim - len(values))
    return l2_normalize(filled[:dim])


def _row(example_id, family, *, expected=None, forbidden=None):
    return {
        "example_id": example_id,
        "scenario_family_id": family,
        "data_role": "prototype",
        "language": "en",
        "is_translation_of": None,
        "expected_acts": list(expected or []),
        "forbidden_acts": list(forbidden or []),
    }


def test_single_positive_family_is_inconclusive_not_dummy_self_similarity():
    rows = [
        _row("p1", "POS1", expected=["REQUEST"]),
        _row("n1", "NEG1", forbidden=["REQUEST"]),
        _row("n2", "NEG2", forbidden=["REQUEST"]),
    ]
    vectors = {"p1": _vec(1.0, 0.0), "n1": _vec(0.0, 1.0), "n2": _vec(0.1, 0.9)}
    bank = build_prototype_bank(rows, vectors, require_balanced=False)
    report = act_separability("REQUEST", bank)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["dummy_self_similarity_used"] is False
    assert "1.0" not in (report.get("comparison_used") or "")


def test_loo_does_not_compare_a_family_to_a_centroid_that_includes_it():
    a = _vec(1.0, 0.0)
    b = _vec(0.9, 0.1)
    values = leave_one_family_out_positive_comparisons([a, b])
    assert len(values) == 2
    assert DUMMY_SELF_SIMILARITY not in values
    # Each held-out vector is compared to the other, not to itself.
    assert values[0] == pytest.approx(sum(x * y for x, y in zip(a, b)))
    assert values[1] == pytest.approx(sum(x * y for x, y in zip(b, a)))


def test_two_by_two_loo_can_be_clear_without_self_similarity():
    rows = [
        _row("p1", "POS1", expected=["REQUEST"]),
        _row("p2", "POS2", expected=["REQUEST"]),
        _row("n1", "NEG1", forbidden=["REQUEST"]),
        _row("n2", "NEG2", forbidden=["REQUEST"]),
    ]
    vectors = {
        "p1": _vec(1.0, 0.05),
        "p2": _vec(0.98, 0.0),
        "n1": _vec(0.0, 1.0),
        "n2": _vec(0.05, 0.98),
    }
    bank = build_prototype_bank(rows, vectors, require_balanced=False)
    report = act_separability("REQUEST", bank)
    assert report["dummy_self_similarity_used"] is False
    assert report["selects_winning_model"] is False
    assert report["verdict"] in {"CLEAR", "WEAK", "INVERTED"}
    assert report["independent_positive_families"] == 2
    assert report["independent_negative_families"] == 2
