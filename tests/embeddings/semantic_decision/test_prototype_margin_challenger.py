"""Unit tests for the embedding-v1 A4 semantic challenger.

Ordinary repository tests use fake vectors. They must not download a model or
import torch/transformers. The real development run is an explicit experiment
command, not part of pytest.
"""

from __future__ import annotations

from tests.helpers.embeddings.semantic_decision import load_sd_module, SD01

_v1_run_challenger = load_sd_module('sd01_prototype_margin', 'run_challenger')
ALLOWED_ROLES = _v1_run_challenger.ALLOWED_ROLES
load_challenger_rows = _v1_run_challenger.load_challenger_rows
split_roles = _v1_run_challenger.split_roles

_v1_semantic_challenger = load_sd_module('sd01_prototype_margin', 'semantic_challenger')
ACTS = _v1_semantic_challenger.ACTS
THRESHOLD_GRID = _v1_semantic_challenger.THRESHOLD_GRID
build_prototype_bank = _v1_semantic_challenger.build_prototype_bank
cosine = _v1_semantic_challenger.cosine
evaluate_predictions = _v1_semantic_challenger.evaluate_predictions
evaluate_threshold_grid = _v1_semantic_challenger.evaluate_threshold_grid
family_centroid = _v1_semantic_challenger.family_centroid
l2_normalize = _v1_semantic_challenger.l2_normalize
predict_acts = _v1_semantic_challenger.predict_acts
score_vector_against_bank = _v1_semantic_challenger.score_vector_against_bank
select_shared_threshold = _v1_semantic_challenger.select_shared_threshold

_v1_embedding_core = load_sd_module('sd01_prototype_margin', 'embedding_core')
load_role_rows = _v1_embedding_core.load_role_rows


import math

import pytest

# loaded v1.embedding_core via tests.helpers.embeddings.semantic_decision
# loaded v1.run_challenger via tests.helpers.embeddings.semantic_decision
# loaded v1.semantic_challenger via tests.helpers.embeddings.semantic_decision


EXPERIMENT = SD01
CHALLENGER_SOURCES = (
    EXPERIMENT / "semantic_challenger.py",
    EXPERIMENT / "run_challenger.py",
    EXPERIMENT / "score_challenger.py",
)


def _vec(*values: float, dim: int = 4) -> list[float]:
    filled = list(values) + [0.0] * (dim - len(values))
    return l2_normalize(filled[:dim])


def _row(
    example_id: str,
    family: str,
    *,
    role: str = "prototype",
    language: str = "en",
    expected: list[str] | None = None,
    forbidden: list[str] | None = None,
    verdict: str = "SCORED",
) -> dict:
    return {
        "example_id": example_id,
        "scenario_family_id": family,
        "data_role": role,
        "language": language,
        "expected_verdict": verdict,
        "expected_acts": list(expected or []),
        "forbidden_acts": list(forbidden or []),
    }


def _prototype_rows() -> list[dict]:
    return [
        _row("p_req_en", "PF_REQ", language="en", expected=["REQUEST"]),
        _row("p_req_fr", "PF_REQ", language="fr", expected=["REQUEST"]),
        _row("p_req_neg", "PF_REQ_NEG", expected=[], forbidden=["REQUEST"]),
        _row("p_apo", "PF_APO", expected=["APOLOGY"]),
        _row("p_apo_neg", "PF_APO_NEG", forbidden=["APOLOGY"]),
        _row("p_esc", "PF_ESC", expected=["ESCALATION"], forbidden=["COMPLAINT"]),
        _row("p_esc_neg", "PF_ESC_NEG", forbidden=["ESCALATION"]),
        _row("p_app", "PF_APP", expected=["APPROVAL"]),
        _row("p_app_neg", "PF_APP_NEG", forbidden=["APPROVAL"]),
        _row("p_cmp", "PF_CMP", expected=["COMPLAINT"]),
        _row("p_cmp_neg", "PF_CMP_NEG", forbidden=["COMPLAINT"]),
        _row("p_fyi", "PF_FYI", expected=["FYI"]),
        _row("p_soc", "PF_SOC", expected=["SOCIAL"]),
        _row("p_soc_neg", "PF_SOC_NEG", forbidden=["SOCIAL"]),
    ]


def _vectors() -> dict[str, list[float]]:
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
        "p_soc": _vec(0.1, 0.1, 0.1, 0.9),
        "p_soc_neg": _vec(0.8, 0.1, 0.1),
    }


@pytest.fixture
def bank():
    return build_prototype_bank(_prototype_rows(), _vectors())


def test_seven_act_decisions_are_independent(bank):
    request_vec = _vec(1.0, 0.0)
    apology_vec = _vec(0.0, 0.0, 1.0)
    request_scores = score_vector_against_bank(request_vec, bank)
    apology_scores = score_vector_against_bank(apology_vec, bank)
    assert request_scores["REQUEST"]["score"] > request_scores["APOLOGY"]["score"]
    assert apology_scores["APOLOGY"]["score"] > apology_scores["REQUEST"]["score"]
    both = {
        act: {
            **request_scores[act],
            "score": max(request_scores[act]["score"] or -1.0, apology_scores[act]["score"] or -1.0),
            "eligible": True,
        }
        for act in ACTS
    }
    # Independent gates: a constructed multi-act query can pass two thresholds
    # without an argmax forcing a single label.
    multi = predict_acts(
        {
            act: {
                "eligible": True,
                "score": 0.2 if act in {"REQUEST", "APOLOGY"} else -0.2,
            }
            for act in ACTS
        },
        0.0,
    )
    assert multi == ["REQUEST", "APOLOGY"]
    assert "ESCALATION" not in multi


def test_multi_label_output_is_not_argmax(bank):
    scores = {
        act: {"eligible": True, "score": 0.5 if act in {"APOLOGY", "REQUEST"} else 0.4}
        for act in ACTS
    }
    # An argmax policy would emit one label. Independent thresholds emit both.
    assert predict_acts(scores, 0.45) == ["REQUEST", "APOLOGY"]
    assert predict_acts(scores, 0.55) == []


def test_scoring_formula_is_mean_positive_minus_mean_negative(bank):
    query = _vec(1.0, 0.0)
    scored = score_vector_against_bank(query, bank)
    request = scored["REQUEST"]
    pos_centroid = family_centroid([_vectors()["p_req_en"], _vectors()["p_req_fr"]])
    neg_centroid = family_centroid([_vectors()["p_req_neg"]])
    expected_pos = cosine(query, pos_centroid)
    expected_neg = cosine(query, neg_centroid)
    assert request["pos_sim"] == pytest.approx(expected_pos)
    assert request["neg_sim"] == pytest.approx(expected_neg)
    assert request["score"] == pytest.approx(expected_pos - expected_neg)
    assert request["score_kind"] == "margin"


def test_missing_negative_support_uses_positive_similarity_only(bank):
    scored = score_vector_against_bank(_vec(0.3, 0.3, 0.8), bank)
    assert bank.by_act["FYI"].has_negatives is False
    assert scored["FYI"]["neg_sim"] is None
    assert scored["FYI"]["score_kind"] == "positive_similarity_only"
    assert scored["FYI"]["score"] == pytest.approx(scored["FYI"]["pos_sim"])


def test_missing_positive_support_never_predicts():
    rows = [_row("only_neg", "PF_NEG", forbidden=["REQUEST"])]
    vectors = {"only_neg": _vec(1.0, 0.0)}
    bank = build_prototype_bank(rows, vectors, acts=("REQUEST",))
    assert bank.by_act["REQUEST"].eligible is False
    scored = score_vector_against_bank(_vec(1.0, 0.0), bank)
    assert scored["REQUEST"]["score"] is None
    assert predict_acts(scored, -1.0, acts=("REQUEST",)) == []


def test_threshold_behaviour_changes_predictions_without_argmax(bank):
    scores = score_vector_against_bank(_vec(1.0, 0.0), bank)
    low = predict_acts(scores, -1.0)
    high = predict_acts(scores, 2.0)
    assert "REQUEST" in low
    assert high == []
    assert len(THRESHOLD_GRID) == 11
    assert THRESHOLD_GRID[0] == -0.05
    assert THRESHOLD_GRID[-1] == 0.20


def test_shared_threshold_selection_is_precision_first():
    grid = [
        {
            "threshold": 0.00,
            "macro_f1": 0.80,
            "macro_recall": 0.90,
            "macro_precision": 0.50,
            "total_fp": 4,
            "unscored_extra_total": 1,
        },
        {
            "threshold": 0.10,
            "macro_f1": 0.60,
            "macro_recall": 0.50,
            "macro_precision": 1.0,
            "total_fp": 0,
            "unscored_extra_total": 0,
        },
        {
            "threshold": 0.12,
            "macro_f1": 0.60,
            "macro_recall": 0.50,
            "macro_precision": 1.0,
            "total_fp": 0,
            "unscored_extra_total": 0,
        },
    ]
    selected = select_shared_threshold(grid)
    assert selected["defensible"] is True
    assert selected["threshold"] == 0.12
    assert selected["rule"] == "zero_definite_fp_then_max_macro_f1"


def test_no_defensible_threshold_is_reported_without_forcing_a_win():
    grid = [
        {
            "threshold": 0.00,
            "macro_f1": 0.40,
            "macro_recall": 0.90,
            "macro_precision": 0.40,
            "total_fp": 8,
            "unscored_extra_total": 10,
        },
        {
            "threshold": 0.20,
            "macro_f1": 0.30,
            "macro_recall": 0.20,
            "macro_precision": 0.55,
            "total_fp": 3,
            "unscored_extra_total": 4,
        },
    ]
    selected = select_shared_threshold(grid)
    assert selected["defensible"] is False
    assert selected["threshold"] == 0.00
    assert "no_defensible_precision_tradeoff" in selected["rule"]


def test_prototype_bank_construction_is_deterministic(bank):
    again = build_prototype_bank(list(reversed(_prototype_rows())), _vectors())
    assert bank.fingerprint() == again.fingerprint()
    assert [family.family_id for family in bank.by_act["REQUEST"].positive_families] == ["PF_REQ"]
    ordered_ids = tuple(
        row["example_id"]
        for row in sorted(_prototype_rows(), key=lambda item: (item["scenario_family_id"], item["example_id"]))
    )
    assert bank.prototype_example_ids == ordered_ids


def test_development_and_confirmation_rows_cannot_enter_the_bank():
    proto = _row("p1", "PF_X", expected=["REQUEST"])
    development = _row("d1", "DV_X", role="development", expected=["REQUEST"])
    confirmation = _row("f1", "FD01_x", expected=["REQUEST"])
    vectors = {"p1": _vec(1.0), "d1": _vec(1.0), "f1": _vec(1.0)}
    with pytest.raises(ValueError, match="prototype"):
        build_prototype_bank([proto, development], vectors)
    with pytest.raises(ValueError, match="final diagnostic"):
        build_prototype_bank([confirmation], vectors)


def test_real_prototype_manifest_builds_a_deterministic_family_bank():
    rows = load_role_rows(roles=("prototype",))
    vectors = {row["example_id"]: _vec(1.0, hash(row["example_id"]) % 7 / 10) for row in rows}
    bank = build_prototype_bank(rows, vectors)
    again = build_prototype_bank(list(reversed(rows)), vectors)
    assert bank.fingerprint() == again.fingerprint()
    support = bank.support_report()
    assert support["REQUEST"]["positive"]["families"] == 3
    assert support["REQUEST"]["negative"]["families"] == 3
    assert support["FYI"]["positive"]["families"] == 1
    assert support["FYI"]["negative"]["families"] == 0
    assert "missing_negative_support" in support["FYI"]["flags"]
    for act in ACTS:
        assert support[act]["positive"]["families"] >= 1


def test_evaluation_counts_only_expected_and_forbidden_pairs(bank):
    rows = [
        _row("d1", "DV1", role="development", expected=["REQUEST"], forbidden=["FYI"]),
        _row("d2", "DV2", role="development", expected=["APOLOGY"]),
    ]
    predicted = {"d1": ["REQUEST", "APOLOGY"], "d2": ["APOLOGY"]}
    metrics = evaluate_predictions(rows, predicted)
    assert metrics["per_act"]["REQUEST"]["tp"] == 1
    assert metrics["per_act"]["FYI"]["fp"] == 0
    assert metrics["per_act"]["APOLOGY"]["unscored_extra"] == 1
    assert metrics["total_fp"] == 0


def test_threshold_grid_evaluation_preserves_family_failures(bank):
    rows = [
        _row("d1", "DV_NEG", role="development", forbidden=["REQUEST"]),
        _row("d2", "DV_POS", role="development", expected=["REQUEST"]),
    ]
    scores_by_id = {
        "d1": score_vector_against_bank(_vec(1.0, 0.0), bank),
        "d2": score_vector_against_bank(_vec(1.0, 0.0), bank),
    }
    grid = evaluate_threshold_grid(rows, scores_by_id, grid=(0.0,))
    assert grid[0]["family_fp"]["DV_NEG"] == ["REQUEST"]
    assert grid[0]["per_act"]["REQUEST"]["fp"] == 1
    assert grid[0]["per_act"]["REQUEST"]["tp"] == 1


def test_challenger_row_loader_excludes_confirmation_and_calibration_roles():
    rows = load_challenger_rows()
    roles = {row["data_role"] for row in rows}
    assert roles == {"prototype", "development"}
    assert ALLOWED_ROLES == ("prototype", "development")
    assert all(not row["scenario_family_id"].startswith("FD") for row in rows)
    prototype, development = split_roles(rows)
    assert len(prototype) == 41
    assert len(development) == 24


def test_source_does_not_load_confirmation_or_public_calibration():
    for path in CHALLENGER_SOURCES:
        source = path.read_text(encoding="utf-8")
        assert "final_diagnostic.jsonl" not in source
        assert "public_tone_labels" not in source
        assert "data/reference" not in source
        assert "analysis/tone_public" not in source
        compact = source.replace(" ", "").replace("\n", "")
        assert 'load_role_rows(roles=("final_diagnostic"' not in compact
        assert 'roles=("final_diagnostic"' not in compact
    runner = (EXPERIMENT / "run_challenger.py").read_text(encoding="utf-8")
    assert 'ALLOWED_ROLES = ("prototype", "development")' in runner


def test_cosine_and_centroid_helpers_are_l2_normalised():
    centroid = family_centroid([[3.0, 0.0], [0.0, 4.0]])
    assert math.isclose(sum(value * value for value in centroid), 1.0, rel_tol=1e-9)
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
