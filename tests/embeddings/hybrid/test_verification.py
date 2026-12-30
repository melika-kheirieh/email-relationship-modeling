"""Verifier contract tests. Implementation fixtures, not benchmark data."""

from __future__ import annotations

from src.extraction import extract_slots
from src.models import VerifierState
from src.normalization import normalize_slots
from src.verification import series_unresolved, verify

from tests.embeddings.hybrid.fixtures import IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK, envelope

assert IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK is True


def _verify(query_text: str, cand_text: str, *, entity: str = "entity-1"):
    query = envelope("q", query_text, entity=entity)
    cand = envelope("c", cand_text, entity=entity)
    return verify(query, cand, normalize_slots(extract_slots(query.text)), normalize_slots(extract_slots(cand.text)))


def test_same_event_id_accepts_with_entity_overlap() -> None:
    result = _verify("Filed event-id EVT-123.", "Recorded event-id EVT-123.")
    assert result.state is VerifierState.POSITIVE_VERIFICATION_EVIDENCE
    assert result.strong_anchors == ("S1",)


def test_different_event_ids_contradict() -> None:
    result = _verify("Filed event-id EVT-123.", "Recorded event-id EVT-124.")
    assert result.state is VerifierState.HARD_CONTRADICTION
    assert "explicit_event_id" in result.contradictions


def test_same_instrument_type_different_ids_contradict() -> None:
    result = _verify("Opened ticket T-441.", "Opened ticket T-442.")
    assert result.state is VerifierState.HARD_CONTRADICTION
    assert "instrument_id" in result.contradictions


def test_usd_1000_matches_dollar_1000_as_one_material_anchor() -> None:
    result = _verify("The price is USD 1,000.", "The price is $1,000.")
    assert "M2" in result.material_anchors
    assert result.material_anchors.count("M2") == 1
    assert result.state is VerifierState.UNKNOWN_INSUFFICIENT_EVIDENCE


def test_one_material_plus_entity_does_not_accept() -> None:
    result = _verify("The discount 5.5% applies.", "The discount 5.5% applies.")
    assert result.material_anchors == ("M3",)
    assert result.scope_compatible
    assert result.state is VerifierState.UNKNOWN_INSUFFICIENT_EVIDENCE


def test_event_type_plus_entity_does_not_accept() -> None:
    result = _verify("The approval was noted.", "The approval was noted.")
    assert result.strong_anchors == ()
    assert result.material_anchors == ()
    assert result.state is VerifierState.UNKNOWN_INSUFFICIENT_EVIDENCE


def test_two_material_anchors_can_accept() -> None:
    text = "Payment due 12 June 2026. The price is USD 1,000."
    result = _verify(text, text)
    assert set(result.material_anchors) >= {"M1", "M2"}
    assert result.state is VerifierState.POSITIVE_VERIFICATION_EVIDENCE


def test_deadline_mismatch_contradicts() -> None:
    result = _verify(
        "Payment due 12 June 2026.",
        "Payment due 19 June 2026.",
    )
    assert result.state is VerifierState.HARD_CONTRADICTION
    assert "deadline" in result.contradictions


def test_percentage_role_mismatch_is_not_contradiction() -> None:
    result = _verify("The discount 5.5% applies.", "The penalty 6% applies.")
    assert "percentage" not in result.contradictions
    assert result.state is not VerifierState.HARD_CONTRADICTION


def test_same_percentage_role_different_values_contradict() -> None:
    result = _verify("The discount 5.5% applies.", "The discount 6% applies.")
    assert result.state is VerifierState.HARD_CONTRADICTION
    assert "percentage" in result.contradictions


def test_quantity_unit_mismatch_is_not_contradiction() -> None:
    result = _verify("Print 4000 copies.", "Reserve 4000 seats.")
    assert "quantity" not in result.contradictions


def test_quantity_same_unit_different_values_contradict() -> None:
    result = _verify("Print 4000 copies.", "Print 6000 copies.")
    assert result.state is VerifierState.HARD_CONTRADICTION
    assert "quantity" in result.contradictions


def test_unknown_never_contradicts() -> None:
    result = _verify("No numeric details.", "The discount 6% applies.")
    assert result.contradictions == ()
    assert result.state is VerifierState.UNKNOWN_INSUFFICIENT_EVIDENCE


def test_no_entity_overlap_never_accepts() -> None:
    query = envelope("q", "Filed event-id EVT-123.", entity="a")
    cand = envelope("c", "Recorded event-id EVT-123.", entity="b")
    result = verify(
        query,
        cand,
        normalize_slots(extract_slots(query.text)),
        normalize_slots(extract_slots(cand.text)),
    )
    assert not result.scope_compatible
    assert result.strong_anchors == ("S1",)
    assert result.state is VerifierState.UNKNOWN_INSUFFICIENT_EVIDENCE


def test_series_unresolved_blocks_material_path() -> None:
    text = "series ABC discount 5.5%. Payment due 12 June 2026."
    result = _verify(text, text)
    assert result.series_unresolved
    assert len(result.material_anchors) >= 2
    assert result.strong_anchors == ()
    assert result.state is VerifierState.UNKNOWN_INSUFFICIENT_EVIDENCE


def test_same_series_different_instance_contradicts() -> None:
    result = _verify("series ABC instance 4 occurred.", "series ABC instance 5 occurred.")
    assert result.state is VerifierState.HARD_CONTRADICTION
    assert "instance_key" in result.contradictions


def test_same_series_same_instance_is_s4() -> None:
    result = _verify("series ABC instance 4 was logged.", "series ABC instance 4 was logged.")
    assert "S4" in result.strong_anchors
    assert not series_unresolved(
        normalize_slots(extract_slots("series ABC instance 4 was logged.")),
        normalize_slots(extract_slots("series ABC instance 4 was logged.")),
    )
    assert result.state is VerifierState.POSITIVE_VERIFICATION_EVIDENCE


def test_s2_ticket_accepts() -> None:
    result = _verify("Opened ticket T-9182.", "Closed ticket T-9182.")
    assert "S2" in result.strong_anchors
    assert result.state is VerifierState.POSITIVE_VERIFICATION_EVIDENCE


def test_s3_anchor_accepts() -> None:
    result = _verify("Code OPS-GL-04 is listed.", "See OPS-GL-04 in the log.")
    assert "S3" in result.strong_anchors
    assert result.state is VerifierState.POSITIVE_VERIFICATION_EVIDENCE


def test_validity_reversed_vs_superseded_contradicts() -> None:
    result = _verify("This is a reversal.", "The earlier note is superseded.")
    assert result.state is VerifierState.HARD_CONTRADICTION
    assert "validity_state" in result.contradictions


def test_version_mismatch_contradicts() -> None:
    result = _verify("This is version 2.", "This is version 3.")
    assert result.state is VerifierState.HARD_CONTRADICTION
    assert "version" in result.contradictions
