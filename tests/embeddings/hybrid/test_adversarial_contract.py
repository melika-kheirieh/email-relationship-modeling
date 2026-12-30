"""Pre-freeze adversarial contract tests. Implementation fixtures, not benchmark data."""

from __future__ import annotations

from datetime import date

import pytest

from src.bm25 import rank_bm25
from src.deterministic_ranker import identifier_tokens, rank_deterministic
from src.eligibility import eligibility_pool, is_eligible
from src.extraction import extract_slots
from src.hybrid_policy import p6_inspected
from src.models import (
    CandidateAction,
    FamilyDecision,
    Presence,
    VerifierState,
    parse_runtime_record,
    reject_evaluation_kwargs,
)
from src.normalization import normalize_slots
from src.verification import verify
from src.walk import walk

from tests.embeddings.hybrid.fixtures import IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK, envelope

assert IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK is True

GOLD_FIELDS = {
    "gold_label": "DUPLICATE",
    "gold_slots": {"deadline": "x"},
    "category": "lexical_duplicate",
    "dangerous_flag": True,
    "expected_duplicate_id": "c-gold",
}


def _norm(text: str):
    return normalize_slots(extract_slots(text))


def _verify(query_text: str, cand_text: str, *, entity: str = "entity-1"):
    query = envelope("q", query_text, entity=entity)
    cand = envelope("c", cand_text, entity=entity)
    return verify(query, cand, _norm(query.text), _norm(cand.text))


def test_bare_event_word_is_not_event_id() -> None:
    slots = extract_slots("Please review event 12 in the packet.")
    assert not slots.explicit_event_id.is_known


def test_cue_substring_does_not_create_deadline() -> None:
    slots = extract_slots("The maybe 12 June 2026 conversation continued.")
    assert not slots.deadline.is_known
    overdue = extract_slots("The overdue 12 June 2026 item remains open.")
    assert not overdue.deadline.is_known


def test_equivalent_deadline_renderings_are_one_value() -> None:
    text = "Payment due 12 June 2026, also due 2026-06-12."
    slots = extract_slots(text)
    assert slots.deadline.is_known
    assert _norm(text).deadline.known_value() == date(2026, 6, 12)


def test_equivalent_amount_renderings_are_one_m2() -> None:
    text = "The price is USD 1000 and also $1,000."
    slots = _norm(text)
    assert slots.amount_minor.known_value() == 100000
    assert slots.currency.known_value() == "USD"
    result = _verify(text, text)
    assert result.material_anchors.count("M2") == 1
    assert "M2" in result.material_anchors


def test_equivalent_percentage_renderings_are_one_m3() -> None:
    text = "The discount 5.50% and the discount 5.5 percent apply."
    slots = _norm(text)
    assert slots.percentage.is_known
    assert slots.percentage_role.known_value() == "discount"
    result = _verify(text, text)
    assert result.material_anchors.count("M3") == 1


def test_repeated_quantity_and_version_are_one_anchor() -> None:
    qty = "Print 10 units and also quantity 10 units."
    slots = _norm(qty)
    assert slots.quantity.is_known
    assert slots.unit.known_value() == "unit"
    result = _verify(qty, qty)
    assert result.material_anchors.count("M4") == 1
    version = "This is version 3 and version 3 again."
    vslots = _norm(version)
    assert vslots.version.known_value() == 3
    vresult = _verify(version, version)
    assert vresult.material_anchors.count("M5") == 1


def test_distinct_material_types_may_count_as_two() -> None:
    text = "Payment due 12 June 2026. The price is USD 1,000."
    result = _verify(text, text)
    assert set(result.material_anchors) >= {"M1", "M2"}
    assert result.state is VerifierState.POSITIVE_VERIFICATION_EVIDENCE


def test_raw_number_without_percent_cue_is_unknown() -> None:
    slots = extract_slots("The recorded ratio is 0.0550 in the table.")
    assert not slots.percentage.is_known


def test_raw_number_without_currency_is_unknown() -> None:
    slots = extract_slots("The recorded total is 1000 in the table.")
    assert not slots.amount.is_known


def test_june_12_without_deadline_cue_is_unknown() -> None:
    slots = extract_slots("We discussed June 12, 2026 during the call.")
    assert not slots.deadline.is_known


def test_weekly_review_is_not_series() -> None:
    slots = extract_slots("The weekly review will continue as planned.")
    assert not slots.event_series_id.is_known


def test_fourth_meeting_is_not_instance_key() -> None:
    slots = extract_slots("the fourth meeting is on the calendar.")
    assert not slots.instance_key.is_known


def test_event_code_evt_is_not_double_counted_as_s3() -> None:
    text = "Logged event-code EVT-123 for the filing."
    slots = _norm(text)
    assert slots.explicit_event_id.known_value() == "EVT-123"
    assert not slots.stable_event_anchor.is_known
    result = _verify(text, text)
    assert result.strong_anchors == ("S1",)


def test_anchor_ticket_is_not_double_counted_as_s3() -> None:
    text = "See anchor: T-9182 in the log."
    slots = _norm(text)
    assert slots.instrument_id.known_value() == "T-9182"
    assert slots.instrument_type.known_value() == "ticket"
    assert not slots.stable_event_anchor.is_known
    result = _verify(text, text)
    assert result.strong_anchors == ("S2",)
    tokens = identifier_tokens(slots)
    assert len(tokens) == 1


def test_three_segment_instrument_surface_is_not_independent_s3() -> None:
    text = "Filed CONTRACT-ABC-123 today."
    slots = _norm(text)
    assert slots.instrument_type.known_value() == "contract"
    assert not slots.stable_event_anchor.is_known
    result = _verify(text, text)
    assert result.strong_anchors == ("S2",)
    assert result.strong_anchors.count("S3") == 0


def test_independent_s1_and_s3_remain_distinct_when_tokens_differ() -> None:
    text = "Filed event-id EVT-123 and tracking code OPS-GL-04."
    slots = _norm(text)
    assert slots.explicit_event_id.known_value() == "EVT-123"
    assert slots.stable_event_anchor.known_value() == "OPS-GL-04"
    result = _verify(text, text)
    assert set(result.strong_anchors) == {"S1", "S3"}


def test_po_and_evt_three_segment_collision_examples() -> None:
    po = _norm("Opened PO-ABC-123 for the account.")
    assert po.instrument_type.known_value() == "order"
    assert not po.stable_event_anchor.is_known
    evt = _norm("Code EVT-ABC-123 is listed.")
    assert not evt.explicit_event_id.is_known
    assert evt.stable_event_anchor.known_value() == "EVT-ABC-123"


def test_multiple_deadlines_are_ambiguous() -> None:
    slots = extract_slots("old deadline June 12, 2026, new deadline June 19, 2026")
    assert slots.deadline.presence is Presence.AMBIGUOUS
    result = _verify(
        "old deadline June 12, 2026, new deadline June 19, 2026",
        "Payment due 12 June 2026.",
    )
    assert result.contradictions == ()
    assert "M1" not in result.material_anchors


def test_multiple_percentages_are_ambiguous() -> None:
    slots = extract_slots("5.5% previously, now 6%")
    assert slots.percentage.presence is Presence.AMBIGUOUS
    result = _verify("5.5% previously, now 6%", "The discount 5.5% applies.")
    assert "percentage" not in result.contradictions
    assert "M3" not in result.material_anchors


def test_multiple_tickets_are_ambiguous_without_invented_chronology() -> None:
    slots = extract_slots("ticket T-441 supersedes ticket T-442")
    assert slots.instrument_id.presence is Presence.AMBIGUOUS
    assert slots.validity_state.known_value() == "superseded"


def test_multiple_versions_are_ambiguous() -> None:
    slots = extract_slots("version 2 replaced by version 3")
    assert slots.version.presence is Presence.AMBIGUOUS
    assert not slots.validity_state.is_known


def test_percentages_with_different_roles_are_not_silently_merged() -> None:
    slots = extract_slots("The discount 5.5% and the penalty 6% apply.")
    assert slots.percentage.presence is Presence.AMBIGUOUS
    assert slots.percentage_role.presence is Presence.AMBIGUOUS


def test_quantities_with_different_units_are_ambiguous() -> None:
    slots = extract_slots("Print 10 copies and reserve 10 seats.")
    assert slots.quantity.presence is Presence.AMBIGUOUS
    assert slots.unit.presence is Presence.AMBIGUOUS


def test_two_instrument_ids_are_ambiguous() -> None:
    slots = extract_slots("Opened ticket T-441 and ticket T-442.")
    assert slots.instrument_id.presence is Presence.AMBIGUOUS


def test_quoted_historical_text_follows_raw_text_contract() -> None:
    """Runtime text is current record text. Quotes are not a frozen Hybrid layer."""
    slots = extract_slots('The prior note said "Payment due 12 June 2026."')
    assert slots.deadline.is_known


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Filed event-id EVT-123.", "Filed event-id EVT-124."),
        ("Opened ticket T-441.", "Opened ticket T-442."),
        ("Payment due 12 June 2026.", "Payment due 19 June 2026."),
        ("The discount 5.5% applies.", "The discount 6% applies."),
        ("Print 4000 copies.", "Print 6000 copies."),
        ("This is version 2.", "This is version 3."),
        ("This is a reversal.", "The earlier note is superseded."),
        ("Code OPS-GL-04 is listed.", "Code OPS-GL-05 is listed."),
        ("series ABC instance 4 occurred.", "series ABC instance 5 occurred."),
        ("The price is USD 1,000.", "The price is USD 2,000."),
    ],
)
def test_contradiction_symmetry(left: str, right: str) -> None:
    ab = _verify(left, right)
    ba = _verify(right, left)
    assert ab.state is ba.state
    assert sorted(ab.contradictions) == sorted(ba.contradictions)
    assert sorted(ab.strong_anchors) == sorted(ba.strong_anchors)
    assert sorted(ab.material_anchors) == sorted(ba.material_anchors)
    assert ab.series_unresolved is ba.series_unresolved


def test_unknown_and_ambiguous_are_never_evidence_or_contradiction() -> None:
    unknown = _verify("No numeric details.", "The discount 6% applies.")
    assert unknown.contradictions == ()
    assert unknown.strong_anchors == ()
    assert unknown.material_anchors == ()
    assert unknown.state is VerifierState.UNKNOWN_INSUFFICIENT_EVIDENCE
    ambiguous = _verify(
        "event-id EVT-123 versus event-id EVT-124",
        "Filed event-id EVT-123.",
    )
    assert ambiguous.contradictions == ()
    assert "S1" not in ambiguous.strong_anchors
    assert ambiguous.state is VerifierState.UNKNOWN_INSUFFICIENT_EVIDENCE


def test_series_same_instance_is_s4() -> None:
    result = _verify("series ABC instance 4 was logged.", "series ABC #4 was logged.")
    assert "S4" in result.strong_anchors
    assert not result.series_unresolved


def test_series_different_instance_contradicts() -> None:
    result = _verify("series ABC instance 4 occurred.", "series ABC instance 5 occurred.")
    assert result.state is VerifierState.HARD_CONTRADICTION
    assert "instance_key" in result.contradictions


def test_series_query_instance_unknown_is_unresolved() -> None:
    result = _verify("series ABC continues.", "series ABC instance 4 occurred.")
    assert result.series_unresolved
    assert "S4" not in result.strong_anchors
    assert result.state is not VerifierState.HARD_CONTRADICTION


def test_series_candidate_instance_unknown_is_unresolved() -> None:
    result = _verify("series ABC instance 4 occurred.", "series ABC continues.")
    assert result.series_unresolved
    assert "S4" not in result.strong_anchors


def test_different_series_same_instance_is_not_s4() -> None:
    result = _verify("series ABC instance 4 occurred.", "series XYZ instance 4 occurred.")
    assert "S4" not in result.strong_anchors
    assert not result.series_unresolved
    assert "instance_key" not in result.contradictions


def test_no_series_same_instance_is_not_s4() -> None:
    result = _verify("The fourth instance was logged.", "The fourth instance was logged.")
    assert "S4" not in result.strong_anchors


def test_unresolved_series_blocks_material_path() -> None:
    text = "series ABC discount 5.5%. Payment due 12 June 2026."
    result = _verify(text, text)
    assert result.series_unresolved
    assert len(result.material_anchors) >= 2
    assert result.state is VerifierState.UNKNOWN_INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize("size", range(9))
def test_p6_pool_sizes_zero_through_eight(size: int) -> None:
    bm25 = [f"b{i}" for i in range(size)]
    qwen = [f"q{i}" for i in range(size)]
    inspected = p6_inspected(bm25, qwen)
    assert len(inspected) <= 5
    assert len(inspected) == len(set(inspected))
    bm25_top = bm25[:5]
    qwen_top = qwen[:5]
    assert set(inspected) <= set(bm25_top) | set(qwen_top)
    qwen_only = [item for item in inspected if item not in set(bm25_top)]
    assert len(qwen_only) <= 2
    bm25_positions = [bm25.index(item) for item in inspected if item in bm25]
    assert bm25_positions == sorted(bm25_positions)
    qwen_only_order = [item for item in qwen_top if item not in set(bm25_top)][:2]
    assert [item for item in inspected if item in set(qwen_only_order)] == [
        item for item in qwen_only_order if item in inspected
    ]


def test_p6_input_duplicates_do_not_inflate() -> None:
    inspected = p6_inspected(["a", "a", "b", "c", "d", "e"], ["x", "x", "a", "y", "b"])
    assert inspected == ["a", "b", "c", "x", "y"]
    assert len(inspected) == len(set(inspected))


def test_p6_is_deterministic_and_rejects_labels() -> None:
    bm25 = ["b1", "b2", "b3", "b4", "b5"]
    qwen = ["q1", "q2", "b1", "b2", "b3"]
    assert p6_inspected(bm25, qwen) == p6_inspected(list(bm25), list(qwen))
    with pytest.raises(ValueError, match="evaluation-only"):
        p6_inspected(bm25, qwen, gold_label="DUPLICATE")


def test_walk_caps_at_five_and_ignores_later_accept() -> None:
    query = envelope("q", "Filed event-id EVT-123.")
    inspected = [envelope(f"c{i}", f"Filed event-id EVT-20{i}.") for i in range(5)]
    gold_later = envelope("gold", "Recorded event-id EVT-123.")
    result = walk(query, inspected + [gold_later])
    assert len(result.inspections) == 5
    assert result.accepted_record_id is None
    assert result.decision is FamilyDecision.ABSTAIN


def test_walk_stops_on_first_accept_and_continues_on_non_accept() -> None:
    query = envelope("q", "Filed event-id EVT-123.")
    contradiction = envelope("c1", "Filed event-id EVT-124.")
    insufficient = envelope("c2", "The discount 5.5% was mentioned.")
    accept = envelope("c3", "Recorded event-id EVT-123.")
    after = envelope("c4", "Also event-id EVT-123.")
    result = walk(query, [contradiction, insufficient, accept, after])
    assert [item.action for item in result.inspections] == [
        CandidateAction.REJECT_CONTRADICTION,
        CandidateAction.CONTINUE_INSUFFICIENT,
        CandidateAction.ACCEPT,
    ]
    assert result.accepted_record_id == "c3"
    assert len(result.inspections) == 3


def test_walk_does_not_merge_and_rejects_gold_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    real_verify = verify

    def wrapped(*args, **kwargs):
        calls.append(args[1].record_id)
        return real_verify(*args, **kwargs)

    monkeypatch.setattr("src.walk.verify", wrapped)
    query = envelope("q", "Filed event-id EVT-123.")
    result = walk(
        query,
        [envelope("c1", "ordinary note"), envelope("c2", "Recorded event-id EVT-123."), envelope("c3", "Also event-id EVT-123.")],
    )
    assert calls == ["c1", "c2"]
    assert result.accepted_record_id == "c2"
    with pytest.raises(ValueError, match="evaluation-only"):
        walk(query, [], gold_label="DUPLICATE")
    with pytest.raises(TypeError):
        walk(query, [], score=0.99)


@pytest.mark.parametrize("field,value", list(GOLD_FIELDS.items()))
def test_public_entry_points_reject_evaluation_fields(field: str, value: object) -> None:
    query = envelope("q", "hello")
    cand = envelope("c", "hello")
    kwargs = {field: value}
    with pytest.raises(ValueError, match="evaluation-only"):
        extract_slots("hello", **kwargs)
    with pytest.raises(ValueError, match="evaluation-only"):
        normalize_slots(extract_slots("hello"), **kwargs)
    with pytest.raises(ValueError, match="evaluation-only"):
        verify(query, cand, _norm("hello"), _norm("hello"), **kwargs)
    with pytest.raises(ValueError, match="evaluation-only"):
        is_eligible(query, cand, **kwargs)
    with pytest.raises(ValueError, match="evaluation-only"):
        eligibility_pool(query, [cand], **kwargs)
    with pytest.raises(ValueError, match="evaluation-only"):
        rank_bm25(query, [cand], **kwargs)
    with pytest.raises(ValueError, match="evaluation-only"):
        rank_deterministic(query, [cand], **kwargs)
    with pytest.raises(ValueError, match="evaluation-only"):
        p6_inspected(["a"], ["a"], **kwargs)
    with pytest.raises(ValueError, match="evaluation-only"):
        walk(query, [cand], **kwargs)
    with pytest.raises(ValueError, match="evaluation-only"):
        parse_runtime_record(
            {
                "record_id": "q",
                "organization_id": "o",
                "account_id": "a",
                "entity_ids": ["e"],
                "participant_ids": [],
                "event_date": "2026-06-01",
                "text": "hello",
                field: value,
            }
        )


def test_reject_evaluation_kwargs_helper() -> None:
    with pytest.raises(ValueError, match="evaluation-only"):
        reject_evaluation_kwargs({"gold_label": "x"})
    with pytest.raises(TypeError):
        reject_evaluation_kwargs({"score": 1})
