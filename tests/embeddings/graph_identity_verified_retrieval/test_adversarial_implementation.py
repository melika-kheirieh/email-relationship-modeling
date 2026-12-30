"""Remaining adversarial implementation contracts."""

from __future__ import annotations

from datetime import date

from src import INSPECTION_K, SEMANTIC_RESERVED_MAX
from src import hybrid_policy
from src.eligibility import is_graph_eligible
from src.hybrid_policy import hybrid_inspected
from src.models import FamilyDecision
from src.runtime import run_system
from src.verification import verify
from src.walk import walk

from tests.embeddings.graph_identity_verified_retrieval.fixtures import envelope, nslots


def test_same_budget_abcd() -> None:
    assert INSPECTION_K == 3
    assert SEMANTIC_RESERVED_MAX == 1


def test_high_fake_cosine_alone_does_not_accept() -> None:
    query = envelope("impl-test-q", "hello world", entity="e1")
    cand = envelope("impl-test-c", "hello world", entity="e1")
    result = run_system("B", query, [cand], semantic_scores={"impl-test-c": 0.999})
    assert result.decision is not FamilyDecision.ACCEPT


def test_high_bm25_alone_does_not_accept() -> None:
    query = envelope("impl-test-q", "invoice refund unique-token-aaa", entity="e1")
    cand = envelope("impl-test-c", "invoice refund unique-token-aaa", entity="e1")
    result = run_system("A", query, [cand])
    assert result.decision is not FamilyDecision.ACCEPT


def test_same_topic_same_entity_distinct_event_does_not_accept() -> None:
    query = envelope("impl-test-q", "Discussed the same vendor outage again.", entity="e1")
    cand = envelope("impl-test-c", "Discussed the same vendor outage again later.", entity="e1")
    assert walk(query, [cand]).decision is not FamilyDecision.ACCEPT


def test_same_amount_deadline_distinct_event_cannot_auto_accept() -> None:
    query = envelope(
        "impl-test-q",
        "Payment due 12 June 2026. The price is USD 1000.",
        entity="e1",
    )
    cand = envelope(
        "impl-test-c",
        "Payment due 12 June 2026. The price is USD 1000. Different occurrence.",
        entity="e1",
    )
    result = walk(query, [cand])
    assert result.decision is not FamilyDecision.ACCEPT


def test_repeated_event_instance_cannot_auto_accept() -> None:
    query = envelope("impl-test-q", "This is series WEEKLY instance 1.", entity="e1")
    cand = envelope("impl-test-c", "This is series WEEKLY instance 2.", entity="e1")
    result = walk(query, [cand])
    assert result.decision is not FamilyDecision.ACCEPT
    assert result.inspections[0].verification.contradictions == ("X3",)


def test_neighboring_occurrence_conflict_rejected() -> None:
    query = envelope("impl-test-q", "The meeting occurred 12 June 2026.", entity="e1")
    cand = envelope("impl-test-c", "The meeting occurred 19 June 2026.", entity="e1")
    result = walk(query, [cand])
    assert result.inspections[0].verification.contradictions == ("X4",)


def test_graph_scope_does_not_drop_on_instance_validity_thread() -> None:
    query = envelope(
        "impl-test-q",
        "currently valid instance 1",
        entity="e1",
        event_series_id="WEEKLY",
        validity_state="current",
        thread_id="th-a",
    )
    cand = envelope(
        "impl-test-c",
        "superseded instance 2",
        entity="e1",
        event_series_id="WEEKLY",
        validity_state="superseded",
        thread_id="th-b",
    )
    assert is_graph_eligible(query, cand) is True


def test_no_rrf_implementation() -> None:
    assert not hasattr(hybrid_policy, "rrf")
    assert "rrf" not in hybrid_policy.hybrid_inspected.__code__.co_varnames
    source = hybrid_policy.hybrid_inspected.__code__.co_varnames
    assert "weight" not in source
    assert "fusion" not in source


def test_no_weighted_fusion_symbol() -> None:
    import inspect

    text = inspect.getsource(hybrid_policy)
    assert "weighted_fusion" not in text
    assert "reciprocal_rank" not in text


def test_d_system_uses_hybrid_and_graph_scope() -> None:
    query = envelope("impl-test-q", "alpha unique-token-bbb", entity="e1")
    a = envelope("impl-test-c1", "alpha unique-token-bbb unique-token-bbb", entity="e1")
    b = envelope("impl-test-c2", "alpha unique-token-bbb", entity="e1")
    c = envelope("impl-test-c4", "alpha unique-token-bbb extra extra", entity="e1")
    semantic_only = envelope("impl-test-c3", "unrelated garden", entity="e1")
    result = run_system(
        "D",
        query,
        [a, b, c, semantic_only],
        semantic_scores={
            "impl-test-c1": 0.1,
            "impl-test-c2": 0.2,
            "impl-test-c4": 0.15,
            "impl-test-c3": 0.99,
        },
    )
    inspected_ids = [item.record_id for item in result.inspections]
    assert "impl-test-c3" in inspected_ids
    assert inspected_ids[-1] == "impl-test-c3"
    assert len(inspected_ids) <= 3


def test_envelope_namespace_alone_does_not_accept() -> None:
    query = envelope("impl-test-q", "q", entity="e1", instrument_namespace="ticket")
    cand = envelope("impl-test-c", "c", entity="e1", instrument_namespace="ticket")
    result = verify(query, cand, nslots(), nslots())
    assert result.accepts is False


def test_participant_only_overlap_cannot_accept() -> None:
    query = envelope(
        "impl-test-q",
        "EVT-9 is filed.",
        entity=None,
        entities=frozenset(),
        participants=frozenset({"p1"}),
    )
    cand = envelope(
        "impl-test-c",
        "EVT-9 is confirmed.",
        entity=None,
        entities=frozenset(),
        participants=frozenset({"p1"}),
    )
    result = walk(query, [cand])
    assert result.decision is not FamilyDecision.ACCEPT


def test_hybrid_inspects_at_most_three_when_many_qwen_only() -> None:
    bm25 = ["impl-test-a", "impl-test-b", "impl-test-c"]
    qwen = ["impl-test-x", "impl-test-y", "impl-test-z"]
    inspected = hybrid_inspected(bm25, qwen)
    assert len(inspected) == 3
    assert inspected[:2] == ["impl-test-a", "impl-test-b"]
    assert inspected[2] == "impl-test-x"
