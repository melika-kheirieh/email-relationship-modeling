"""BM25 and graph-context ranking. Injected scores prove ties cannot overpower unequal scores."""

from __future__ import annotations

from datetime import date

from src.bm25 import rank_bm25, tokenize
from src.context_ranking import rank_by_scores

from tests.embeddings.graph_identity_verified_retrieval.fixtures import envelope


def test_tokenize_ascii_alnum_no_stemming() -> None:
    assert tokenize("Alpha-beta 42!") == ["alpha", "beta", "42"]


def test_bm25_deterministic_ordering() -> None:
    query = envelope("impl-test-q", "invoice refund ticket alpha")
    a = envelope("impl-test-c-a", "invoice refund ticket alpha alpha")
    b = envelope("impl-test-c-b", "unrelated garden notes")
    ranked = rank_bm25(query, [b, a], use_graph_ties=False)
    assert ranked[0] == "impl-test-c-a"


def test_bm25_record_id_tie_break() -> None:
    query = envelope("impl-test-q", "zzzz unique-token-xyz")
    a = envelope("impl-test-c-b", "no overlap here")
    b = envelope("impl-test-c-a", "no overlap here")
    ranked = rank_bm25(query, [a, b], use_graph_ties=False)
    assert ranked == ["impl-test-c-a", "impl-test-c-b"]


def test_graph_context_tie_break_for_exact_score_ties() -> None:
    query = envelope(
        "impl-test-q",
        "q",
        thread_id="th-1",
        event_series_id="SER",
        participants=frozenset({"p1"}),
        explicit_references=frozenset({"ref-1"}),
        event_date=date(2026, 6, 1),
    )
    weak = envelope("impl-test-c-aaa", "x", event_date=date(2026, 6, 10))
    strong = envelope(
        "impl-test-c-zzz",
        "x",
        thread_id="th-1",
        event_series_id="SER",
        participants=frozenset({"p1"}),
        explicit_references=frozenset({"ref-1"}),
        event_date=date(2026, 6, 2),
    )
    scores = {"impl-test-c-aaa": 1.0, "impl-test-c-zzz": 1.0}
    ranked = rank_by_scores(query, [weak, strong], scores, use_graph_ties=True)
    assert ranked[0] == "impl-test-c-zzz"


def test_graph_context_never_reorders_unequal_bm25_scores() -> None:
    query = envelope(
        "impl-test-q",
        "q",
        thread_id="th-1",
        explicit_references=frozenset({"ref-1"}),
    )
    high = envelope("impl-test-c-high", "x")
    low = envelope(
        "impl-test-c-low",
        "x",
        thread_id="th-1",
        explicit_references=frozenset({"ref-1"}),
    )
    scores = {"impl-test-c-high": 2.0, "impl-test-c-low": 1.0}
    ranked = rank_by_scores(query, [low, high], scores, use_graph_ties=True)
    assert ranked == ["impl-test-c-high", "impl-test-c-low"]


def test_graph_context_never_reorders_unequal_cosine_scores() -> None:
    query = envelope("impl-test-q", "q", thread_id="th-1")
    high = envelope("impl-test-c-high", "x")
    low = envelope("impl-test-c-low", "x", thread_id="th-1")
    scores = {"impl-test-c-high": 0.9, "impl-test-c-low": 0.2}
    ranked = rank_by_scores(query, [low, high], scores, use_graph_ties=True)
    assert ranked[0] == "impl-test-c-high"


def test_ab_uses_record_id_only_on_ties() -> None:
    query = envelope("impl-test-q", "q", thread_id="th-1", explicit_references=frozenset({"r"}))
    z = envelope("impl-test-c-z", "x", thread_id="th-1", explicit_references=frozenset({"r"}))
    a = envelope("impl-test-c-a", "x")
    scores = {"impl-test-c-z": 1.0, "impl-test-c-a": 1.0}
    ranked = rank_by_scores(query, [z, a], scores, use_graph_ties=False)
    assert ranked == ["impl-test-c-a", "impl-test-c-z"]


def test_utf8_record_id_tie() -> None:
    query = envelope("impl-test-q", "q")
    later = envelope("impl-test-c-é", "x")
    earlier = envelope("impl-test-c-a", "x")
    scores = {"impl-test-c-é": 1.0, "impl-test-c-a": 1.0}
    ranked = rank_by_scores(query, [later, earlier], scores, use_graph_ties=False)
    assert ranked[0] == "impl-test-c-a"
