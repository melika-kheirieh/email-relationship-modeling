"""BM25 contract tests on synthetic non-benchmark fixtures."""

from __future__ import annotations

from src.bm25 import BM25Index, rank_bm25, tokenize

from tests.embeddings.hybrid.fixtures import IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK, envelope

assert IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK is True


def test_tokenization_ascii_alphanumeric_only() -> None:
    assert tokenize("Ticket T-9182, USD 1,000!") == ["ticket", "t", "9182", "usd", "1", "000"]


def test_bm25_ranks_distinctive_document_first() -> None:
    index = BM25Index(
        [
            ("a", "alpha alpha unique-token"),
            ("b", "beta ordinary words"),
            ("c", "gamma ordinary words"),
        ]
    )
    ranked = index.score("unique-token")
    assert ranked[0][0] == "a"


def test_bm25_tie_breaks_by_record_id() -> None:
    index = BM25Index([("b", "same token"), ("a", "same token")])
    ranked = index.score("token")
    assert [doc_id for doc_id, _ in ranked] == ["a", "b"]


def test_rank_bm25_uses_pool_texts_only() -> None:
    query = envelope("q", "unique-token request")
    pool = [
        envelope("r2", "ordinary note"),
        envelope("r1", "contains unique-token here"),
    ]
    assert rank_bm25(query, pool)[0] == "r1"
