"""Deterministic ranker ordering tests. Implementation fixtures only."""

from __future__ import annotations

from src.deterministic_ranker import identifier_tokens, rank_deterministic
from src.extraction import extract_slots
from src.normalization import normalize_slots

from tests.embeddings.hybrid.fixtures import IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK, envelope

assert IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK is True


def test_identifier_tokens_exclude_material_values() -> None:
    slots = normalize_slots(extract_slots("ticket T-9182 price USD 1,000 due 12 June 2026."))
    tokens = identifier_tokens(slots)
    joined = " ".join(tokens)
    assert "T-9182" in joined
    assert "1000" not in joined
    assert "2026" not in joined


def test_shared_identifier_outranks_jaccard() -> None:
    query = envelope("q", "Need ticket T-9182 follow-up with extra wording.")
    with_id = envelope("id", "ticket T-9182 only")
    lexical = envelope("lex", "Need follow-up with extra wording about nothing.")
    ranked = rank_deterministic(query, [lexical, with_id])
    assert ranked[0] == "id"


def test_jaccard_then_record_id_tie_break() -> None:
    query = envelope("q", "alpha beta")
    high = envelope("b", "alpha beta gamma")
    low = envelope("a", "unrelated text")
    ranked = rank_deterministic(query, [high, low])
    assert ranked[0] == "b"
    tied = rank_deterministic(query, [envelope("z", "alpha"), envelope("m", "alpha")])
    assert tied == ["m", "z"]
