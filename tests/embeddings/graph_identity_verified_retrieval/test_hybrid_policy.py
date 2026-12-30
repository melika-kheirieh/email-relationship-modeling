"""Hybrid reserved-slot policy. inspection_k=3, reserved_max=1, BM25 fill first."""

from __future__ import annotations

import pytest

from src.hybrid_policy import hybrid_inspected


def test_qwen_only_empty_is_bm25_top3() -> None:
    bm25 = ["impl-test-a", "impl-test-b", "impl-test-c", "impl-test-d"]
    qwen = ["impl-test-a", "impl-test-b", "impl-test-c"]
    assert hybrid_inspected(bm25, qwen) == ["impl-test-a", "impl-test-b", "impl-test-c"]


def test_qwen_only_exists_is_bm25_top2_plus_one_qwen_only() -> None:
    bm25 = ["impl-test-a", "impl-test-b", "impl-test-c"]
    qwen = ["impl-test-z", "impl-test-a", "impl-test-b"]
    assert hybrid_inspected(bm25, qwen) == ["impl-test-a", "impl-test-b", "impl-test-z"]


def test_only_one_reserved_slot() -> None:
    bm25 = ["impl-test-a", "impl-test-b", "impl-test-c"]
    qwen = ["impl-test-y", "impl-test-z", "impl-test-w"]
    inspected = hybrid_inspected(bm25, qwen)
    assert inspected == ["impl-test-a", "impl-test-b", "impl-test-y"]
    assert inspected.count("impl-test-z") == 0
    assert inspected.count("impl-test-w") == 0


def test_qwen_only_appended_after_bm25_fill() -> None:
    bm25 = ["impl-test-a", "impl-test-b", "impl-test-c"]
    qwen = ["impl-test-q", "impl-test-a", "impl-test-b"]
    inspected = hybrid_inspected(bm25, qwen)
    assert inspected[-1] == "impl-test-q"
    assert inspected[0] != "impl-test-q"


def test_no_inspection_list_greater_than_3() -> None:
    bm25 = ["impl-test-a", "impl-test-b", "impl-test-c", "impl-test-d"]
    qwen = ["impl-test-x", "impl-test-y", "impl-test-z"]
    assert len(hybrid_inspected(bm25, qwen)) == 3


def test_duplicate_candidate_ids_cannot_create_duplicate_inspections() -> None:
    bm25 = ["impl-test-a", "impl-test-a", "impl-test-b", "impl-test-c"]
    qwen = ["impl-test-a", "impl-test-x", "impl-test-x"]
    inspected = hybrid_inspected(bm25, qwen)
    assert len(inspected) == len(set(inspected))
    assert len(inspected) <= 3


def test_deterministic_input_ordering() -> None:
    bm25 = ["impl-test-b", "impl-test-a", "impl-test-c"]
    qwen = ["impl-test-z", "impl-test-b", "impl-test-a"]
    first = hybrid_inspected(bm25, qwen)
    second = hybrid_inspected(list(bm25), list(qwen))
    assert first == second == ["impl-test-b", "impl-test-a", "impl-test-z"]


def test_reserved_max_two_is_rejected() -> None:
    with pytest.raises(ValueError, match="semantic_reserved_max"):
        hybrid_inspected(["a", "b", "c"], ["x"], reserved_max=2)


def test_inspection_k_not_three_is_rejected() -> None:
    with pytest.raises(ValueError, match="inspection_k"):
        hybrid_inspected(["a", "b", "c", "d", "e"], ["x"], inspection_k=5)


def test_consider_k_not_three_is_rejected() -> None:
    with pytest.raises(ValueError, match="bm25_consider_k"):
        hybrid_inspected(["a", "b", "c"], ["x"], bm25_consider_k=5)
    with pytest.raises(ValueError, match="semantic_consider_k"):
        hybrid_inspected(["a", "b", "c"], ["x"], semantic_consider_k=5)
