"""P6 candidate-budget tests. Synthetic ranked ids, no labels, no Qwen."""

from __future__ import annotations

from src.hybrid_policy import p6_inspected

from tests.embeddings.hybrid.fixtures import IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK

assert IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK is True


def test_occupancy_5_plus_0() -> None:
    bm25 = ["b1", "b2", "b3", "b4", "b5", "b6"]
    qwen = ["b1", "b2", "b3", "b4", "b5"]
    inspected = p6_inspected(bm25, qwen)
    assert inspected == ["b1", "b2", "b3", "b4", "b5"]
    assert len(inspected) == 5


def test_occupancy_4_plus_1() -> None:
    bm25 = ["b1", "b2", "b3", "b4", "b5"]
    qwen = ["b1", "b2", "b3", "b4", "q1"]
    inspected = p6_inspected(bm25, qwen)
    assert inspected == ["b1", "b2", "b3", "b4", "q1"]


def test_occupancy_3_plus_2() -> None:
    bm25 = ["b1", "b2", "b3", "b4", "b5"]
    qwen = ["q1", "q2", "b1", "b2", "b3"]
    inspected = p6_inspected(bm25, qwen)
    assert inspected == ["b1", "b2", "b3", "q1", "q2"]


def test_duplicate_removal_and_qwen_order() -> None:
    bm25 = ["a", "b", "c", "d", "e"]
    qwen = ["c", "x", "a", "y", "b"]
    inspected = p6_inspected(bm25, qwen)
    assert inspected == ["a", "b", "c", "x", "y"]
    assert len(inspected) == len(set(inspected))


def test_short_pools() -> None:
    inspected = p6_inspected(["a", "b"], ["x", "a"])
    assert inspected == ["a", "b", "x"]
    assert len(inspected) <= 5


def test_max_length_at_most_five() -> None:
    bm25 = [f"b{i}" for i in range(10)]
    qwen = [f"q{i}" for i in range(10)]
    inspected = p6_inspected(bm25, qwen)
    assert len(inspected) == 5
    assert inspected[:3] == ["b0", "b1", "b2"]
    assert inspected[3:] == ["q0", "q1"]
