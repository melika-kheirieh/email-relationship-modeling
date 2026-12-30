"""FIXED_BUDGET_BM25_BACKFILL_WITH_SEMANTIC_RESERVED_SLOT. Rank fusion is unused."""

from __future__ import annotations

from collections.abc import Sequence

from . import INSPECTION_K, SEMANTIC_RESERVED_MAX
from .models import reject_evaluation_kwargs


def _unique_preserve(seq: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in seq:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def hybrid_inspected(
    bm25_ranked: Sequence[str],
    qwen_ranked: Sequence[str],
    *,
    inspection_k: int = INSPECTION_K,
    bm25_consider_k: int | None = None,
    semantic_consider_k: int | None = None,
    reserved_max: int = SEMANTIC_RESERVED_MAX,
    **kwargs: object,
) -> list[str]:
    """Construct the frozen hybrid inspected list. No labels. No Qwen execution."""
    reject_evaluation_kwargs(kwargs)
    if reserved_max != 1:
        raise ValueError("semantic_reserved_max is frozen at 1")
    if inspection_k != 3:
        raise ValueError("inspection_k is frozen at 3")
    consider_bm25 = inspection_k if bm25_consider_k is None else bm25_consider_k
    consider_qwen = inspection_k if semantic_consider_k is None else semantic_consider_k
    if consider_bm25 != 3:
        raise ValueError("bm25_consider_k is frozen at 3")
    if consider_qwen != 3:
        raise ValueError("semantic_consider_k is frozen at 3")
    bm25_ranked = _unique_preserve(bm25_ranked)
    qwen_ranked = _unique_preserve(qwen_ranked)
    bm25_top = list(bm25_ranked[:consider_bm25])
    qwen_top = list(qwen_ranked[:consider_qwen])
    bm25_top_set = set(bm25_top)
    qwen_only = [record_id for record_id in qwen_top if record_id not in bm25_top_set]
    reserved = qwen_only[:reserved_max]
    reserved_set = set(reserved)
    fill_n = inspection_k - len(reserved)
    bm25_fill = [record_id for record_id in bm25_ranked if record_id not in reserved_set][:fill_n]
    inspected = bm25_fill + reserved
    if len(inspected) > inspection_k:
        raise RuntimeError("hybrid inspected set exceeded inspection_k")
    return inspected
