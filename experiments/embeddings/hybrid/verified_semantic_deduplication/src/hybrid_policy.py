"""P6 fixed-budget hybrid inspection list. Operates on precomputed ranks only."""

from __future__ import annotations

from collections.abc import Sequence

from . import INSPECTION_K, QWEN_RESERVED_MAX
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


def p6_inspected(
    bm25_ranked: Sequence[str],
    qwen_ranked: Sequence[str],
    *,
    inspection_k: int = INSPECTION_K,
    reserved_max: int = QWEN_RESERVED_MAX,
    **kwargs: object,
) -> list[str]:
    """Construct the frozen hybrid inspected list. No labels. No Qwen execution."""
    reject_evaluation_kwargs(kwargs)
    bm25_ranked = _unique_preserve(bm25_ranked)
    qwen_ranked = _unique_preserve(qwen_ranked)
    bm25_top = list(bm25_ranked[:inspection_k])
    qwen_top = list(qwen_ranked[:inspection_k])
    bm25_top_set = set(bm25_top)
    qwen_only = [record_id for record_id in qwen_top if record_id not in bm25_top_set]
    reserved = qwen_only[:reserved_max]
    reserved_set = set(reserved)
    fill_n = inspection_k - len(reserved)
    bm25_fill = [record_id for record_id in bm25_ranked if record_id not in reserved_set][:fill_n]
    return bm25_fill + reserved
