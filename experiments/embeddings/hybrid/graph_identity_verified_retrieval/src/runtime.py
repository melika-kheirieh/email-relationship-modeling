"""System orchestration A/B/C/D. Semantic ranking is injected; never loads Qwen."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from . import INSPECTION_K
from .bm25 import rank_bm25
from .eligibility import SCOPE_BASELINE, SCOPE_GRAPH, eligibility_pool
from .hybrid_policy import hybrid_inspected
from .models import RecordEnvelope, WalkResult, reject_evaluation_kwargs
from .semantic_encoder import FakeScoreRanker
from .walk import walk

SYSTEM_A = "A"
SYSTEM_B = "B"
SYSTEM_C = "C"
SYSTEM_D = "D"

SYSTEM_SCOPE = {
    SYSTEM_A: SCOPE_BASELINE,
    SYSTEM_B: SCOPE_BASELINE,
    SYSTEM_C: SCOPE_GRAPH,
    SYSTEM_D: SCOPE_GRAPH,
}
SYSTEM_USES_SEMANTIC = {SYSTEM_B, SYSTEM_D}
SYSTEM_USES_GRAPH_TIES = {SYSTEM_C, SYSTEM_D}


def _by_id(records: Sequence[RecordEnvelope]) -> dict[str, RecordEnvelope]:
    return {record.record_id: record for record in records}


def run_system(
    system_code: str,
    query: RecordEnvelope,
    records: Sequence[RecordEnvelope],
    *,
    semantic_scores: Mapping[str, float] | None = None,
    inspection_k: int = INSPECTION_K,
    **kwargs: object,
) -> WalkResult:
    reject_evaluation_kwargs(kwargs)
    if system_code not in SYSTEM_SCOPE:
        raise ValueError(f"unknown system: {system_code}")
    if inspection_k != INSPECTION_K:
        raise ValueError("inspection_k is frozen at 3")
    scope = SYSTEM_SCOPE[system_code]
    use_graph_ties = system_code in SYSTEM_USES_GRAPH_TIES
    pool = eligibility_pool(query, records, scope=scope)
    bm25_ranked = rank_bm25(query, pool, use_graph_ties=use_graph_ties)
    if system_code in SYSTEM_USES_SEMANTIC:
        if semantic_scores is None:
            raise ValueError("semantic systems require injected FakeScoreRanker scores in this checkpoint")
        qwen_ranked = FakeScoreRanker(semantic_scores).rank(query, pool, use_graph_ties=use_graph_ties)
        inspected_ids = hybrid_inspected(bm25_ranked, qwen_ranked)
    else:
        inspected_ids = bm25_ranked[:inspection_k]
    lookup = _by_id(pool)
    inspected = [lookup[record_id] for record_id in inspected_ids if record_id in lookup]
    return walk(query, inspected, inspection_k=inspection_k)
