"""Execute frozen systems A/B/C/D on runtime only. Gold never enters this module."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Callable

from .constants import GRAPH_SYSTEMS, INSPECTION_K, SEMANTIC_SYSTEMS, SYSTEMS

from src.bm25 import bm25_scores, rank_bm25
from src.eligibility import SCOPE_BASELINE, SCOPE_GRAPH, eligibility_pool, is_baseline_eligible, is_graph_eligible
from src.hybrid_policy import hybrid_inspected
from src.models import RecordEnvelope
from src.semantic_encoder import FakeScoreRanker
from src.walk import walk

EncodeFn = Callable[[str, str], list[float]]


def _scope(system: str) -> str:
    return SCOPE_GRAPH if system in GRAPH_SYSTEMS else SCOPE_BASELINE


def _reserved(bm25_ranked: Sequence[str], qwen_ranked: Sequence[str]) -> list[str]:
    bm25_top = set(list(bm25_ranked)[:INSPECTION_K])
    qwen_only = [record_id for record_id in list(qwen_ranked)[:INSPECTION_K] if record_id not in bm25_top]
    return qwen_only[:1]


def execute_system(
    system: str,
    query: RecordEnvelope,
    candidates: Sequence[RecordEnvelope],
    *,
    semantic_scores: Mapping[str, float] | None = None,
) -> dict:
    if system not in SYSTEMS:
        raise ValueError(system)
    scope = _scope(system)
    pool = eligibility_pool(query, candidates, scope=scope)
    pool_ids = [record.record_id for record in pool]
    use_graph_ties = system in GRAPH_SYSTEMS
    scores = bm25_scores(query, pool) if pool else {}
    bm25_ranked = rank_bm25(query, pool, use_graph_ties=use_graph_ties, scores=scores) if pool else []
    qwen_ranked: list[str] = []
    reserved: list[str] = []
    semantic_score_map: dict[str, float] = {}
    if system in SEMANTIC_SYSTEMS:
        if semantic_scores is None:
            raise ValueError("semantic systems require scores")
        semantic_score_map = {record.record_id: float(semantic_scores.get(record.record_id, 0.0)) for record in pool}
        qwen_ranked = FakeScoreRanker(semantic_score_map).rank(query, pool, use_graph_ties=use_graph_ties)
        inspected_ids = hybrid_inspected(bm25_ranked, qwen_ranked)
        reserved = _reserved(bm25_ranked, qwen_ranked)
    else:
        inspected_ids = list(bm25_ranked[:INSPECTION_K])
    lookup = {record.record_id: record for record in pool}
    inspected = [lookup[record_id] for record_id in inspected_ids if record_id in lookup]
    result = walk(query, inspected, inspection_k=INSPECTION_K)
    inspections = [
        {
            "record_id": decision.record_id,
            "action": decision.action.value,
            "verifier_state": decision.verification.state.value,
            "accepts": decision.verification.accepts,
            "review_worthy": decision.verification.review_worthy,
            "contradictions": list(decision.verification.contradictions),
            "event_identity_anchors": list(decision.verification.event_identity_anchors),
            "review_cues": list(decision.verification.review_cues),
        }
        for decision in result.inspections
    ]
    return {
        "system": system,
        "scope": scope,
        "inspection_k": INSPECTION_K,
        "eligible_ids": pool_ids,
        "bm25_ranked_ids": list(bm25_ranked),
        "bm25_scores": {key: float(value) for key, value in scores.items()},
        "semantic_ranked_ids": list(qwen_ranked),
        "semantic_scores": semantic_score_map,
        "reserved_ids": reserved,
        "inspected_ids": inspected_ids,
        "walk_order": [decision.record_id for decision in result.inspections],
        "accepted_record_id": result.accepted_record_id,
        "review_record_ids": list(result.review_record_ids),
        "family_disposition": result.decision.value,
        "inspection_count": len(result.inspections),
        "inspections": inspections,
    }


def baseline_and_graph_eligibility(query: RecordEnvelope, candidates: Sequence[RecordEnvelope]) -> dict:
    return {
        "baseline_eligible_ids": [
            record.record_id for record in candidates if is_baseline_eligible(query, record)
        ],
        "graph_eligible_ids": [record.record_id for record in candidates if is_graph_eligible(query, record)],
    }


def execute_family(
    family_id: str,
    query: RecordEnvelope,
    candidates: Sequence[RecordEnvelope],
    *,
    semantic_scores: Mapping[str, float] | None,
) -> dict:
    eligibility = baseline_and_graph_eligibility(query, candidates)
    systems = {}
    for system in SYSTEMS:
        scores = semantic_scores if system in SEMANTIC_SYSTEMS else None
        systems[system] = execute_system(system, query, candidates, semantic_scores=scores)
    return {
        "family_id": family_id,
        "baseline_eligible_ids": eligibility["baseline_eligible_ids"],
        "graph_eligible_ids": eligibility["graph_eligible_ids"],
        "systems": systems,
    }
