"""Cached Qwen encoding for development runtime only. Never encodes final text."""

from __future__ import annotations

from pathlib import Path

from src.semantic_encoder import (
    CACHE_NAMESPACE,
    EXPECTED_DIMENSION,
    INSTRUCTION_SHA256,
    MODEL_ID,
    MODEL_REVISION,
    NORMALIZATION,
    POOLING,
    SemanticEncoder,
    VECTOR_DTYPE,
    pinned_snapshot_exists,
    representation_spec,
)

from .cache import VectorCache, cache_key, cosine_l2
from .constants import EXPERIMENT_ID
from .loader import refuse_final_path


class DevelopmentEncoder:
    def __init__(self, cache_dir: Path, encoder: SemanticEncoder | None = None) -> None:
        refuse_final_path(cache_dir)
        self.cache = VectorCache(cache_dir)
        self.encoder = encoder or SemanticEncoder()
        self.hits = 0
        self.misses = 0

    def _key(self, text: str, mode: str) -> str:
        return cache_key(
            experiment_id=EXPERIMENT_ID,
            model_id=MODEL_ID,
            revision=MODEL_REVISION,
            instruction_sha256=INSTRUCTION_SHA256,
            mode=mode,
            text=text,
            pooling=POOLING,
            normalization=NORMALIZATION,
            dtype=VECTOR_DTYPE,
        )

    def encode(self, text: str, mode: str) -> list[float]:
        if mode not in {"query", "document"}:
            raise ValueError(mode)
        key = self._key(text, mode)
        cached = self.cache.get(key)
        if cached is not None:
            if len(cached) != EXPECTED_DIMENSION:
                raise ValueError("cached vector dimension mismatch")
            self.hits += 1
            return cached
        self.misses += 1
        vector = self.encoder.encode_query(text) if mode == "query" else self.encoder.encode_document(text)
        self.cache.put(
            key,
            vector,
            meta={
                "experiment_id": EXPERIMENT_ID,
                "cache_namespace": CACHE_NAMESPACE,
                "mode": mode,
                "model_id": MODEL_ID,
                "revision": MODEL_REVISION,
                "instruction_sha256": INSTRUCTION_SHA256 if mode == "query" else None,
                "pooling": POOLING,
                "normalization": NORMALIZATION,
                "dtype": VECTOR_DTYPE,
            },
        )
        return vector

    def scores_for_family(self, query_text: str, candidates: list[tuple[str, str]]) -> dict[str, float]:
        query_vec = self.encode(query_text, "query")
        scores: dict[str, float] = {}
        for record_id, text in candidates:
            doc_vec = self.encode(text, "document")
            scores[record_id] = cosine_l2(query_vec, doc_vec)
        return scores


def require_pinned_snapshot() -> None:
    if not pinned_snapshot_exists():
        raise RuntimeError("pinned Qwen snapshot is missing; refusing to download")
    spec = representation_spec()
    if spec["instruction_sha256"] != INSTRUCTION_SHA256:
        raise RuntimeError("instruction SHA-256 mismatch")
