"""Cache-first encoding. Model load happens only after a documented miss."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .cache import VectorCache
from .policy import ROLE_DOCUMENT, ROLE_QUERY
from .ranking import l2_norm
from .representation import cache_key_for_text, format_qwen_input, representation_spec


@dataclass
class EncodeResult:
    vectors: dict[str, list[float]]
    records: dict[str, dict[str, Any]]
    cache_hits: int
    cache_misses: int
    model_loaded: bool
    encode_seconds: float | None
    lookup_before_model_load: bool = True
    missing_texts: list[str] = field(default_factory=list)
    dimensions: set[int] = field(default_factory=set)
    norms: list[float] = field(default_factory=list)
    truncated: int = 0
    role: str = ROLE_QUERY
    legacy_query_reuses: int = 0
    backend: Any | None = None


def resolve_vectors(
    texts: Sequence[str],
    *,
    role: str,
    cache: VectorCache,
    model_loader: Callable[[], Any] | None = None,
    backend: Any | None = None,
) -> EncodeResult:
    """Look up the cache for every text BEFORE considering a model load."""
    if role not in {ROLE_QUERY, ROLE_DOCUMENT}:
        raise ValueError(f"unsupported role {role}")
    unique: list[str] = []
    seen: set[str] = set()
    for text in texts:
        if text not in seen:
            unique.append(text)
            seen.add(text)
    hits, missing, legacy_reuses = cache.lookup_texts(unique, role=role)
    vectors: dict[str, list[float]] = {}
    records: dict[str, dict[str, Any]] = {}
    for text, payload in hits.items():
        vector = list(payload["vector"])
        vectors[text] = vector
        records[text] = payload
    model_loaded = False
    encode_seconds = None
    truncated = 0
    used_backend = backend
    if missing:
        if used_backend is None:
            if model_loader is None:
                from .backend import default_model_loader

                model_loader = default_model_loader
            used_backend = model_loader()
            model_loaded = True
        started = time.perf_counter()
        encoded = used_backend.encode_texts(missing, role=role)
        encode_seconds = time.perf_counter() - started
        spec = representation_spec()
        for item in encoded:
            text = item["text"]
            if item.get("truncated"):
                truncated += 1
            if item["vector"] is None:
                raise ValueError(f"unsupported text could not be encoded: {item.get('unsupported_reason')}")
            extra = {
                "formatted_text": item["formatted_text"],
                "token_count": item["token_count"],
                "truncated": bool(item.get("truncated")),
                "supported": True,
                "role": role,
                "model_id": spec["model_id"],
                "model_revision": spec["model_revision"],
                "tokenizer_revision": spec["tokenizer_revision"],
                "pooling_strategy": spec["pooling_strategy"],
                "normalization_strategy": spec["normalization_strategy"],
            }
            cache.store_vector(text, item["vector"], role=role, extra=extra)
            payload = cache.get(cache_key_for_text(text, role, spec))
            assert payload is not None
            vectors[text] = list(payload["vector"])
            records[text] = payload
    norms = [l2_norm(vectors[text]) for text in unique]
    dimensions = {len(vectors[text]) for text in unique}
    return EncodeResult(
        vectors=vectors,
        records=records,
        cache_hits=len(hits),
        cache_misses=len(missing),
        model_loaded=model_loaded,
        encode_seconds=encode_seconds,
        lookup_before_model_load=True,
        missing_texts=list(missing),
        dimensions=dimensions,
        norms=norms,
        truncated=truncated,
        role=role,
        legacy_query_reuses=legacy_reuses,
        backend=used_backend,
    )


def formatted_preview(text: str, role: str = ROLE_QUERY) -> str:
    return format_qwen_input(text, role=role)
