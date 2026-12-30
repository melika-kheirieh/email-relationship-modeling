"""Local-only Semantic Deduplication vector cache. Lookup before any model load."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .hashing import canonical_json
from .policy import CACHE_DIR, CACHE_NAMESPACE, ROLE_DOCUMENT, ROLE_QUERY
from .representation import cache_key_for_text, cache_key_payload, representation_spec


class VectorCache:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else CACHE_DIR

    def path_for_key(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.path_for_key(key)
        if not path.is_file():
            return None
        import json

        return json.loads(path.read_text(encoding="utf-8"))

    def has(self, key: str) -> bool:
        return self.path_for_key(key).is_file()

    def store(self, key: str, payload: Mapping[str, Any]) -> Path:
        path = self.path_for_key(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(canonical_json(dict(payload)) + "\n", encoding="utf-8")
        return path

    def lookup_texts(
        self, texts: list[str], *, role: str
    ) -> tuple[dict[str, dict[str, Any]], list[str], int]:
        """Return (hits_by_text, missing_texts, unused_legacy_count). Does not load a model."""
        spec = representation_spec()
        hits: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        for text in texts:
            key = cache_key_for_text(text, role, spec)
            payload = self.get(key)
            if payload is None:
                missing.append(text)
                continue
            if payload.get("namespace") not in {None, CACHE_NAMESPACE}:
                missing.append(text)
                continue
            if role == ROLE_DOCUMENT and payload.get("role") not in {None, ROLE_DOCUMENT}:
                missing.append(text)
                continue
            if role == ROLE_QUERY and payload.get("role") not in {None, ROLE_QUERY}:
                missing.append(text)
                continue
            hits[text] = payload
        return hits, missing, 0

    def store_vector(
        self,
        text: str,
        vector: list[float],
        *,
        role: str,
        extra: Mapping[str, Any] | None = None,
    ) -> str:
        spec = representation_spec()
        key = cache_key_for_text(text, role, spec)
        payload = {
            **cache_key_payload(text, role, spec),
            "cache_key": key,
            "vector": vector,
            "dimension": len(vector),
        }
        if extra:
            payload.update(dict(extra))
        self.store(key, payload)
        return key
