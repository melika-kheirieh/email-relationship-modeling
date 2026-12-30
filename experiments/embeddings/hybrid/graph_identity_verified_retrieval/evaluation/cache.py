"""Development-only vector cache. Separate from Hugging Face model cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

CACHE_DIR_NAME = "vector_cache"


def _canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def cache_key(
    *,
    experiment_id: str,
    model_id: str,
    revision: str,
    instruction_sha256: str | None,
    mode: str,
    text: str,
    pooling: str,
    normalization: str,
    dtype: str,
) -> str:
    payload = {
        "experiment_id": experiment_id,
        "model_id": model_id,
        "revision": revision,
        "instruction_sha256": instruction_sha256 if mode == "query" else None,
        "mode": mode,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "pooling": pooling,
        "normalization": normalization,
        "dtype": dtype,
    }
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


class VectorCache:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> list[float] | None:
        path = self.directory / f"{key}.json"
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        vector = payload["vector"]
        if not isinstance(vector, list):
            return None
        return [float(x) for x in vector]

    def put(self, key: str, vector: Sequence[float], *, meta: dict) -> None:
        path = self.directory / f"{key}.json"
        path.write_text(
            json.dumps({"key": key, "meta": meta, "vector": [float(x) for x in vector]}, separators=(",", ":")),
            encoding="utf-8",
        )


def cosine_l2(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vector dimension mismatch")
    return float(sum(a * b for a, b in zip(left, right)))
