"""Pure-stdlib core for the embedding-v1 experiment.

This module intentionally avoids importing torch, transformers or any other
heavy optional runtime. It contains the frozen configuration, cache/provenance
helpers, manifest loading helpers and the data-shaping logic shared by the unit
tests and the optional smoke runner.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent / "data"
FINAL_DRAFT_PATH = DATA_DIR / "final_diagnostic.jsonl"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def prefix_once(text: str, prefix: str) -> str:
    if text.startswith(prefix):
        raise ValueError("semantic input already contains the configured prefix")
    return f"{prefix}{text}"


def manifest_rows_from_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def load_role_rows(data_dir: Path = DATA_DIR, roles: Iterable[str] = ("prototype", "development")) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for role in roles:
        rows.extend(manifest_rows_from_jsonl(data_dir / f"{role}.jsonl"))
    return rows


@dataclass(frozen=True)
class EmbeddingConfig:
    """Frozen representation configuration for the E5 adapter."""

    model_id: str = "intfloat/multilingual-e5-small"
    model_revision: str = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    tokenizer_revision: str = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    prefix: str = "query: "
    pooling_strategy: str = "mean"
    normalization_strategy: str = "l2"
    max_input_length: int = 512
    preprocessing_version: str = "a2-authored-text-v1"
    device: str = "cpu"
    backend: str = "transformers"
    batch_size: int = 8
    cache_namespace: str = "embedding_shadow_v1"
    text_field: str = "text"
    vector_dtype: str = "float32"
    tokenizer_truncation_policy: str = "reject-overlength"
    sentence_transformers_version: str | None = None
    transformers_version: str | None = None
    torch_version: str | None = None
    python_version: str | None = None

    def semantic_fingerprint(self) -> str:
        """Stable hash of the full semantic configuration."""
        return sha256_text(_canonical_json(asdict(self)))

    def cache_key(self, text_sha256: str) -> str:
        return sha256_text(
            _canonical_json(
                {
                    "config": asdict(self),
                    "text_sha256": text_sha256,
                }
            )
        )

    def with_runtime_versions(
        self,
        *,
        transformers_version: str | None,
        torch_version: str | None,
        python_version: str | None,
        sentence_transformers_version: str | None = None,
    ) -> "EmbeddingConfig":
        return EmbeddingConfig(
            model_id=self.model_id,
            model_revision=self.model_revision,
            tokenizer_revision=self.tokenizer_revision,
            prefix=self.prefix,
            pooling_strategy=self.pooling_strategy,
            normalization_strategy=self.normalization_strategy,
            max_input_length=self.max_input_length,
            preprocessing_version=self.preprocessing_version,
            device=self.device,
            backend=self.backend,
            batch_size=self.batch_size,
            cache_namespace=self.cache_namespace,
            text_field=self.text_field,
            vector_dtype=self.vector_dtype,
            tokenizer_truncation_policy=self.tokenizer_truncation_policy,
            sentence_transformers_version=sentence_transformers_version,
            transformers_version=transformers_version,
            torch_version=torch_version,
            python_version=python_version,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EmbeddingProvenance:
    example_id: str
    text_sha256: str
    model_id: str
    model_revision: str
    tokenizer_revision: str
    prefix: str
    pooling_strategy: str
    normalization_strategy: str
    preprocessing_version: str
    embedding_dimensionality: int
    token_count: int
    supported: bool
    unsupported_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EncodedItem:
    example_id: str
    text: str
    text_sha256: str
    provenance: EmbeddingProvenance
    vector: list[float] | None
    cache_key: str
    supported: bool
    unsupported_reason: str | None = None
    token_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "text_sha256": self.text_sha256,
            "cache_key": self.cache_key,
            "supported": self.supported,
            "unsupported_reason": self.unsupported_reason,
            "token_count": self.token_count,
            "provenance": self.provenance.to_dict(),
            "vector": self.vector,
        }


class LocalEmbeddingCache:
    """Experiment-local cache keyed by the full semantic configuration."""

    def __init__(self, root: Path):
        self.root = root

    @classmethod
    def default(cls) -> "LocalEmbeddingCache":
        return cls(Path(__file__).resolve().parent / ".cache" / "embeddings")

    def path_for_key(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def load(self, key: str) -> dict[str, Any] | None:
        path = self.path_for_key(key)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def store(self, key: str, payload: Mapping[str, Any]) -> Path:
        path = self.path_for_key(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_canonical_json(payload) + "\n", encoding="utf-8")
        return path


def supported_roles() -> tuple[str, str]:
    return ("prototype", "development")


def select_rows_for_embedding(
    rows: Iterable[Mapping[str, Any]],
    *,
    allowed_roles: Iterable[str] = supported_roles(),
) -> list[dict[str, Any]]:
    allowed = set(allowed_roles)
    selected: list[dict[str, Any]] = []
    for row in rows:
        if row["data_role"] not in allowed:
            continue
        if row["scenario_family_id"].startswith("FD"):
            raise ValueError("final diagnostic rows must not be selected for A3 embedding")
        selected.append(dict(row))
    return selected


def manifest_summary(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    by_role: dict[str, int] = {}
    by_language: dict[str, int] = {}
    by_family: dict[str, int] = {}
    for row in rows:
        by_role[row["data_role"]] = by_role.get(row["data_role"], 0) + 1
        by_language[row["language"]] = by_language.get(row["language"], 0) + 1
        by_family[row["scenario_family_id"]] = by_family.get(row["scenario_family_id"], 0) + 1
    return {
        "rows": len(rows),
        "roles": dict(sorted(by_role.items())),
        "languages": dict(sorted(by_language.items())),
        "scenario_families": dict(sorted(by_family.items())),
        "independent_families": len(by_family),
    }


def build_provenance(
    *,
    example_id: str,
    text: str,
    config: EmbeddingConfig,
    embedding_dimensionality: int,
    token_count: int,
    supported: bool,
    unsupported_reason: str | None = None,
) -> EmbeddingProvenance:
    return EmbeddingProvenance(
        example_id=example_id,
        text_sha256=sha256_text(text),
        model_id=config.model_id,
        model_revision=config.model_revision,
        tokenizer_revision=config.tokenizer_revision,
        prefix=config.prefix,
        pooling_strategy=config.pooling_strategy,
        normalization_strategy=config.normalization_strategy,
        preprocessing_version=config.preprocessing_version,
        embedding_dimensionality=embedding_dimensionality,
        token_count=token_count,
        supported=supported,
        unsupported_reason=unsupported_reason,
    )


def build_cache_key(config: EmbeddingConfig, text: str) -> tuple[str, str]:
    text_sha = sha256_text(text)
    return text_sha, config.cache_key(text_sha)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(_canonical_json(dict(row)) + "\n")
