"""Optional transformer-backed embedding runtime for the A3 experiment."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata as metadata
from typing import Any, Iterable

try:  # pragma: no cover - exercised both as package and script import paths
    from .embedding_core import EmbeddingConfig, prefix_once
except ImportError:  # pragma: no cover
    from embedding_core import EmbeddingConfig, prefix_once


@dataclass(frozen=True)
class RuntimeMetadata:
    torch_version: str
    transformers_version: str
    sentence_transformers_version: str | None
    python_version: str
    device: str
    backend: str


@dataclass(frozen=True)
class TokenizedItem:
    example_id: str
    text: str
    prefixed_text: str
    token_count: int
    supported: bool
    unsupported_reason: str | None = None


@dataclass(frozen=True)
class EncodedItem:
    example_id: str
    text: str
    vector: list[float] | None
    token_count: int
    supported: bool
    unsupported_reason: str | None = None


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def runtime_metadata(device: str, backend: str) -> RuntimeMetadata:
    import sys

    return RuntimeMetadata(
        torch_version=_pkg_version("torch") or "missing",
        transformers_version=_pkg_version("transformers") or "missing",
        sentence_transformers_version=_pkg_version("sentence-transformers"),
        python_version=sys.version.split()[0],
        device=device,
        backend=backend,
    )


def _load_optional_runtime():
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:  # pragma: no cover - exercised in smoke path only
        raise RuntimeError(
            "transformers runtime is not installed; install experiments/embedding/v1/requirements.txt"
        ) from exc
    return torch, AutoModel, AutoTokenizer


def _mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts


def _normalize_embeddings(torch, embeddings, strategy: str):
    if strategy == "none":
        return embeddings
    if strategy == "l2":
        return torch.nn.functional.normalize(embeddings, p=2, dim=1)
    raise ValueError(f"unsupported normalization strategy: {strategy}")


class FrozenE5Backend:
    """Thin transformer's AutoModel/AutoTokenizer wrapper."""

    def __init__(
        self,
        config: EmbeddingConfig,
        *,
        torch_module,
        tokenizer,
        model,
    ) -> None:
        self.config = config
        self.torch = torch_module
        self.tokenizer = tokenizer
        self.model = model
        self.device = str(config.device)
        self.model_dimensionality = int(getattr(model.config, "hidden_size"))

    @classmethod
    def load(cls, config: EmbeddingConfig) -> "FrozenE5Backend":
        torch, AutoModel, AutoTokenizer = _load_optional_runtime()
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id,
            revision=config.tokenizer_revision,
            use_fast=True,
        )
        model = AutoModel.from_pretrained(
            config.model_id,
            revision=config.model_revision,
        )
        model.to(torch.device(config.device))
        model.eval()
        return cls(config, torch_module=torch, tokenizer=tokenizer, model=model)

    @property
    def max_input_length(self) -> int:
        return self.config.max_input_length

    def prefix_text(self, text: str) -> str:
        return prefix_once(text, self.config.prefix)

    def token_count(self, text: str) -> int:
        prefixed = self.prefix_text(text)
        encoded = self.tokenizer(
            prefixed,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return len(encoded["input_ids"])

    def tokenized_item(self, example_id: str, text: str) -> TokenizedItem:
        prefixed = self.prefix_text(text)
        token_count = self.token_count(text)
        if token_count > self.max_input_length:
            return TokenizedItem(
                example_id=example_id,
                text=text,
                prefixed_text=prefixed,
                token_count=token_count,
                supported=False,
                unsupported_reason=(
                    f"token_count {token_count} exceeds configured max_input_length {self.max_input_length}"
                ),
            )
        return TokenizedItem(
            example_id=example_id,
            text=text,
            prefixed_text=prefixed,
            token_count=token_count,
            supported=True,
        )

    def encode_supported_batch(self, items: list[TokenizedItem]) -> list[list[float]]:
        if not items:
            return []
        texts = [item.prefixed_text for item in items]
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        batch = {key: value.to(self.torch.device(self.device)) for key, value in batch.items()}
        with self.torch.inference_mode():
            outputs = self.model(**batch)
            embeddings = _mean_pool(outputs.last_hidden_state, batch["attention_mask"])
            embeddings = _normalize_embeddings(self.torch, embeddings, self.config.normalization_strategy)
        return embeddings.detach().cpu().tolist()

    def encode_items(self, rows: Iterable[dict[str, Any]]) -> list[EncodedItem]:
        tokenized: list[TokenizedItem] = []
        for row in rows:
            tokenized.append(self.tokenized_item(row["example_id"], row[self.config.text_field]))

        supported = [item for item in tokenized if item.supported]
        vectors = self.encode_supported_batch(supported)
        vector_iter = iter(vectors)
        results: list[EncodedItem] = []
        for item in tokenized:
            vector = next(vector_iter) if item.supported else None
            results.append(
                EncodedItem(
                    example_id=item.example_id,
                    text=item.text,
                    vector=vector,
                    token_count=item.token_count,
                    supported=item.supported,
                    unsupported_reason=item.unsupported_reason,
                )
            )
        return results
