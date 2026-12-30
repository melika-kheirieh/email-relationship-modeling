"""Optional transformer-backed encoder for embedding-v2.

Supports E5 mean pooling with a `query: ` prefix and Qwen3 last-token pooling
with the documented Instruct/Query format. Production code never imports this.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata as metadata
from typing import Any, Iterable, Mapping

try:  # pragma: no cover
    from .embedding_core import EmbeddingConfig, format_model_input
except ImportError:  # pragma: no cover
    from embedding_core import EmbeddingConfig, format_model_input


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
    formatted_text: str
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
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "transformers runtime is not installed; install experiments/embedding/v2/requirements.txt"
        ) from exc
    return torch, AutoModel, AutoTokenizer


def _mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts


def _last_token_pool_safe(torch, last_hidden_states, attention_mask):
    left_padding = bool(attention_mask[:, -1].sum().item() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def _normalize_embeddings(torch, embeddings, strategy: str):
    if strategy == "none":
        return embeddings
    if strategy == "l2":
        return torch.nn.functional.normalize(embeddings, p=2, dim=1)
    raise ValueError(f"unsupported normalization strategy: {strategy}")


class FrozenEmbeddingBackend:
    """transformers AutoModel/AutoTokenizer wrapper for a pinned v2 candidate."""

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
        if self.model_dimensionality != config.expected_dimension:
            raise ValueError(
                f"{config.model_id} hidden_size {self.model_dimensionality} "
                f"!= expected_dimension {config.expected_dimension}"
            )

    @classmethod
    def load(cls, config: EmbeddingConfig) -> "FrozenEmbeddingBackend":
        torch, AutoModel, AutoTokenizer = _load_optional_runtime()
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id,
            revision=config.tokenizer_revision,
            use_fast=True,
            padding_side=config.tokenizer_padding_side,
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

    def format_text(self, text: str) -> str:
        spec = {
            "format_kind": self.config.format_kind,
            "prefix": self.config.prefix,
            "instruction": self.config.instruction,
        }
        return format_model_input(text, spec)

    def token_count(self, text: str) -> int:
        formatted = self.format_text(text)
        encoded = self.tokenizer(
            formatted,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return len(encoded["input_ids"])

    def tokenized_item(self, example_id: str, text: str) -> TokenizedItem:
        formatted = self.format_text(text)
        token_count = self.token_count(text)
        if token_count > self.max_input_length:
            return TokenizedItem(
                example_id=example_id,
                text=text,
                formatted_text=formatted,
                token_count=token_count,
                supported=False,
                unsupported_reason=(
                    f"token_count {token_count} exceeds configured max_input_length {self.max_input_length}"
                ),
            )
        return TokenizedItem(
            example_id=example_id,
            text=text,
            formatted_text=formatted,
            token_count=token_count,
            supported=True,
        )

    def encode_supported_batch(self, items: list[TokenizedItem]) -> list[list[float]]:
        if not items:
            return []
        texts = [item.formatted_text for item in items]
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        batch = {key: value.to(self.torch.device(self.device)) for key, value in batch.items()}
        with self.torch.inference_mode():
            outputs = self.model(**batch)
            hidden = outputs.last_hidden_state
            if self.config.pooling_strategy == "mean":
                embeddings = _mean_pool(hidden, batch["attention_mask"])
            elif self.config.pooling_strategy == "last_token":
                embeddings = _last_token_pool_safe(self.torch, hidden, batch["attention_mask"])
            else:
                raise ValueError(f"unsupported pooling_strategy: {self.config.pooling_strategy}")
            embeddings = _normalize_embeddings(
                self.torch, embeddings, self.config.normalization_strategy
            )
        return embeddings.detach().cpu().tolist()

    def encode_items(self, rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
        results = []
        for row in rows:
            item = self.tokenized_item(row["example_id"], row[self.config.text_field])
            vector = None
            if item.supported:
                vector = self.encode_supported_batch([item])[0]
            results.append(
                {
                    "example_id": item.example_id,
                    "text": item.text,
                    "formatted_text": item.formatted_text,
                    "vector": vector,
                    "token_count": item.token_count,
                    "supported": item.supported,
                    "unsupported_reason": item.unsupported_reason,
                }
            )
        return results
