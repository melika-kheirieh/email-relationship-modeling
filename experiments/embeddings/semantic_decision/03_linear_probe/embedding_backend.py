"""v3-owned frozen Qwen encoder. Copied as a contract so v2 remains immutable."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata as metadata
from typing import Any, Iterable, Mapping

try:  # pragma: no cover
    from .representation import format_qwen_input
except ImportError:  # pragma: no cover
    from representation import format_qwen_input


@dataclass(frozen=True)
class RuntimeMetadata:
    torch_version: str
    transformers_version: str
    tokenizers_version: str | None
    python_version: str
    numpy_version: str | None
    device: str
    backend: str
    cpu_architecture: str
    torch_dtype: str | None = None


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def runtime_metadata(device: str = "cpu") -> RuntimeMetadata:
    import platform
    import sys

    torch_dtype = None
    try:
        import torch

        torch_dtype = str(torch.get_default_dtype())
    except Exception:
        pass
    return RuntimeMetadata(
        torch_version=_pkg_version("torch") or "missing",
        transformers_version=_pkg_version("transformers") or "missing",
        tokenizers_version=_pkg_version("tokenizers"),
        python_version=sys.version.split()[0],
        numpy_version=_pkg_version("numpy"),
        device=device,
        backend="transformers",
        cpu_architecture=platform.machine(),
        torch_dtype=torch_dtype,
    )


def _load_optional_runtime():
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "transformers runtime is not installed; install experiments/embedding/v3/requirements.txt"
        ) from exc
    return torch, AutoModel, AutoTokenizer


def _last_token_pool_safe(torch, last_hidden_states, attention_mask):
    left_padding = bool(attention_mask[:, -1].sum().item() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


class FrozenQwenBackend:
    """transformers AutoModel wrapper for the frozen v3 Qwen representation."""

    def __init__(self, *, torch_module, tokenizer, model, device: str = "cpu") -> None:
        self.torch = torch_module
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.model_dimensionality = int(getattr(model.config, "hidden_size"))
        if self.model_dimensionality != 1024:
            raise ValueError(f"Qwen hidden_size {self.model_dimensionality} != 1024")

    @classmethod
    def load(
        cls,
        *,
        model_id: str,
        model_revision: str,
        tokenizer_revision: str,
        padding_side: str = "left",
        device: str = "cpu",
    ) -> "FrozenQwenBackend":
        torch, AutoModel, AutoTokenizer = _load_optional_runtime()
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            revision=tokenizer_revision,
            use_fast=True,
            padding_side=padding_side,
        )
        if getattr(tokenizer, "padding_side", None) != padding_side:
            tokenizer.padding_side = padding_side
        model = AutoModel.from_pretrained(model_id, revision=model_revision)
        model.to(torch.device(device))
        model.eval()
        return cls(torch_module=torch, tokenizer=tokenizer, model=model, device=device)

    @property
    def torch_dtype(self) -> str:
        try:
            return str(next(self.model.parameters()).dtype)
        except StopIteration:
            return "unknown"

    def format_text(self, text: str) -> str:
        return format_qwen_input(text)

    def token_count(self, text: str) -> int:
        encoded = self.tokenizer(
            self.format_text(text),
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return len(encoded["input_ids"])

    def encode_texts(self, texts: list[str], *, max_input_length: int = 8192) -> list[dict[str, Any]]:
        items = []
        pending = []
        for text in texts:
            formatted = self.format_text(text)
            count = self.token_count(text)
            supported = count <= max_input_length
            item = {
                "text": text,
                "formatted_text": formatted,
                "token_count": count,
                "supported": supported,
                "unsupported_reason": None
                if supported
                else f"token_count {count} exceeds max_input_length {max_input_length}",
                "truncated": False,
                "vector": None,
            }
            items.append(item)
            if supported:
                pending.append(item)
        if pending:
            batch = self.tokenizer(
                [item["formatted_text"] for item in pending],
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            batch = {key: value.to(self.torch.device(self.device)) for key, value in batch.items()}
            with self.torch.inference_mode():
                outputs = self.model(**batch)
                embeddings = _last_token_pool_safe(self.torch, outputs.last_hidden_state, batch["attention_mask"])
                embeddings = self.torch.nn.functional.normalize(embeddings, p=2, dim=1)
            vectors = embeddings.detach().cpu().tolist()
            for item, vector in zip(pending, vectors, strict=True):
                item["vector"] = vector
        return items
