"""Offline pinned Qwen encoder. Loaded lazily only after a cache miss."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .policy import (
    DEVICE,
    EXPECTED_DIMENSION,
    MAX_INPUT_LENGTH,
    MODEL_ID,
    MODEL_REVISION,
    ROLE_DOCUMENT,
    ROLE_QUERY,
    TOKENIZER_PADDING_SIDE,
    TOKENIZER_REVISION,
    TRUNCATION_POLICY,
)
from .representation import format_qwen_input, dedup_instruction


def huggingface_home() -> Path:
    override = os.environ.get("HF_HOME")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "huggingface"


def pinned_qwen_snapshot() -> Path:
    snap = (
        huggingface_home()
        / "hub"
        / "models--Qwen--Qwen3-Embedding-0.6B"
        / "snapshots"
        / MODEL_REVISION
    )
    if not snap.is_dir() or not any(snap.iterdir()):
        raise RuntimeError(
            "STOP: pinned Qwen/Qwen3-Embedding-0.6B revision "
            f"{MODEL_REVISION} is not available locally under {huggingface_home()}. "
            "Refusing to download."
        )
    forbidden = Path(".hf-cache-docker-smoke")
    if forbidden.exists() and huggingface_home().resolve() == forbidden.resolve():
        raise RuntimeError("refusing .hf-cache-docker-smoke")
    return snap


def apply_offline_env() -> dict[str, str]:
    home = str(huggingface_home())
    env = {
        "HF_HOME": home,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    for key, value in env.items():
        os.environ[key] = value
    return env


def _last_token_pool_safe(torch, last_hidden_states, attention_mask):
    left_padding = bool(attention_mask[:, -1].sum().item() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


@dataclass
class FrozenQwenBackend:
    torch: Any
    tokenizer: Any
    model: Any
    device: str = DEVICE

    @classmethod
    def load(cls) -> "FrozenQwenBackend":
        apply_offline_env()
        pinned_qwen_snapshot()
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "transformers runtime is not installed; install "
                "experiments/embeddings/candidate_generation/semantic_deduplication/requirements.txt"
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            revision=TOKENIZER_REVISION,
            use_fast=True,
            padding_side=TOKENIZER_PADDING_SIDE,
            local_files_only=True,
            trust_remote_code=False,
        )
        if getattr(tokenizer, "padding_side", None) != TOKENIZER_PADDING_SIDE:
            tokenizer.padding_side = TOKENIZER_PADDING_SIDE
        model = AutoModel.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            local_files_only=True,
            trust_remote_code=False,
        )
        model.to(torch.device(DEVICE))
        model.eval()
        hidden = int(getattr(model.config, "hidden_size"))
        if hidden != EXPECTED_DIMENSION:
            raise ValueError(f"Qwen hidden_size {hidden} != {EXPECTED_DIMENSION}")
        return cls(torch=torch, tokenizer=tokenizer, model=model, device=DEVICE)

    def token_count(self, formatted: str) -> int:
        encoded = self.tokenizer(
            formatted,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return len(encoded["input_ids"])

    def encode_texts(self, texts: list[str], *, role: str = ROLE_QUERY) -> list[dict[str, Any]]:
        if role not in {ROLE_QUERY, ROLE_DOCUMENT}:
            raise ValueError(f"unsupported encode role {role}")
        instruction = dedup_instruction() if role == ROLE_QUERY else None
        items = []
        pending = []
        for text in texts:
            formatted = format_qwen_input(text, instruction, role=role)
            if role == ROLE_DOCUMENT and formatted.startswith("Instruct:"):
                raise ValueError("document representation must not receive the query Instruct prefix")
            count = self.token_count(formatted)
            supported = count <= MAX_INPUT_LENGTH
            if not supported and TRUNCATION_POLICY == "reject_overlength":
                items.append(
                    {
                        "text": text,
                        "formatted_text": formatted,
                        "token_count": count,
                        "supported": False,
                        "truncated": False,
                        "vector": None,
                        "unsupported_reason": (
                            f"token_count {count} exceeds max_input_length {MAX_INPUT_LENGTH}"
                        ),
                    }
                )
                continue
            item = {
                "text": text,
                "formatted_text": formatted,
                "token_count": count,
                "supported": True,
                "truncated": False,
                "vector": None,
                "unsupported_reason": None,
            }
            items.append(item)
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
                embeddings = _last_token_pool_safe(
                    self.torch, outputs.last_hidden_state, batch["attention_mask"]
                )
                embeddings = self.torch.nn.functional.normalize(embeddings, p=2, dim=1)
            vectors = embeddings.detach().cpu().tolist()
            for item, vector in zip(pending, vectors, strict=True):
                item["vector"] = vector
        return items


ModelLoader = Callable[[], FrozenQwenBackend]


def default_model_loader() -> FrozenQwenBackend:
    return FrozenQwenBackend.load()
