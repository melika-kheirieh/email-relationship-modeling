"""Asymmetric Qwen encoder for Hybrid VSD development scoring.

Implements the frozen protocol representation contract. Does not import
or modify prior experiment packages. Different instruction / cache
namespace from other Qwen tracks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hashing import canonical_json, sha256_canonical, sha256_text
from schemas import (
    CACHE_NAMESPACE,
    DEVICE,
    EXPECTED_DIMENSION,
    INSTRUCTION,
    INSTRUCTION_SHA256,
    MAX_INPUT_LENGTH,
    MODEL_ID,
    MODEL_REVISION,
    NORMALIZATION_STRATEGY,
    POOLING_STRATEGY,
    ROLE_DOCUMENT,
    ROLE_QUERY,
    TOKENIZER_PADDING_SIDE,
    TOKENIZER_REVISION,
    TRUNCATION_POLICY,
    VECTOR_DTYPE,
)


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


def format_query_input(text: str, instruction: str | None = None) -> str:
    task = instruction if instruction is not None else INSTRUCTION
    if text.startswith("Instruct:"):
        raise ValueError("Qwen query input already contains the Instruct prefix")
    return f"Instruct: {task}\nQuery:{text}"


def format_document_input(text: str) -> str:
    return text


def format_qwen_input(text: str, *, role: str) -> str:
    if role == ROLE_QUERY:
        return format_query_input(text)
    if role == ROLE_DOCUMENT:
        formatted = format_document_input(text)
        if formatted.startswith("Instruct:"):
            raise ValueError("document representation must not receive the query Instruct prefix")
        return formatted
    raise ValueError(f"unsupported representation role {role}")


def representation_spec() -> dict[str, Any]:
    digest = sha256_text(INSTRUCTION)
    if digest != INSTRUCTION_SHA256:
        raise ValueError("instruction SHA-256 mismatch")
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "instruction": INSTRUCTION,
        "instruction_sha256": digest,
        "query_format": "Instruct: {instruction}\\nQuery:{text}",
        "document_format": "raw_text_no_prefix",
        "pooling_strategy": POOLING_STRATEGY,
        "normalization_strategy": NORMALIZATION_STRATEGY,
        "tokenizer_padding_side": TOKENIZER_PADDING_SIDE,
        "expected_dimension": EXPECTED_DIMENSION,
        "max_input_length": MAX_INPUT_LENGTH,
        "truncation_policy": TRUNCATION_POLICY,
        "device": DEVICE,
        "vector_dtype": VECTOR_DTYPE,
        "cache_namespace": CACHE_NAMESPACE,
        "trust_remote_code": False,
    }


def cache_key_payload(text: str, role: str) -> dict[str, Any]:
    if role not in {ROLE_QUERY, ROLE_DOCUMENT}:
        raise ValueError(f"cache role must be query or document, not {role}")
    spec = representation_spec()
    return {
        "namespace": CACHE_NAMESPACE,
        "role": role,
        "model_id": spec["model_id"],
        "model_revision": spec["model_revision"],
        "tokenizer_revision": spec["tokenizer_revision"],
        "instruction_sha256": spec["instruction_sha256"] if role == ROLE_QUERY else None,
        "pooling_strategy": spec["pooling_strategy"],
        "normalization_strategy": spec["normalization_strategy"],
        "max_input_length": spec["max_input_length"],
        "truncation_policy": spec["truncation_policy"],
        "text_sha256": sha256_text(text),
    }


def cache_key_for_text(text: str, role: str) -> str:
    return sha256_canonical(cache_key_payload(text, role))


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
        import torch
        from transformers import AutoModel, AutoTokenizer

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

    def encode_texts(self, texts: list[str], *, role: str) -> list[dict[str, Any]]:
        if role not in {ROLE_QUERY, ROLE_DOCUMENT}:
            raise ValueError(f"unsupported encode role {role}")
        items: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        for text in texts:
            formatted = format_qwen_input(text, role=role)
            count = self.token_count(formatted)
            if count > MAX_INPUT_LENGTH:
                raise ValueError(
                    f"token_count {count} exceeds max_input_length {MAX_INPUT_LENGTH}"
                )
            item = {
                "text": text,
                "formatted_text": formatted,
                "token_count": count,
                "vector": None,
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
                embeddings = embeddings.to(self.torch.float32)
                embeddings = self.torch.nn.functional.normalize(embeddings, p=2, dim=1)
            vectors = embeddings.detach().cpu().tolist()
            for item, vector in zip(pending, vectors, strict=True):
                item["vector"] = [float(x) for x in vector]
        return items


class VectorCache:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else Path(__file__).resolve().parent / "vector_cache"

    def path_for_key(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.path_for_key(key)
        if not path.is_file():
            return None
        import json

        return json.loads(path.read_text(encoding="utf-8"))

    def store(self, key: str, payload: dict[str, Any]) -> Path:
        path = self.path_for_key(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(canonical_json(payload) + "\n", encoding="utf-8")
        return path

    def lookup(self, text: str, role: str) -> dict[str, Any] | None:
        key = cache_key_for_text(text, role)
        payload = self.get(key)
        if payload is None:
            return None
        if payload.get("namespace") != CACHE_NAMESPACE:
            return None
        if payload.get("role") != role:
            return None
        if payload.get("model_id") != MODEL_ID:
            return None
        if payload.get("model_revision") != MODEL_REVISION:
            return None
        if role == ROLE_QUERY and payload.get("instruction_sha256") != INSTRUCTION_SHA256:
            return None
        return payload

    def store_vector(self, text: str, vector: list[float], *, role: str) -> str:
        key = cache_key_for_text(text, role)
        payload = {
            **cache_key_payload(text, role),
            "cache_key": key,
            "vector": vector,
            "dimension": len(vector),
        }
        self.store(key, payload)
        return key


@dataclass
class EncodeStats:
    query_hits: int = 0
    query_misses: int = 0
    document_hits: int = 0
    document_misses: int = 0
    model_loaded: bool = False
    model_load_seconds: float = 0.0
    encode_seconds: float = 0.0


class CachedEncoder:
    def __init__(self, cache: VectorCache, *, allow_model_load: bool = True) -> None:
        self.cache = cache
        self.allow_model_load = allow_model_load
        self.backend: FrozenQwenBackend | None = None
        self.stats = EncodeStats()

    def _ensure_backend(self) -> FrozenQwenBackend:
        if self.backend is not None:
            return self.backend
        if not self.allow_model_load:
            raise RuntimeError("vector cache incomplete; refusing to load model in replay mode")
        import time

        started = time.perf_counter()
        self.backend = FrozenQwenBackend.load()
        self.stats.model_load_seconds += time.perf_counter() - started
        self.stats.model_loaded = True
        return self.backend

    def encode(self, text: str, *, role: str) -> list[float]:
        hit = self.cache.lookup(text, role)
        if hit is not None and isinstance(hit.get("vector"), list):
            if role == ROLE_QUERY:
                self.stats.query_hits += 1
            else:
                self.stats.document_hits += 1
            return [float(x) for x in hit["vector"]]
        if role == ROLE_QUERY:
            self.stats.query_misses += 1
        else:
            self.stats.document_misses += 1
        import time

        backend = self._ensure_backend()
        started = time.perf_counter()
        item = backend.encode_texts([text], role=role)[0]
        self.stats.encode_seconds += time.perf_counter() - started
        vector = item["vector"]
        if vector is None:
            raise RuntimeError("encoder returned no vector")
        if len(vector) != EXPECTED_DIMENSION:
            raise ValueError(f"dimension {len(vector)} != {EXPECTED_DIMENSION}")
        self.cache.store_vector(text, vector, role=role)
        return vector

    def encode_many(self, texts: list[str], *, role: str) -> dict[str, list[float]]:
        unique: list[str] = []
        seen: set[str] = set()
        for text in texts:
            if text in seen:
                continue
            seen.add(text)
            unique.append(text)
        missing: list[str] = []
        out: dict[str, list[float]] = {}
        for text in unique:
            hit = self.cache.lookup(text, role)
            if hit is not None and isinstance(hit.get("vector"), list):
                if role == ROLE_QUERY:
                    self.stats.query_hits += 1
                else:
                    self.stats.document_hits += 1
                out[text] = [float(x) for x in hit["vector"]]
            else:
                if role == ROLE_QUERY:
                    self.stats.query_misses += 1
                else:
                    self.stats.document_misses += 1
                missing.append(text)
        if missing:
            import time

            backend = self._ensure_backend()
            started = time.perf_counter()
            items = backend.encode_texts(missing, role=role)
            self.stats.encode_seconds += time.perf_counter() - started
            for item in items:
                vector = item["vector"]
                if vector is None:
                    raise RuntimeError("encoder returned no vector")
                if len(vector) != EXPECTED_DIMENSION:
                    raise ValueError(f"dimension {len(vector)} != {EXPECTED_DIMENSION}")
                self.cache.store_vector(item["text"], vector, role=role)
                out[item["text"]] = vector
        return out
