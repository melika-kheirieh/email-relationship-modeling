"""Frozen Qwen encoder CONTRACT. Importing this module never loads a model.

Transformers/torch are imported only inside an authorized load path via
importlib, so ordinary tests and module import cannot instantiate Qwen.
Checkpoint 2 does not set GIH_MODEL_EXECUTION_AUTHORIZED and must not
call the authorized load path.
"""

from __future__ import annotations

import hashlib
import importlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from .context_ranking import rank_by_scores
from .models import RecordEnvelope, reject_evaluation_kwargs

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
TOKENIZER_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
INSTRUCTION = (
    "Represent this professional knowledge record for identifying another record "
    "that describes the same underlying event, decision, commitment, or fact."
)
INSTRUCTION_SHA256 = "64c6fa496e3a8af60fb63cd3f5488cc8df96fc61308b3ad04ac6a8493fd8d051"
QUERY_FORMAT = "Instruct: {instruction}\nQuery:{text}"
DOCUMENT_FORMAT = "raw_text_no_prefix"
DEVICE = "cpu"
PADDING_SIDE = "left"
POOLING = "last_token"
NORMALIZATION = "l2"
MAX_INPUT_LENGTH = 8192
EXPECTED_DIMENSION = 1024
VECTOR_DTYPE = "float32"
TRUST_REMOTE_CODE = False
CACHE_NAMESPACE = "graph_identity_verified_retrieval_v1"
AUTHORIZATION_ENV = "GIH_MODEL_EXECUTION_AUTHORIZED"


class ModelExecutionNotAuthorized(RuntimeError):
    """Instantiating or running Qwen is forbidden unless later authorized."""


class ModelDownloadForbidden(RuntimeError):
    """Pinned snapshot missing. This adapter never downloads weights."""


def instruction_sha256() -> str:
    return hashlib.sha256(INSTRUCTION.encode("utf-8")).hexdigest()


def format_query(text: str) -> str:
    if text.startswith("Instruct:"):
        raise ValueError("Qwen query input already contains the Instruct prefix")
    return QUERY_FORMAT.format(instruction=INSTRUCTION, text=text)


def format_document(text: str) -> str:
    if text.startswith("Instruct:"):
        raise ValueError("document representation must not receive the query Instruct prefix")
    return text


def canonical_hf_home() -> Path:
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))


def pinned_snapshot_path() -> Path:
    return (
        canonical_hf_home()
        / "hub"
        / "models--Qwen--Qwen3-Embedding-0.6B"
        / "snapshots"
        / MODEL_REVISION
    )


def pinned_snapshot_exists() -> bool:
    path = pinned_snapshot_path()
    return path.is_dir() and any(path.iterdir())


def model_execution_authorized() -> bool:
    return os.environ.get(AUTHORIZATION_ENV) == "1"


def representation_spec() -> dict[str, object]:
    digest = instruction_sha256()
    if digest != INSTRUCTION_SHA256:
        raise ValueError("instruction SHA-256 mismatch")
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "instruction": INSTRUCTION,
        "instruction_sha256": digest,
        "query_format": QUERY_FORMAT,
        "document_format": DOCUMENT_FORMAT,
        "pooling_strategy": POOLING,
        "normalization_strategy": NORMALIZATION,
        "tokenizer_padding_side": PADDING_SIDE,
        "expected_dimension": EXPECTED_DIMENSION,
        "max_input_length": MAX_INPUT_LENGTH,
        "overlength_policy": "reject",
        "device": DEVICE,
        "vector_dtype": VECTOR_DTYPE,
        "cache_namespace": CACHE_NAMESPACE,
        "trust_remote_code": TRUST_REMOTE_CODE,
        "canonical_hf_home": str(canonical_hf_home()),
        "pinned_snapshot_path": str(pinned_snapshot_path()),
    }


def _apply_offline_env() -> None:
    home = str(canonical_hf_home())
    os.environ["HF_HOME"] = home
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def _require_pinned_snapshot() -> Path:
    path = pinned_snapshot_path()
    if not pinned_snapshot_exists():
        raise ModelDownloadForbidden(
            "STOP: pinned Qwen/Qwen3-Embedding-0.6B revision "
            f"{MODEL_REVISION} is not available locally under {canonical_hf_home()}. "
            "Refusing to download."
        )
    return path


def _last_token_pool(torch, last_hidden_states, attention_mask):
    left_padding = bool(attention_mask[:, -1].sum().item() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


class SemanticEncoder:
    """Lazy adapter. Import never loads Qwen. encode() loads only when authorized."""

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._torch = None
        self.loaded = False

    def _load(self) -> None:
        if not model_execution_authorized():
            raise ModelExecutionNotAuthorized(
                "Qwen execution is not authorized; no model load, download, or "
                "inference is permitted without GIH_MODEL_EXECUTION_AUTHORIZED=1"
            )
        if self.loaded:
            return
        _apply_offline_env()
        _require_pinned_snapshot()
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        auto_tokenizer = transformers.AutoTokenizer
        auto_model = transformers.AutoModel
        tokenizer = auto_tokenizer.from_pretrained(
            MODEL_ID,
            revision=TOKENIZER_REVISION,
            use_fast=True,
            padding_side=PADDING_SIDE,
            local_files_only=True,
            trust_remote_code=TRUST_REMOTE_CODE,
        )
        if getattr(tokenizer, "padding_side", None) != PADDING_SIDE:
            tokenizer.padding_side = PADDING_SIDE
        model = auto_model.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            local_files_only=True,
            trust_remote_code=TRUST_REMOTE_CODE,
        )
        model.to(torch.device(DEVICE))
        model.eval()
        hidden = int(getattr(model.config, "hidden_size"))
        if hidden != EXPECTED_DIMENSION:
            raise ValueError(f"Qwen hidden_size {hidden} != {EXPECTED_DIMENSION}")
        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self.loaded = True

    def _token_count(self, formatted: str) -> int:
        encoded = self._tokenizer(
            formatted,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return len(encoded["input_ids"])

    def _encode_formatted(self, formatted: str) -> list[float]:
        self._load()
        count = self._token_count(formatted)
        if count > MAX_INPUT_LENGTH:
            raise ValueError(
                f"token_count {count} exceeds max_input_length {MAX_INPUT_LENGTH}"
            )
        batch = self._tokenizer(
            [formatted],
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        torch = self._torch
        batch = {key: value.to(torch.device(DEVICE)) for key, value in batch.items()}
        with torch.inference_mode():
            outputs = self._model(**batch)
            embeddings = _last_token_pool(torch, outputs.last_hidden_state, batch["attention_mask"])
            embeddings = embeddings.to(torch.float32)
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        vector = embeddings.detach().cpu().tolist()[0]
        if len(vector) != EXPECTED_DIMENSION:
            raise ValueError(f"encoded dimension {len(vector)} != {EXPECTED_DIMENSION}")
        return [float(x) for x in vector]

    def encode_query(self, text: str) -> list[float]:
        return self._encode_formatted(format_query(text))

    def encode_document(self, text: str) -> list[float]:
        return self._encode_formatted(format_document(text))


class FakeScoreRanker:
    """Injected scores for tests. Never calls Qwen."""

    def __init__(self, scores: Mapping[str, float]) -> None:
        self.scores = dict(scores)

    def rank(
        self,
        query: RecordEnvelope,
        pool: Sequence[RecordEnvelope],
        *,
        use_graph_ties: bool = False,
        **kwargs: object,
    ) -> list[str]:
        reject_evaluation_kwargs(kwargs)
        return rank_by_scores(query, pool, self.scores, use_graph_ties=use_graph_ties)
