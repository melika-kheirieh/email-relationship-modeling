"""Amended retrieval representation: query Instruct/Query, document raw text."""

from __future__ import annotations

from typing import Any, Mapping

from .hashing import sha256_canonical, sha256_text
from .policy import (
    DEVICE,
    DOCUMENT_FORMAT_KIND,
    DOCUMENT_PROMPT,
    EXPECTED_DIMENSION,
    FORMAT_KIND,
    MAX_INPUT_LENGTH,
    MODEL_ID,
    MODEL_REVISION,
    NORMALIZATION_STRATEGY,
    POOLING_STRATEGY,
    QUERY_FORMAT_KIND,
    RETRIEVAL_INSTRUCTION,
    RETRIEVAL_INSTRUCTION_SHA256,
    ROLE_DOCUMENT,
    ROLE_QUERY,
    TOKENIZER_PADDING_SIDE,
    TOKENIZER_REVISION,
    TRUNCATION_POLICY,
    VECTOR_DTYPE,
    load_instruction,
)


def retrieval_instruction() -> str:
    return load_instruction()


def format_query_input(text: str, instruction: str | None = None) -> str:
    task = instruction if instruction is not None else RETRIEVAL_INSTRUCTION
    if text.startswith("Instruct:"):
        raise ValueError("Qwen query input already contains the Instruct prefix")
    return f"Instruct: {task}\nQuery:{text}"


def format_document_input(text: str) -> str:
    """Canonical document side: raw text, no Instruct/Query prefix."""
    return text


def format_qwen_input(text: str, instruction: str | None = None, role: str = ROLE_QUERY) -> str:
    if role == ROLE_QUERY:
        return format_query_input(text, instruction)
    if role == ROLE_DOCUMENT:
        return format_document_input(text)
    raise ValueError(f"unsupported representation role {role}")


def representation_spec() -> dict[str, Any]:
    instruction = load_instruction()
    if instruction != RETRIEVAL_INSTRUCTION:
        raise ValueError("instruction mismatch")
    digest = sha256_text(instruction)
    if digest != RETRIEVAL_INSTRUCTION_SHA256:
        raise ValueError("instruction SHA-256 mismatch")
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "format_kind": FORMAT_KIND,
        "query_format_kind": QUERY_FORMAT_KIND,
        "document_format_kind": DOCUMENT_FORMAT_KIND,
        "instruction": instruction,
        "instruction_sha256": digest,
        "document_instruction": None,
        "document_prompt": DOCUMENT_PROMPT,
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
        "trust_remote_code": False,
        "query_and_corpus_share_contract": False,
        "asymmetric_retrieval": True,
    }


def _require_role(role: str) -> str:
    if role not in {ROLE_QUERY, ROLE_DOCUMENT}:
        raise ValueError(f"cache role must be query or document, not {role}")
    return role


def cache_key_payload(text: str, role: str, spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    resolved = dict(spec) if spec is not None else representation_spec()
    role = _require_role(role)
    if role == ROLE_QUERY:
        instruction_sha = resolved["instruction_sha256"]
        prompt = resolved["instruction"]
    else:
        instruction_sha = None
        prompt = DOCUMENT_PROMPT
    return {
        "role": role,
        "model_id": resolved["model_id"],
        "model_revision": resolved["model_revision"],
        "tokenizer_revision": resolved["tokenizer_revision"],
        "instruction_sha256": instruction_sha,
        "prompt": prompt,
        "pooling_strategy": resolved["pooling_strategy"],
        "normalization_strategy": resolved["normalization_strategy"],
        "max_input_length": resolved["max_input_length"],
        "truncation_policy": resolved["truncation_policy"],
        "text_sha256": sha256_text(text),
    }


def cache_key_for_text(text: str, role: str, spec: Mapping[str, Any] | None = None) -> str:
    return sha256_canonical(cache_key_payload(text, role, spec))


def legacy_symmetric_cache_key_payload(text: str, spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Pre-amendment key: both sides used the query instruction. Query reuse only."""
    resolved = dict(spec) if spec is not None else representation_spec()
    return {
        "model_id": resolved["model_id"],
        "model_revision": resolved["model_revision"],
        "tokenizer_revision": resolved["tokenizer_revision"],
        "instruction_sha256": resolved["instruction_sha256"],
        "pooling_strategy": resolved["pooling_strategy"],
        "normalization_strategy": resolved["normalization_strategy"],
        "max_input_length": resolved["max_input_length"],
        "truncation_policy": resolved["truncation_policy"],
        "text_sha256": sha256_text(text),
    }
