"""Frozen Qwen3-Embedding-0.6B representation for embedding-v3.

Copied as a v3-owned contract so v2 remains immutable. Do not prompt-engineer.
"""

from __future__ import annotations

from typing import Mapping

try:  # pragma: no cover
    from .policy import (
        EXPECTED_DIMENSION,
        FORMAT_KIND,
        MAX_INPUT_LENGTH,
        MODEL_ID,
        MODEL_REVISION,
        NORMALIZATION_STRATEGY,
        POOLING_STRATEGY,
        QWEN_INSTRUCTION,
        TOKENIZER_PADDING_SIDE,
        TOKENIZER_REVISION,
    )
except ImportError:  # pragma: no cover
    from policy import (
        EXPECTED_DIMENSION,
        FORMAT_KIND,
        MAX_INPUT_LENGTH,
        MODEL_ID,
        MODEL_REVISION,
        NORMALIZATION_STRATEGY,
        POOLING_STRATEGY,
        QWEN_INSTRUCTION,
        TOKENIZER_PADDING_SIDE,
        TOKENIZER_REVISION,
    )


def qwen_instruction() -> str:
    return QWEN_INSTRUCTION


def format_qwen_input(text: str, instruction: str | None = None) -> str:
    task = instruction if instruction is not None else QWEN_INSTRUCTION
    if text.startswith("Instruct:"):
        raise ValueError("Qwen input already contains the Instruct prefix")
    return f"Instruct: {task}\nQuery:{text}"


def representation_spec() -> dict[str, object]:
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "format_kind": FORMAT_KIND,
        "instruction": QWEN_INSTRUCTION,
        "pooling_strategy": POOLING_STRATEGY,
        "normalization_strategy": NORMALIZATION_STRATEGY,
        "tokenizer_padding_side": TOKENIZER_PADDING_SIDE,
        "expected_dimension": EXPECTED_DIMENSION,
        "max_input_length": MAX_INPUT_LENGTH,
        "device": "cpu",
    }


def assert_historical_vector_matches_spec(row: Mapping[str, object]) -> None:
    spec = representation_spec()
    for key in (
        "model_id",
        "model_revision",
        "tokenizer_revision",
        "pooling_strategy",
        "normalization_strategy",
    ):
        if row.get(key) != spec[key]:
            raise ValueError(f"historical vector {key} {row.get(key)} != frozen {spec[key]}")
    if int(row.get("embedding_dimensionality") or 0) != EXPECTED_DIMENSION:
        raise ValueError("historical vector dimensionality does not match Qwen 0.6B")
    formatted = format_qwen_input(str(row["text"]))
    if row.get("formatted_text") not in {None, formatted}:
        raise ValueError("historical formatted_text does not match frozen Instruct/Query format")
