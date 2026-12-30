"""Frozen Qwen representation contract for embedding-v3."""

from tests.helpers.embeddings.semantic_decision import SD02, SD03, load_sd_module

_v3_policy = load_sd_module('sd03_linear_probe', 'policy')
QWEN_INSTRUCTION = _v3_policy.QWEN_INSTRUCTION

_v3_representation = load_sd_module('sd03_linear_probe', 'representation')
format_qwen_input = _v3_representation.format_qwen_input
representation_spec = _v3_representation.representation_spec


def test_instruct_query_format_matches_v2_instruction():
    formatted = format_qwen_input("Please send the pack.")
    assert formatted == (
        "Instruct: Represent the communicative acts the sender performs toward "
        "the recipient in this professional email.\nQuery:Please send the pack."
    )
    v2 = (SD02 / "qwen_instruction.txt").read_text(encoding="utf-8").strip()
    v3 = (SD03 / "qwen_instruction.txt").read_text(encoding="utf-8").strip()
    assert v2 == v3 == QWEN_INSTRUCTION


def test_representation_spec_is_frozen_qwen_only():
    spec = representation_spec()
    assert spec["model_id"] == "Qwen/Qwen3-Embedding-0.6B"
    assert spec["model_revision"] == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    assert spec["pooling_strategy"] == "last_token"
    assert spec["normalization_strategy"] == "l2"
    assert spec["tokenizer_padding_side"] == "left"
    assert spec["device"] == "cpu"
    assert spec["expected_dimension"] == 1024
