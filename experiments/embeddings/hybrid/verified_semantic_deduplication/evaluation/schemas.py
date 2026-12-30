"""Frozen representation and metric constants. Evaluation-only; not src/."""

from __future__ import annotations

from pathlib import Path

EVALUATION_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = EVALUATION_DIR.parent
REPO_ROOT = EXPERIMENT_DIR.parents[3]

PROTOCOL_SHA256 = "627b02c4791b9b33a6681d37b18eac3b71ff31fa90d320b4b39c865f0bce5135"
IMPLEMENTATION_MANIFEST_SHA256 = (
    "4f724909219ce3f26e6846fdb95272a74a111d60b413f6749df2b65800967a68"
)
BENCHMARK_MANIFEST_SHA256 = (
    "4db997bba4bb461752294fb0436eaa8e014ac8f154df62a2d797c0a345ffee24"
)
DEVELOPMENT_RUNTIME_SHA256 = (
    "76bbbfdf58272b2405bf945ba60b07c837e8dad7b22057deabb6f52b890bd481"
)
DEVELOPMENT_GOLD_SHA256 = "510c2eb9367f647e41e8270a5ffc215eb90342cad406255692603d33b6b86238"
FINAL_RUNTIME_SHA256 = "973f3840ed80bfbe7ed691b15dd0a74cdb815e3762f78bf29436f456a94cd93a"
FINAL_GOLD_SHA256 = "8dec76ece7695d3ac713dd4a1283b39cf2e33eaedc378a488669fc9ef0bf7f18"
EXPECTED_HEAD = "71ceed08f3ebf5b36872149c75a0ff170f8c2720"

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
TOKENIZER_REVISION = MODEL_REVISION
INSTRUCTION = (
    "Represent this professional knowledge record for identifying another "
    "record that describes the same underlying event, decision, commitment, or fact."
)
INSTRUCTION_SHA256 = "64c6fa496e3a8af60fb63cd3f5488cc8df96fc61308b3ad04ac6a8493fd8d051"
CACHE_NAMESPACE = "verified_semantic_deduplication_v1"
ROLE_QUERY = "query"
ROLE_DOCUMENT = "document"
DEVICE = "cpu"
TOKENIZER_PADDING_SIDE = "left"
POOLING_STRATEGY = "last_token"
NORMALIZATION_STRATEGY = "l2"
MAX_INPUT_LENGTH = 8192
TRUNCATION_POLICY = "reject_overlength"
EXPECTED_DIMENSION = 1024
VECTOR_DTYPE = "float32"
INSPECTION_K = 5
EXPECTED_POOL_SIZE = 8
N_DEVELOPMENT_FAMILIES = 22
N_MATCH = 12
N_NOMATCH = 10

EASY_MATCH_CATEGORIES = frozenset({"lexical_duplicate", "explicit_event_id_duplicate"})
HARD_SEMANTIC_CATEGORIES = frozenset(
    {
        "paraphrase_duplicate",
        "vocabulary_shift_duplicate",
        "cross_structure_duplicate",
        "detail_asymmetry_duplicate",
        "temporal_reexpression_duplicate",
        "sparse_semantic_duplicate",
    }
)
HARD_CONFLICT_CATEGORIES = frozenset(
    {
        "deadline_conflict",
        "amount_conflict",
        "percentage_conflict",
        "quantity_conflict",
        "version_conflict",
        "repeated_instance_conflict",
        "validity_conflict",
        "strong_identifier_conflict",
    }
)

SMOKE_TEXT = (
    "Kite-shaped ceramic kiln log 8821 for the indigo millstone contract."
)
