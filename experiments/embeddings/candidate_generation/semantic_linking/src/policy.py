"""Frozen Context-Constrained Semantic Linking v1 protocol.

Authored BEFORE any BM25 or embedding development scoring.
Standard library only. Do not import production or semantic-decision code.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[3]
DATA_DIR = HERE / "data"
SRC_DIR = HERE / "src"
RUNS_DIR = HERE / "runs"
CACHE_DIR = HERE / ".cache" / "vectors"
INSTRUCTION_PATH = HERE / "qwen_instruction.txt"
CONFIG_PATH = HERE / "config.json"
FREEZE_MANIFEST_PATH = HERE / "freeze_manifest.json"
DEVELOPMENT_RESULTS_PATH = HERE / "development_results.json"
POOL_RULE_PATH = HERE / "data" / "pool_construction_rule.json"

EXPERIMENT_ID = "semantic_linking_v1"
SOURCE_MAIN_SHA = "4ed06ae437967d4e1f52af2ea97f9fe00b2302d1"
CACHE_NAMESPACE = "semantic_linking_v1"
PROTOCOL_STATUS = "FROZEN_BEFORE_DEVELOPMENT_SCORING"
DEVELOPMENT_STATUS = "READY_FOR_DEVELOPMENT_SCORING"
FINAL_STATUS = "SEALED_UNOPENED"
FINAL_EVALUATION_AUTHORISED = False
PRODUCTION_INTEGRATION_AUTHORISED = False

EXPECTED_DATASET_HASHES: dict[str, str] = {
    "events": "037535c4357dbe9f53fba3524c0d98362ac35360889c8ce2d6f8e4068be9759b",
    "development": "dd38e036f3629e79b96752e6cade6b74c6c31338c7bd58fad8b9a24c66d43099",
    "final": "cdec5da9fc9fe30035edffd698de8b4dfced3e6b6633e14dd67a9f373aba8650",
    "relevance": "35e7f2924d68cd74375f15d697f570b70aa217a63bb6772d1083330529aba269",
    "candidate_pools": "2eb0eae7e4a66b2396e80e8bd2a2f8d858738a67cb6420d3b75d6efe449c9018",
    "families": "9f4c74b72e7978683dc531a1ff5ba8d9e0dae7766125e8bdacd9713c4935a61c",
}

SCIENTIFIC_QUESTION = (
    "After deterministic context constraints have already reduced historical "
    "email knowledge to a small set of plausible prior events, can a frozen "
    "embedding representation rank the truly referenced event materially "
    "better than a lexical baseline?"
)

ARCHITECTURE = (
    "current email/reference -> deterministic context constraints -> "
    "small plausible historical-event candidate pool -> semantic ranking -> "
    "evidence / attribute verification -> trusted link or abstention"
)

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
TOKENIZER_REVISION = MODEL_REVISION
FORMAT_KIND = "qwen_asymmetric_query_instruct_document_raw"
QUERY_FORMAT_KIND = "qwen_instruct_query"
DOCUMENT_FORMAT_KIND = "raw_text"
DOCUMENT_PROMPT = "NONE"
ROLE_QUERY = "query"
ROLE_DOCUMENT = "document"
POOLING_STRATEGY = "last_token"
NORMALIZATION_STRATEGY = "l2"
TOKENIZER_PADDING_SIDE = "left"
EXPECTED_DIMENSION = 1024
MAX_INPUT_LENGTH = 8192
TRUNCATION_POLICY = "reject_overlength"
DEVICE = "cpu"
TRUST_REMOTE_CODE = False
VECTOR_DTYPE = "float32"

LINKING_INSTRUCTION = (
    "Represent this professional email reference for identifying the prior "
    "event, decision, or commitment it refers to."
)
LINKING_INSTRUCTION_SHA256 = (
    "65073ff00f069332997c9b676e24b9623e9c4605f761a662274f8c820da7d2fb"
)

FORBIDDEN_ACT_INSTRUCTION = (
    "Represent the communicative acts the sender performs toward the recipient "
    "in this professional email."
)
FORBIDDEN_RETRIEVAL_INSTRUCTION = (
    "Represent this professional email text for retrieving semantically related "
    "prior email context and evidence."
)

BM25_K1 = 1.5
BM25_B = 0.75
BM25_TOKENIZATION = (
    "lowercase; split on characters that are not ASCII letters or digits; "
    "drop empty tokens; keep tokens of length >= 1. No stemming, stopword "
    "removal, or learned preprocessing. BM25 collection is the query's "
    "frozen candidate pool only."
)

RRF_K = 60
RRF_WEIGHTS = {"bm25": 1.0, "embedding": 1.0}

CANDIDATES = ("bm25", "embedding", "rrf")
EVAL_CUTOFFS = (1, 3, 5)
PRIMARY_NDCG_K = 5
SECONDARY_NDCG_K = 3
NDCG_RELEVANT_GAIN = 1.0
NDCG_AMBIGUOUS_GAIN = 0.0
NDCG_IRRELEVANT_GAIN = 0.0
NDCG_TREATMENT = (
    "Binary nDCG: RELEVANT gain=1, AMBIGUOUS gain=0, IRRELEVANT gain=0. "
    "Primary strict metrics treat only RELEVANT as positive. Multi-relevance "
    "queries use the same binary gains; all RELEVANT items are equally useful. "
    "Recall@k is |retrieved RELEVANT ∩ top-k| / |RELEVANT|. AMBIGUOUS ranks "
    "are reported separately and do not contribute to Recall, MRR, nDCG, "
    "first-relevant rank, or exact-link accuracy."
)

LABELS = ("RELEVANT", "IRRELEVANT", "AMBIGUOUS")
UNLABELED_DEFAULT = "IRRELEVANT"

REQUIRED_CATEGORIES = (
    "lexical_easy",
    "direct_reference",
    "indirect_reference",
    "sparse_reference",
    "vocabulary_shift",
    "same_entity_wrong_event",
    "same_project_wrong_decision",
    "superseded_event",
    "same_decision_type_wrong_instance",
    "numerical_attribute_hard_negative",
    "temporally_close_events",
    "multi_evidence_link",
)
HARD_CATEGORIES = (
    "indirect_reference",
    "sparse_reference",
    "vocabulary_shift",
    "same_entity_wrong_event",
    "same_project_wrong_decision",
    "superseded_event",
    "same_decision_type_wrong_instance",
    "numerical_attribute_hard_negative",
    "temporally_close_events",
    "multi_evidence_link",
)
NUMERICAL_CATEGORIES = ("numerical_attribute_hard_negative",)

POOL_MIN = 8
POOL_MAX = 20
POOL_MEDIAN_MIN = 10
POOL_MEDIAN_MAX = 14
DEV_FAMILY_COUNT = 12
FINAL_FAMILY_COUNT = 24
TOTAL_FAMILY_COUNT = 36

POOL_RULE_ID = "same_org_same_account_temporal_window_participant_overlap_v1"
POOL_RULE = {
    "id": POOL_RULE_ID,
    "deterministic": True,
    "uses_embeddings": False,
    "uses_bm25": False,
    "uses_gold_labels": False,
    "uses_semantic_interpretation": False,
    "membership": (
        "Event E is eligible for query Q iff ALL of: "
        "(1) E.organization_id == Q.organization_id; "
        "(2) E.account_id == Q.account_id; "
        "(3) Q.t_min <= E.event_date <= Q.t_max; "
        "(4) participant_ids overlap is non-empty."
    ),
}

BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20260901
BOOTSTRAP_CI = 0.95

MATERIAL_RANK_DELTA = 3
GENUINE_WIN_RULE = (
    "A genuine semantic win of A over B requires that A recovers at least one "
    "RELEVANT item in top-3, AND either (B recovers none in top-3) OR "
    "(A first-relevant rank + 3 <= B first-relevant rank AND A first-relevant "
    "rank <= 3). Rank 3→2 while both already recover in top-3 is TIE, not a "
    "genuine win. Examples that do count: BM25 rank 8 → Qwen rank 1; BM25 "
    "outside top-3 and Qwen rank 1 or 2; BM25 top-1 is same-entity wrong "
    "event and Qwen top-1 is the gold event."
)

FAMILY_OUTCOMES = ("LEXICAL_WIN", "EMBEDDING_WIN", "HYBRID_WIN", "TIE", "ALL_FAIL")

DEVELOPMENT_OPENING_GATE = {
    "applies_to": ["embedding", "rrf"],
    "any_of_must_pass_all": True,
    "recall_at_1_min": 0.60,
    "recall_at_3_min": 0.85,
    "mrr_min": 0.70,
    "min_genuine_semantic_wins_over_bm25": 3,
    "min_hard_categories_with_semantic_wins": 2,
    "no_catastrophic_lexical_easy_regression": True,
    "no_repeated_same_entity_wrong_event_false_linking": True,
    "lexical_easy_regression_definition": (
        "Catastrophic if BM25 Recall@1 on lexical_easy families is 1.0 and "
        "the candidate Recall@1 on those families is 0.0."
    ),
    "same_entity_wrong_event_false_linking_definition": (
        "Repeated false linking if, on same_entity_wrong_event families, the "
        "candidate's top-1 is a hard negative on a majority of those families "
        "while BM25 top-1 is the gold event."
    ),
    "role": "permission_to_open_final_only_not_keep",
}

FINAL_SUCCESS_GATE = {
    "embedding_keep_name": "KEEP_FOR_CONSTRAINED_SEMANTIC_LINKING",
    "hybrid_keep_name": "KEEP_HYBRID_FOR_CONSTRAINED_LINKING",
    "reject_name": "REJECT_TESTED_LINKING_DESIGN",
    "inconclusive_name": "INCONCLUSIVE",
    "recall_at_1_min": 0.75,
    "recall_at_3_min": 0.90,
    "mrr_min": 0.80,
    "min_recall_at_1_gain_over_bm25": 0.10,
    "min_mrr_gain_over_bm25": 0.08,
    "gain_rule": "at_least_one_of_recall_at_1_gain_or_mrr_gain",
    "min_genuine_semantic_wins_over_bm25": 4,
    "min_hard_categories_with_semantic_wins": 3,
    "no_systematic_same_entity_wrong_event_false_linking": True,
    "no_catastrophic_lexical_easy_regression": True,
    "numerical_instance_failure_must_be_reported": True,
    "hybrid_must_be_materially_better_than_bm25": True,
    "hybrid_must_not_be_identical_to_strongest_component_everywhere": True,
    "does_not_authorise_production_trusted_linking": True,
}

FORBIDDEN_PATH_MARKERS = (
    "semantic_decision",
    "final_diagnostic.jsonl",
    "lockbox",
    "LOCKBOX_SHA256",
    "public_calibration",
    "model_screen.jsonl",
    ".hf-cache-docker-smoke",
)

HF_ENV = {
    "HF_HOME": None,
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}


def load_instruction() -> str:
    text = INSTRUCTION_PATH.read_text(encoding="utf-8")
    if text.endswith("\n"):
        text = text[:-1]
    if text != LINKING_INSTRUCTION:
        raise ValueError("qwen_instruction.txt does not match frozen linking instruction")
    return text
