"""Frozen Evidence Retrieval v1 protocol.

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
DEVELOPMENT_PRE_AMENDMENT_PATH = HERE / "development_pre_amendment.json"
AMENDMENT_RECORD_PATH = HERE / "amendment_representation_contract.json"

EXPERIMENT_ID = "evidence_retrieval_v1"
CACHE_NAMESPACE = "evidence_retrieval_v1"
PROTOCOL_STATUS = "FROZEN_AMENDED_REPRESENTATION_CONTRACT"
DEVELOPMENT_STATUS = "READY_FOR_AMENDED_DEVELOPMENT_SCORING"
FINAL_STATUS = "SEALED_UNOPENED"
FINAL_EVALUATION_AUTHORISED = False
PRODUCTION_INTEGRATION_AUTHORISED = False
AMENDMENT_ID = "representation_contract_v1_asymmetric"
AMENDMENT_REASON = (
    "document side was encoded with query instruction; corrected to canonical "
    "query-instructed / document-unprefixed Qwen retrieval contract"
)
PRE_AMENDMENT_CONFIG_HASH = (
    "d298524e4a42ae5f1e1e9769091d4509b187965b75bed6373e0bad33c9567bd8"
)
EXPECTED_DATASET_HASHES = {
    "corpus": "336a63a8a9a1b60966ea645e9467dbbe812716dbe4757e97092ac6e450a885bc",
    "development": "660b4fff4feb63e5c63b8928a5bf41d408784e4b4c61a408296a069edeef7f45",
    "final": "d3aeb64e6334943c8bba0ead699d1d621aded732f9ec29d806427d278134d89a",
    "relevance": "58ffdf551e2384f92475b651bd413e642c9ef15dc61c56d782a81e22ee70af19",
    "families": "0ff8974952027e4adbef83eab62677f73106bc09bd42729b4736f8205ff1a977",
}

SCIENTIFIC_QUESTION = (
    "Can a frozen embedding representation retrieve semantically relevant prior "
    "email context/evidence materially better than a lexical baseline, "
    "especially when relevant context is expressed with different wording?"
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

RETRIEVAL_INSTRUCTION = (
    "Represent this professional email text for retrieving semantically related "
    "prior email context and evidence."
)
RETRIEVAL_INSTRUCTION_SHA256 = (
    "f9811f40a81dc4bcc7b27c00b399884c608f49c6b7b84ab8e9f9beaa9c60f32a"
)

# Historical communicative-act instruction must never be reused here.
FORBIDDEN_ACT_INSTRUCTION = (
    "Represent the communicative acts the sender performs toward the recipient "
    "in this professional email."
)

BM25_K1 = 1.5
BM25_B = 0.75
BM25_TOKENIZATION = (
    "lowercase; split on characters that are not ASCII letters or digits; "
    "drop empty tokens; keep tokens of length >= 1. No stemming, stopword "
    "removal, or learned preprocessing."
)

RRF_K = 60
RRF_WEIGHTS = {"bm25": 1.0, "embedding": 1.0}

CANDIDATES = ("bm25", "embedding", "rrf")
EVAL_CUTOFFS = (1, 3, 5)
PRIMARY_NDCG_K = 5
NDCG_RELEVANT_GAIN = 1.0
NDCG_AMBIGUOUS_GAIN = 0.0
NDCG_IRRELEVANT_GAIN = 0.0
NDCG_TREATMENT = (
    "Binary nDCG: RELEVANT gain=1, AMBIGUOUS gain=0, IRRELEVANT gain=0. "
    "Primary strict metrics treat only RELEVANT as positive. Multi-relevance "
    "queries use the same binary gains; all RELEVANT items are equally useful. "
    "AMBIGUOUS ranks are reported separately and do not contribute to Recall, "
    "MRR, nDCG, or first-relevant rank."
)

LABELS = ("RELEVANT", "IRRELEVANT", "AMBIGUOUS")
UNLABELED_DEFAULT = "IRRELEVANT"

REQUIRED_CATEGORIES = (
    "lexical_easy",
    "paraphrase",
    "vocabulary_shift",
    "indirect_reference",
    "same_entity_wrong_event",
    "same_topic_wrong_decision",
    "same_act_wrong_subject",
    "semantically_close_hard_negative",
    "multi_relevance",
    "sparse_context",
)
HARD_CATEGORIES = (
    "paraphrase",
    "vocabulary_shift",
    "indirect_reference",
    "same_entity_wrong_event",
    "same_topic_wrong_decision",
    "same_act_wrong_subject",
    "semantically_close_hard_negative",
    "multi_relevance",
    "sparse_context",
)

MATERIAL_RANK_DELTA = 3
GENUINE_WIN_RULE = (
    "A genuine win of A over B requires that A recovers at least one RELEVANT "
    "item in top-5, AND either (B recovers none in top-5) OR "
    "(A first-relevant rank + 3 <= B first-relevant rank AND A first-relevant "
    "rank <= 5). Rank ties and one- or two-position differences while both "
    "recover in top-5 are TIE, not semantic wins."
)

FAMILY_OUTCOMES = ("LEXICAL_WIN", "EMBEDDING_WIN", "HYBRID_WIN", "TIE", "ALL_FAIL")

DEVELOPMENT_OPENING_GATE = {
    "applies_to": ["embedding", "rrf"],
    "any_of_must_pass_all": True,
    "recall_at_5_min": 0.75,
    "min_genuine_semantic_wins_over_bm25": 3,
    "min_hard_categories_with_semantic_wins": 2,
    "no_catastrophic_lexical_easy_regression": True,
    "no_unrelated_retrieval_collapse": True,
    "unrelated_collapse_definition": (
        "Collapse if mean first-relevant rank for the passing candidate is "
        "worse than corpus_size / 2, or if Recall@5 < 0.40 overall."
    ),
    "lexical_easy_regression_definition": (
        "Catastrophic if BM25 Recall@5 on lexical_easy families is 1.0 and "
        "the candidate Recall@5 on those families is 0.0."
    ),
    "role": "permission_to_open_final_only_not_keep",
}

FINAL_SUCCESS_GATE = {
    "embedding_keep_name": "KEEP_FOR_CANDIDATE_GENERATION",
    "hybrid_keep_name": "KEEP_HYBRID_FOR_CANDIDATE_GENERATION",
    "reject_name": "REJECT_TESTED_RETRIEVAL_DESIGN",
    "inconclusive_name": "INCONCLUSIVE",
    "recall_at_5_min": 0.90,
    "recall_at_3_min": 0.80,
    "mrr_min": 0.65,
    "min_genuine_semantic_wins_over_bm25": 3,
    "min_hard_categories_with_semantic_wins": 3,
    "no_catastrophic_lexical_easy_regression": True,
    "hard_negative_above_all_relevant_must_be_reported": True,
    "hybrid_must_be_materially_better_than_bm25": True,
    "hybrid_must_not_be_identical_to_strongest_component_everywhere": True,
    "does_not_authorise_production_integration": True,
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
    "HF_HOME": None,  # resolved at runtime to $HOME/.cache/huggingface
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}


def load_instruction() -> str:
    text = INSTRUCTION_PATH.read_text(encoding="utf-8")
    if text.endswith("\n"):
        text = text[:-1]
    if text != RETRIEVAL_INSTRUCTION:
        raise ValueError("qwen_instruction.txt does not match frozen retrieval instruction")
    return text
