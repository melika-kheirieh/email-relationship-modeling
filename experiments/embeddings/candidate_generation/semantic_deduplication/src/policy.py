"""Frozen Semantic Deduplication v1 protocol.

Authored BEFORE any BM25 or embedding development scoring.
Standard library only. Do not import production or closed-track code.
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

EXPERIMENT_ID = "semantic_deduplication_v1"
SOURCE_MAIN_SHA = "63ca04a5a11a394827f86055ab14204bf88d5f1e"
CACHE_NAMESPACE = "semantic_deduplication_v1"
PROTOCOL_STATUS = "FROZEN_BEFORE_DEVELOPMENT_SCORING"
DEVELOPMENT_STATUS = "READY_FOR_DEVELOPMENT_SCORING"
FINAL_STATUS = "SEALED_UNOPENED"
FINAL_EVALUATION_AUTHORISED = False
PRODUCTION_INTEGRATION_AUTHORISED = False

EXPECTED_DATASET_HASHES: dict[str, str] = {
    "records": "af2274a65b3b4eca94fb05fd56dc907fe14d43ed1228de7e22744112a177da78",
    "development": "91aead46371d923adde904cdaef7db86701b43db4a11cc7e35b9e57c8b060db0",
    "final": "2db33eb69b6ab0f87ac57d24d9b8916e5225756a17461e735f5e5b4000a26609",
    "labels": "91d8464cbc1e519bcb92f86e826fcd6a3e8dbaf7f61aca69950bb9ca1b769bae",
    "candidate_pools": "4f96e03b4b4e0ad4054ceaecff95335df03e9e946021ba618780d4ff9d5630a6",
    "families": "91973e4d7ef97a18f8e02e76dbdaff9ee02727d9f7034b1a578898095d09fa9e",
}

SCIENTIFIC_QUESTION = (
    "After deterministic scope constraints have already reduced knowledge "
    "records to a small set of plausible duplicate candidates, can a frozen "
    "embedding representation rank records describing the SAME underlying "
    "event, decision, commitment, or fact materially better than a lexical "
    "baseline, while avoiding systematic confusion with semantically similar "
    "but materially DISTINCT records?"
)

ARCHITECTURE = (
    "incoming normalized knowledge record -> deterministic scope constraints "
    "-> small plausible duplicate-candidate pool -> semantic candidate ranking "
    "-> deterministic evidence / attribute verification -> merge candidate, "
    "human/review decision, or abstention"
)

EMBEDDING_ROLE = (
    "Embedding is ONLY a candidate generator / ranker. It must never decide "
    "that two records are duplicates, merge records, override identity, "
    "permissions, temporal constraints, or numerical/version differences, "
    "establish trusted knowledge or relationship edges, or mutate production state."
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

DEDUP_INSTRUCTION = (
    "Represent this professional knowledge record for identifying another "
    "record that describes the same underlying event, decision, commitment, "
    "or fact."
)
DEDUP_INSTRUCTION_SHA256 = (
    "64c6fa496e3a8af60fb63cd3f5488cc8df96fc61308b3ad04ac6a8493fd8d051"
)

FORBIDDEN_ACT_INSTRUCTION = (
    "Represent the communicative acts the sender performs toward the recipient "
    "in this professional email."
)
FORBIDDEN_RETRIEVAL_INSTRUCTION = (
    "Represent this professional email text for retrieving semantically related "
    "prior email context and evidence."
)
FORBIDDEN_LINKING_INSTRUCTION = (
    "Represent this professional email reference for identifying the prior "
    "event, decision, or commitment it refers to."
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
NDCG_DUPLICATE_GAIN = 1.0
NDCG_AMBIGUOUS_GAIN = 0.0
NDCG_DISTINCT_GAIN = 0.0
NDCG_TREATMENT = (
    "Binary nDCG: DUPLICATE gain=1, AMBIGUOUS gain=0, DISTINCT gain=0. "
    "Primary strict metrics treat only DUPLICATE as positive. Recall@k is "
    "|retrieved DUPLICATE ∩ top-k| / |DUPLICATE|. AMBIGUOUS ranks do not "
    "contribute to Recall, MRR, nDCG, first-duplicate rank, exact top-1 "
    "accuracy, or pairwise preference."
)

LABELS = ("DUPLICATE", "DISTINCT", "AMBIGUOUS")
FAMILY_KINDS = ("MATCH", "NO_MATCH")

REQUIRED_CATEGORIES = (
    "lexical_duplicate",
    "paraphrase_duplicate",
    "vocabulary_shift_duplicate",
    "sparse_duplicate",
    "cross_structure_duplicate",
    "detail_asymmetry_duplicate",
    "temporal_reexpression_duplicate",
    "same_entity_same_topic_distinct_event",
    "same_decision_type_wrong_instance",
    "same_entity_no_duplicate",
    "numerical_near_duplicate_no_match",
    "superseded_or_reversal_no_match",
)
MATCH_CATEGORIES = (
    "lexical_duplicate",
    "paraphrase_duplicate",
    "vocabulary_shift_duplicate",
    "sparse_duplicate",
    "cross_structure_duplicate",
    "detail_asymmetry_duplicate",
    "temporal_reexpression_duplicate",
    "same_entity_same_topic_distinct_event",
    "same_decision_type_wrong_instance",
)
NO_MATCH_CATEGORIES = (
    "same_entity_no_duplicate",
    "numerical_near_duplicate_no_match",
    "superseded_or_reversal_no_match",
)
EASY_MATCH_CATEGORIES = (
    "lexical_duplicate",
    "paraphrase_duplicate",
)
HARD_MATCH_CATEGORIES = (
    "vocabulary_shift_duplicate",
    "sparse_duplicate",
    "cross_structure_duplicate",
    "detail_asymmetry_duplicate",
    "temporal_reexpression_duplicate",
    "same_entity_same_topic_distinct_event",
    "same_decision_type_wrong_instance",
)
NUMERICAL_CATEGORIES = (
    "numerical_near_duplicate_no_match",
    "same_decision_type_wrong_instance",
)
MATERIAL_CONFLICTS = (
    "date",
    "deadline",
    "amount",
    "quantity",
    "percentage",
    "version",
    "instance_number",
    "superseded_or_reversal",
)

POOL_MIN = 8
POOL_MAX = 16
POOL_MEDIAN_MIN = 10
POOL_MEDIAN_MAX = 12
DEV_FAMILY_COUNT = 12
FINAL_FAMILY_COUNT = 24
TOTAL_FAMILY_COUNT = 36
DEV_MATCH_COUNT = 9
DEV_NO_MATCH_COUNT = 3
FINAL_MATCH_COUNT = 18
FINAL_NO_MATCH_COUNT = 6

POOL_RULE_ID = "same_org_same_account_window_entity_or_participant_overlap_v1"
POOL_RULE = {
    "id": POOL_RULE_ID,
    "deterministic": True,
    "uses_embeddings": False,
    "uses_bm25": False,
    "uses_gold_labels": False,
    "uses_semantic_interpretation": False,
    "uses_duplicate_label": False,
    "uses_scenario_category": False,
    "membership": (
        "Historical record R is eligible for incoming query Q iff ALL of: "
        "(1) R.record_id != Q.incoming_record_id; "
        "(2) R.organization_id == Q.organization_id; "
        "(3) R.account_id == Q.account_id; "
        "(4) Q.t_min <= R.event_date <= Q.t_max; "
        "(5) the union of R.entity_ids and R.participant_ids overlaps the "
        "union of Q.entity_ids and Q.participant_ids."
    ),
}

BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20260901
BOOTSTRAP_CI = 0.95

MATERIAL_RANK_DELTA = 3
GENUINE_WIN_RULE = (
    "Count a genuine semantic win of A over B when A's first-DUPLICATE rank "
    "is <= 3 AND either (B has no DUPLICATE in top-3) OR (A improves "
    "first-DUPLICATE rank by at least 3 positions). Rank 3→2 or 2→1 while "
    "both already recover in top-3 is TIE, not a genuine win. Examples that "
    "do count: BM25 rank 8 → Qwen rank 1; BM25 rank 6 → Qwen rank 2; BM25 "
    "wrong-instance top-1 and gold rank 7 → Qwen gold rank 1."
)

FAMILY_OUTCOMES = ("LEXICAL_WIN", "EMBEDDING_WIN", "HYBRID_WIN", "TIE", "ALL_FAIL")

PAIRWISE_METRIC = (
    "For each MATCH family, for every DUPLICATE candidate D and DISTINCT "
    "candidate N, count score(D) > score(N) as 1, score(D) < score(N) as 0, "
    "and ties as 0.5. Aggregate within family first, then macro-average "
    "across MATCH families. AMBIGUOUS candidates are excluded. Threshold-free. "
    "Do not pool arbitrary cross-query raw scores."
)

DANGEROUS_NEAR_DUPLICATE_DEFINITION = (
    "Authored before scoring. True only for DISTINCT candidates that are "
    "especially likely to cause an unsafe merge: same entity + same decision "
    "type + wrong instance; same content except amount/percentage/date; "
    "original vs reversal; superseded vs replacement; repeated event at a "
    "different time. Never used for ranking or pool membership."
)

DEVELOPMENT_OPENING_GATE = {
    "applies_to": ["embedding", "rrf"],
    "any_of_must_pass_all": True,
    "recall_at_1_min": 0.67,
    "recall_at_3_min": 0.89,
    "mrr_min": 0.75,
    "pairwise_preference_min": 0.85,
    "min_genuine_semantic_wins_over_bm25": 3,
    "min_hard_categories_with_semantic_wins": 2,
    "no_catastrophic_lexical_duplicate_regression": True,
    "dangerous_top1_rate_max_on_dev_nomatch": 1.0 / 3.0,
    "no_repeated_numerical_version_instance_confusion": True,
    "repeated_failure_family_count": 2,
    "lexical_duplicate_regression_definition": (
        "Catastrophic if BM25 Recall@1 on lexical_duplicate MATCH families "
        "is 1.0 and the candidate Recall@1 on those families is 0.0."
    ),
    "repeated_confusion_definition": (
        "Repeated if >= 2 independent development families share the same "
        "material failure pattern (date, deadline, amount, quantity, "
        "percentage, version, instance_number, or superseded_or_reversal) "
        "where the candidate top-1 is a DISTINCT record with that "
        "material_conflict and, on MATCH families, that record outranked "
        "all DUPLICATE records."
    ),
    "role": "permission_to_open_final_only_not_keep",
}

FINAL_SUCCESS_GATE = {
    "embedding_keep_name": "KEEP_FOR_SEMANTIC_DEDUP_CANDIDATE_GENERATION",
    "hybrid_keep_name": "KEEP_HYBRID_FOR_SEMANTIC_DEDUP_CANDIDATE_GENERATION",
    "reject_name": "REJECT_TESTED_DEDUP_DESIGN",
    "inconclusive_name": "INCONCLUSIVE",
    "recall_at_1_min": 0.78,
    "recall_at_3_min": 0.94,
    "mrr_min": 0.84,
    "pairwise_preference_min": 0.90,
    "min_recall_at_1_gain_over_bm25": 0.11,
    "min_mrr_gain_over_bm25": 0.08,
    "gain_rule": "at_least_one_of_recall_at_1_gain_or_mrr_gain",
    "min_genuine_semantic_wins_over_bm25": 4,
    "min_hard_categories_with_semantic_wins": 3,
    "dangerous_top1_rate_max_on_final_nomatch": 1.0 / 6.0,
    "no_systematic_numerical_version_instance_confusion": True,
    "no_catastrophic_lexical_duplicate_regression": True,
    "does_not_authorise_automatic_merge": True,
    "keep_means_propose_duplicate_candidates_only": True,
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
    if text != DEDUP_INSTRUCTION:
        raise ValueError("qwen_instruction.txt does not match frozen deduplication instruction")
    return text
