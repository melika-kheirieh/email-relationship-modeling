# Graph Identity Hybrid — implementation

**Status:** `IMPLEMENTATION_FROZEN_BENCHMARK_NOT_CREATED`

This is the frozen deterministic implementation of the already frozen
protocol in
[`protocol.json`](../../../../experiments/embeddings/hybrid/graph_identity_verified_retrieval/protocol.json).

Machine-readable freeze:

[`implementation_manifest.json`](../../../../experiments/embeddings/hybrid/graph_identity_verified_retrieval/implementation_manifest.json)

After this freeze, benchmark construction and scoring may not change the
deterministic implementation.

Unit fixtures are implementation-only:

`IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK = true`

Do not copy them into the later scientific benchmark.

`SEALED_UNOPENED` in the frozen protocol is a preregistered final-gate
lifecycle state. It does **not** mean a final JSONL artifact exists.

| Field | Value |
|---|---|
| `experiment_id` | `graph_identity_verified_retrieval_v1` |
| `implementation_status` | `IMPLEMENTATION_FROZEN_BENCHMARK_NOT_CREATED` |
| `benchmark_status` | `NOT_CREATED` |
| `benchmark_rows_authored` | `false` |
| `development_status` | `NOT_SCORED` |
| `final_artifact_created` | `false` |
| `final_rows_authored` | `false` |
| `final_access_authorized` | `false` |
| `model_executed` | `false` |
| `bm25_executed_on_new_benchmark` | `false` |
| `inspection_k` | `3` |
| `semantic_reserved_max` | `1` |

## Module responsibilities

| Module | Role |
|---|---|
| `src/models.py` | Runtime envelopes, `Maybe` UNKNOWN/AMBIGUOUS/KNOWN, walk types, gold-field rejection |
| `src/normalization.py` | Canonical forms; applied only to known values |
| `src/extraction.py` | Conservative text extractors for frozen slots; occurrence dates separate from deadlines |
| `src/eligibility.py` | Baseline vs graph/identity pool membership |
| `src/bm25.py` | Frozen Okapi BM25, pool-local collection |
| `src/context_ranking.py` | Graph context tie-breaks only after equal retrieval scores |
| `src/hybrid_policy.py` | `FIXED_BUDGET_BM25_BACKFILL_WITH_SEMANTIC_RESERVED_SLOT` |
| `src/verification.py` | X1–X10, E1–E4, `series_unresolved`, REVIEW cues |
| `src/walk.py` | Contradiction continue; ACCEPT stop; REVIEW record and continue |
| `src/semantic_encoder.py` | Frozen Qwen contract; lazy; unauthorized load raises |
| `src/runtime.py` | Systems A/B/C/D orchestration; semantic ranks injected |

Runtime lives only under this experiment. Production `submission/src/` is
not imported and does not import this code.

## Runtime record schema

Allowed envelope fields: `record_id`, `organization_id`, `account_id`,
`entity_ids`, `participant_ids`, `event_date`, `t_min`, `t_max`, `text`,
`instrument_namespace`, `event_series_id`, `validity_state`, `thread_id`,
`explicit_references`.

Forbidden evaluation fields are rejected by `parse_runtime_record` and by
runtime `**kwargs` (`gold_label`, `category`, `dangerous_flag`,
`gold_slots`, `expected_duplicate_id`, `MATCH_NO_MATCH`,
`hard_semantic_category`, `authoring_notes`, and related aliases).

`RecordEnvelope` is a kw-only dataclass; unknown gold-like constructor
fields raise `TypeError`.

## Eligibility

**Baseline (A/B):** different `record_id`, same org, same account, query
window contains `event_date`, union(entity, participant) overlap.

**Graph (C/D):** baseline plus non-empty `entity_ids` overlap; if both
envelope `instrument_namespace` values are known they must be equal; if
both envelope `event_series_id` values are known they must be equal.
UNKNOWN does not exclude. Instance, thread, and validity do not
eligibility-exclude.

## Ranking

Okapi BM25 `k1=1.5` `b=0.75` on the eligible pool only. Tokenization:
lowercase ASCII alphanumeric runs; no stemming; no stopwords.

A/B: score descending, then `record_id` UTF-8 lexicographic ascending.

C/D after **equal** scores only: explicit-reference overlap desc; same
known thread; same known envelope series; participant overlap desc;
absolute `event_date` difference asc; `record_id` asc. Unequal BM25 or
cosine scores are never reordered by graph context.

## Hybrid reserved slot

`inspection_k=3`, `bm25_consider_k=3`, `semantic_consider_k=3`,
`semantic_reserved_max=1`.

`qwen_only` = Qwen top-3 not in BM25 top-3. Reserve `min(1, len(qwen_only))`.
BM25 fill first, then the reserved Qwen-only id. Occupancy is 3+0 or 2+1.
No RRF. No weighted fusion.

## Semantic encoder contract

Implemented, not executed in this checkpoint.

- Model `Qwen/Qwen3-Embedding-0.6B`
- Revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`
- Instruction SHA-256 `64c6fa496e3a8af60fb63cd3f5488cc8df96fc61308b3ad04ac6a8493fd8d051`
- Query `Instruct: {instruction}\nQuery:{text}`; document raw text
- CPU, left padding, last-token pooling, L2, dim 1024, float32, max 8192 reject
- `trust_remote_code=false`
- Cache `$HOME/.cache/huggingface` pinned snapshot path
- Load only if `GIH_MODEL_EXECUTION_AUTHORIZED=1`; then `local_files_only=True`
- Import never loads the model. Tests use `FakeScoreRanker`.

## Extraction / UNKNOWN / normalization

Raw `text` only. No LLM. No gold. Conflicting canonical values →
`AMBIGUOUS` → treated as UNKNOWN. Equivalent surfaces collapse to one
known value. Cue window 40 characters. Event-id and typed instrument
spans are not also counted as `stable_event_anchor`.

Dates → ISO `datetime.date`. Identifiers → uppercase compact form.
Amounts → integer minor units + ISO currency. Percentages → 4-decimal
plus role. Quantities → decimal + singular unit. Versions → integer.

## Verifier

V1 X1–X10 before positive support. UNKNOWN never contradicts and never
agrees. Incomparable roles are not compared.

V2 E1–E4. ACCEPT iff no HARD_CONTRADICTION AND entity overlap AND ≥1
E-anchor. Material never accepts. Envelope series/namespace/thread/refs/
BM25/cosine never accept.

`series_unresolved` blocks E4 only; it does not cancel E1–E3.

REVIEW: no contradiction, not ACCEPT, ≥2 independent cue types from
{M1–M5, SERIES, THREAD, REFS, INSTR_TYPE}. Walk continues after REVIEW.
After budget: ACCEPT if any accept, else REVIEW if review set, else
ABSTAIN.

## Protocol → code → tests

| Protocol rule | Implementation | Tests |
|---|---|---|
| Baseline eligibility | `eligibility.is_baseline_eligible` | `test_eligibility.py` |
| Graph eligibility | `eligibility.is_graph_eligible` | `test_eligibility.py` |
| Graph tie-break | `context_ranking.rank_by_scores` | `test_ranking.py` |
| BM25 | `bm25.BM25Index` / `rank_bm25` | `test_ranking.py` |
| Hybrid reserved slot | `hybrid_policy.hybrid_inspected` | `test_hybrid_policy.py` |
| Qwen contract | `semantic_encoder` | `test_model_safety.py` |
| Extraction | `extraction.extract_slots` | `test_extraction.py` |
| UNKNOWN / AMBIGUOUS | `models.Maybe` / `unique_or_unknown` | `test_verification.py`, `test_extraction.py` |
| X1–X10 | `verification.contradictions` | `test_verification.py` |
| E1–E4 | `verification.event_identity_anchors` | `test_verification.py` |
| series_unresolved | `verification.series_unresolved` | `test_verification.py` |
| ACCEPT | `verification.verify` / `walk.walk` | `test_verification.py`, `test_walk.py` |
| REVIEW | `verification.review_cues` / walk | `test_walk.py` |
| ABSTAIN | `walk.walk` | `test_walk.py` |
| Walk order | `walk.walk` | `test_walk.py` |
| Gold isolation | `models.reject_evaluation_kwargs` | `test_gold_isolation.py` |
| Model execution guard | `semantic_encoder.SemanticEncoder._load` | `test_model_safety.py` |
| Benchmark guard | no JSONL / no `data/` | `test_checkpoint1_safety.py`, `test_protocol_integrity.py` |

## Runtime `text` contract

`RecordEnvelope.text` is the current knowledge-record body already
selected for evaluation. The extractor does not perform authored-region
or quoted-text filtering. Quoted or forwarded material inside `text` may
be parsed as current evidence. This is a known frozen limitation.

## Implementation fixtures (do not copy into a benchmark)

IDs use `impl-test-*` / `adv-test-*` only. Never `gih-dev-*` or
`gih-fin-*`.

## Known limitations

- Encoder inference is gated on `GIH_MODEL_EXECUTION_AUTHORIZED=1` and a
  local pinned snapshot. Checkpoint 2 never sets the flag and never loads
  Qwen.
- Bare English `current` is not extracted; current validity uses explicit
  current-status cues. X10 fires only for known `current` vs
  `superseded`/`reversed`.
- Unequal `stable_event_anchor` is E3-negative, not an X clause. The
  exclusive frozen X list is X1–X10 in `protocol.json`.
- Deadline cue `by` remains a word cue; unknown-role dates are dropped.
- Three-segment `AA-BB-CC` anchors can match any such uppercase code not
  already claimed as E1/E2.
- Amount/percentage role uses a 40-character window.
- Quoted/historical clauses inside `text` still extract.

## IMPLEMENTATION_FREEZE

After this freeze, benchmark construction and scoring may **not** change
the frozen deterministic implementation. If a genuine bug is discovered
before benchmark creation: stop and report; do not silently patch. If a
bug is discovered after benchmark creation: stop the scientific run.
