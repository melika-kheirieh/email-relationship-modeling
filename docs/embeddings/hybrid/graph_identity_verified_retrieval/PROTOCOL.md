# Graph / Identity-Constrained Verified Retrieval — protocol

**Status:** `PROTOCOL_FROZEN_IMPLEMENTATION_NOT_STARTED`

| Field | Value |
|---|---|
| `experiment_id` | `graph_identity_verified_retrieval_v1` |
| `protocol_status` | `PROTOCOL_FROZEN_IMPLEMENTATION_NOT_STARTED` |
| `benchmark_status` | `BLUEPRINT_FROZEN_TEXT_NOT_AUTHORED` |
| `development_status` | `NOT_SCORED` |
| `final_status` | `SEALED_UNOPENED` |
| `final_opened` | `false` |
| `final_rows_authored` | `false` |
| `model_executed` | `false` |
| `bm25_executed_on_new_benchmark` | `false` |
| `production_integration_authorised` | `false` |
| `model_download_authorised` | `false` |

Canonical machine-readable freeze:

[`experiments/embeddings/hybrid/graph_identity_verified_retrieval/protocol.json`](../../../../experiments/embeddings/hybrid/graph_identity_verified_retrieval/protocol.json)

SHA-256 of `protocol.json`:

[`PROTOCOL_SHA256.txt`](../../../../experiments/embeddings/hybrid/graph_identity_verified_retrieval/PROTOCOL_SHA256.txt)

Benchmark blueprint (schema, categories, counts, authoring rules; **no scored rows**):

[`benchmark_blueprint.json`](../../../../experiments/embeddings/hybrid/graph_identity_verified_retrieval/benchmark_blueprint.json)

This experiment starts from main `35a1ec28e7b01b9de333857e1ab3a4864c115026`
on branch `experiment/graph-identity-hybrid-v1`.

Do not modify production. Do not import this experiment into
`submission/src/` or `tools/run_full.sh`. Do not alter historical freeze
artifacts of prior embedding experiments. Do not semantically inspect any
prior sealed final JSONL.

---

## 1. Research question

Does graph/identity-constrained semantic candidate generation improve
bounded-budget candidate discovery and review-assisted duplicate coverage
over a strong BM25 baseline, while a contradiction-first deterministic
event-identity verifier preserves zero dangerous automatic false accepts?

This is **not** a test of:

- whether embeddings can classify duplicates
- whether Qwen beats BM25 as a ranker
- whether another BM25/Qwen score fusion can be tuned

It asks whether semantic retrieval adds **system-level** value when:

- candidate discovery is constrained by structured identity/context
- trusted event identity remains deterministic and evidence-gated
- contradictions are evaluated before positive similarity evidence
- uncertain but useful candidates may be routed to human REVIEW
- automatic ACCEPT remains safety-critical

A later `KEEP_GRAPH_IDENTITY_HYBRID` would mean: the frozen architecture
produced the preregistered incremental discovery/review value without
compromising trusted automatic precision. It would **not** authorize
production integration, merge, identity creation, or trusted knowledge
mutation.

---

## 2. Relationship to prior evidence

Treat the following as established, limited to the tested designs:

- Hybrid Verified Semantic Deduplication v1 development: BM25
  candidate recall@5 = 12/12 MATCH golds; Qwen added zero BM25-missed
  gold candidates; `embedding_added_rescues = 0`; D vs B net true-accept
  gain = 0; one MATCH family abstained for insufficient event-identity
  evidence; one NO_MATCH distinct event was auto-accepted through shared
  material evidence; independent final remained `SEALED_UNOPENED`;
  production unchanged; decision `REJECT_HYBRID`.
- Candidate inclusion was saturated under that benchmark and `k=5`.
- Event identity / verifier safety remained a bottleneck.
- Semantic or material similarity is not sufficient proof of same-event
  identity.
- Prior embedding ranking experiments still showed meaningful semantic
  signal in several settings, including Qwen MATCH ranking gains and
  pairwise preference over BM25 on Semantic Deduplication v1 development,
  together with unsafe top-1 pressure on NO-MATCH controls.

Do **not** conclude that embeddings do not work, that semantic retrieval
does not work, or that hybrid retrieval cannot work.

This experiment is independent. It must not reuse, inspect, or paraphrase
any existing sealed final. Published development **failure categories**
may motivate blueprint design; specific prior stories, texts, and IDs
must not be copied.

---

## 3. Architecture

```
incoming record envelope + raw text
        ↓
deterministic structural / identity scope
  ├── baseline scope (systems A, B)
  └── graph/identity-constrained scope (systems C, D)
        ↓
candidate generation over that system's eligible pool
  ├── BM25 (all systems)
  └── frozen Qwen encoder (systems B, D only)
        ↓
fixed inspection budget inspection_k = 3 (identical for A/B/C/D)
        ↓
contradiction-first verifier (V1)
        ↓
positive event-identity evidence gate (V2)
        ↓
ACCEPT / REVIEW / ABSTAIN (V3)
```

Semantic similarity must **never** directly authorize:

- duplicate merge
- identity merge
- relationship creation
- permissions
- trusted knowledge
- production mutation

Gold labels never enter ranking, eligibility, extraction, or verification.

### 3.1 Frozen distinctions

| Not identity | Why |
|---|---|
| same topic | topic is not an occurrence |
| same entities | entities persist across many events |
| same participants | participants persist across many events |
| same amount | amounts repeat across distinct events |
| same deadline | deadlines repeat or collide across distinct decisions |
| same amount + same deadline | two material attributes ≠ event identity |
| same event series | a series is not an instance |
| high semantic similarity | retrieval signal, not identity proof |
| absence of contradiction | missing evidence is not positive support |

### 3.2 Inspection procedure

For each system’s inspected list of length `≤ inspection_k`:

1. Inspect candidates in the system’s frozen walk order.
2. V1: if `HARD_CONTRADICTION`, reject that candidate and continue.
3. V2/V3: if the ACCEPT rule holds, `ACCEPT` that candidate and stop.
4. If not ACCEPT but REVIEW-worthy, record the candidate as a review
   candidate and **continue walking** (a later candidate may still ACCEPT).
5. After the budget is exhausted: if any ACCEPT occurred, family
   disposition is ACCEPT; else if any review-worthy candidate was
   recorded, family disposition is REVIEW; else ABSTAIN.

If several candidates would ACCEPT, accept the first in walk order.
Do not merge. Do not continue after the first ACCEPT.

REVIEW is not a trusted duplicate decision. REVIEW must not change
production knowledge.

`inspection_k = 3` for **all four** systems. No semantic system may
inspect more candidates than the BM25 baseline. The budget must not be
increased after observing results.

Rationale for `k=3` rather than previous `k=5`: the previous hybrid
benchmark saturated MATCH candidate inclusion at `k=5` of pool 8.
A smaller budget makes ranking quality scientifically meaningful.
This default is challenged and kept in the adversarial review.

---

## 4. Signal roles (frozen; no post-freeze drift)

Every structural signal has exactly one **PRIMARY** role.

A signal may appear in a later stage only when this protocol states why
and how, and only if that later use is **not** counted as additional
identity evidence of the same underlying fact.

### 4.1 Role A — HARD ELIGIBILITY CONSTRAINT

Used only to decide pool membership. Label-free. Deterministic. No gold.
No BM25. No Qwen.

| Signal | Baseline scope (A, B) | Graph scope (C, D) |
|---|---|---|
| `record_id` inequality | required | required |
| `organization_id` equality | required | required |
| `account_id` equality | required | required |
| query window `t_min`/`t_max` vs candidate `event_date` | required | required |
| union(`entity_ids`,`participant_ids`) overlap | required | required (implied by stricter entity rule) |
| non-empty `entity_ids` overlap | not required | **required** |
| envelope `instrument_namespace` | not used | if **both** known, must be equal; UNKNOWN does not exclude |
| envelope `event_series_id` | not used | if **both** known, must be equal; UNKNOWN does not exclude |

Envelope `event_instance_key` is **not** an eligibility field.
Validity/supersession is **not** an eligibility exclude (those records
must remain inspectable for safety tests).
`thread_id` is **not** a hard exclude.

### 4.2 Role B — RANKING / CONTEXT FEATURE

Never a trusted identity anchor. Never sufficient for ACCEPT.
Used only as frozen lexicographic keys **after** the retrieval score,
and only on graph systems C and D.

After BM25 score or Qwen cosine, C and D break remaining ties by:

1. `explicit_references` overlap size descending
2. same known envelope `thread_id` (1 before 0)
3. same known envelope `event_series_id` (1 before 0)
4. `participant_ids` overlap size descending
5. absolute `event_date` difference ascending
6. `record_id` ascending UTF-8 lexicographic

A and B break ties by `record_id` ascending only, after retrieval score.

These keys are not learned, not weighted, not per-query tuned, and not
RRF. They do not reorder candidates that already differ on the retrieval
score.

### 4.3 Role C — VERIFIER EVIDENCE

Extracted from raw `text` unless noted. Envelope fields are **not**
S-anchors.

| Signal | Verifier use |
|---|---|
| extracted `explicit_event_id` | V1 contradiction; V2 E1 ACCEPT |
| extracted `instrument_id` + `instrument_type` | V1 contradiction; V2 E2 ACCEPT |
| extracted `stable_event_anchor` | V1 contradiction; V2 E3 ACCEPT |
| extracted `event_series_id` + `instance_key` | V1 contradiction; V2 E4 ACCEPT |
| extracted `occurrence_date` | V1 temporal contradiction only |
| extracted `deadline` | V1 contradiction; REVIEW cue M1; never ACCEPT |
| extracted `amount`+`currency` | V1 contradiction; REVIEW cue M2; never ACCEPT |
| extracted `percentage`+`percentage_role` | V1 contradiction; REVIEW cue M3; never ACCEPT |
| extracted `quantity`+`unit` | V1 contradiction; REVIEW cue M4; never ACCEPT |
| extracted `version` | V1 contradiction; REVIEW cue M5; never ACCEPT |
| extracted `validity_state` | V1 contradiction only; match is not identity |
| envelope `entity_ids` overlap | ACCEPT **scope** required; never an S/M anchor |
| envelope `thread_id` / `explicit_references` | REVIEW cues only; never ACCEPT |
| envelope `event_series_id` | not an S4 substitute; S4 is extracted-only |

**Dual-use without double-counting:**

- Envelope `entity_ids`: Role A (graph eligibility) and Role C (ACCEPT
  scope). The same overlap is never an identity anchor and is never a
  material cue.
- Envelope `event_series_id`: Role A (graph eligibility if both known)
  and Role B (tie-break). ACCEPT path E4 uses **extracted** series +
  instance only. Envelope series match cannot ACCEPT.
- Envelope `event_date` window: Role A eligibility. Absolute date
  difference is Role B tie-break only. Temporal ACCEPT/contradiction uses
  extracted occurrence dates, not the envelope window.

---

## 5. Systems / ablations

Four end-to-end systems. All four share:

- the same verifier
- the same extractor
- the same `inspection_k = 3`
- the same runtime envelope schema
- the same labels (evaluation-only)

They differ in **scope** and **candidate generation**.

| Code | Id | Scope | Candidate generation | Max inspections | Gated |
|---|---|---|---|---:|---|
| A | `BASELINE_BM25_VERIFIED` | baseline | BM25 top-3 | 3 | reference |
| B | `BASELINE_BM25_SEMANTIC_VERIFIED` | baseline | hybrid BM25+semantic, length ≤ 3 | 3 | ablation |
| C | `GRAPH_BM25_VERIFIED` | graph/identity | BM25 top-3 | 3 | ablation |
| D | `GRAPH_BM25_SEMANTIC_VERIFIED` | graph/identity | hybrid BM25+semantic, length ≤ 3 | 3 | **primary** |

### 5.1 Contrasts

| Contrast | Isolates |
|---|---|
| **Primary: D vs A** | full architecture value (graph scope + semantic candidates + shared new verifier) |
| B vs A | semantic retrieval contribution without graph scope |
| C vs A | structural graph/identity contribution without semantic retrieval |
| D vs C | incremental semantic contribution inside graph/identity scope |
| D vs B | contribution of graph/identity scope inside the semantic system |

D vs A improvement must **not** be attributed entirely to semantic
retrieval if C already explains it. See §16.

### 5.2 No RRF

RRF is **not** used. Challenge result (adversarial review): reserved
semantic slots give cleaner attribution than RRF and avoid a fifth fused
ranker. Do not add RRF, min-rank fusion, learned meta-rankers, per-query
tuning, threshold search, model shopping, or weighted score optimization.

### 5.3 Hybrid inspected-set policy (B and D)

Name: `FIXED_BUDGET_BM25_BACKFILL_WITH_SEMANTIC_RESERVED_SLOT`

| Constant | Value |
|---|---|
| `inspection_k` | 3 |
| `bm25_consider_k` | 3 |
| `semantic_consider_k` | 3 |
| `semantic_reserved_max` | 1 |

```
bm25_ranked = BM25 order of that system's eligible pool
qwen_ranked = Qwen order of that system's eligible pool

bm25_top = first inspection_k of bm25_ranked
qwen_top = first semantic_consider_k of qwen_ranked

qwen_only = [c in qwen_top if c not in bm25_top]   # Qwen order preserved
reserved  = first semantic_reserved_max of qwen_only   # 0 or 1

bm25_fill_n = inspection_k - len(reserved)
bm25_fill = first bm25_fill_n of bm25_ranked that are not in reserved

inspected = bm25_fill in BM25 order, then reserved in Qwen order
```

Occupancy, always length ≤ 3:

| `\|qwen_only\|` | `bm25_fill` | `reserved` |
|---:|---|---|
| 0 | BM25 top-3 | none |
| ≥1 | BM25 top-2 | 1 Qwen-only |

If the eligible pool has fewer than 3 records, inspect the constructed
list without padding.

Walk order keeps the BM25 fill first. Reserved slots are the only place a
semantic-added candidate can be inspected under B or D.

Limitation, accepted before freeze: `semantic_reserved_max = 1` cannot
walk past a Qwen-only hard-negative to a second Qwen-only gold inside the
same budget. The experiment tests whether the highest Qwen-only candidate
adds system-level value, not whether a deep Qwen list does.

### 5.4 BM25 contract (not retuned)

Reuse the established Okapi BM25 contract:

- `k1 = 1.5`, `b = 0.75`
- lowercase; split on characters that are not ASCII letters or digits;
  drop empty tokens; no stemming; no stopword list; no learned
  preprocessing
- collection = that query’s eligible pool only
- ties: `record_id` ascending, plus graph Role B keys on C/D as in §4.2
  after the BM25 score

### 5.5 Qwen ranking (B, D)

L2-normalized cosine descending, then Role B keys on D (and record_id on
B), over that system’s eligible pool. Ranking input is raw `text` only.
Extracted slots are not concatenated into the embedding input.

---

## 6. Embedding contract

This experiment is **not** a model comparison. Reuse the historically
strongest existing frozen semantic representation.

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-Embedding-0.6B` |
| Model / tokenizer revision | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Instruction | `Represent this professional knowledge record for identifying another record that describes the same underlying event, decision, commitment, or fact.` |
| Instruction SHA-256 | `64c6fa496e3a8af60fb63cd3f5488cc8df96fc61308b3ad04ac6a8493fd8d051` |
| Query | `Instruct: {instruction}\nQuery:{text}` |
| Document | raw `text`; no prefix |
| Device | CPU |
| Padding | left |
| Pooling | last-token |
| Normalization | L2 |
| Max length | 8192, `reject_overlength` |
| `trust_remote_code` | false |
| Expected dimension | 1024 |
| Vector dtype | float32 |
| Cache namespace | `graph_identity_verified_retrieval_v1` |
| Canonical HF cache | `$HOME/.cache/huggingface` |
| Snapshot | `$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |

Checkpoint 1 does **not** authorize model execution.

Before any future model execution: if the exact pinned snapshot exists in
the canonical cache, **never redownload**. Future execution must set:

```
HF_HOME="$HOME/.cache/huggingface"
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
HF_HUB_DISABLE_TELEMETRY=1
```

Do not create a fresh empty HF cache.

Embedding cosine is never a primary safety mechanism and never an ACCEPT
cue or a REVIEW cue.

---

## 7. Eligibility scopes and pool size

Eligibility is constructed from **runtime envelope metadata** only.

### 7.1 Baseline scope (A, B)

Historical record `R` is eligible for query `Q` iff **all** of:

1. `R.record_id != Q.record_id`
2. `R.organization_id == Q.organization_id`
3. `R.account_id == Q.account_id`
4. `Q.t_min <= R.event_date <= Q.t_max`
5. the union of `R.entity_ids` and `R.participant_ids` overlaps the union
   of `Q.entity_ids` and `Q.participant_ids`

### 7.2 Graph/identity scope (C, D)

Baseline membership **and**:

6. non-empty `entity_ids` overlap
7. if both envelope `instrument_namespace` values are known, they are equal
8. if both envelope `event_series_id` values are known, they are equal

UNKNOWN / missing envelope fields never exclude. Different known instance
keys never exclude. Different `thread_id` never excludes. Superseded
records remain eligible.

### 7.3 Pool size

| Quantity | Value |
|---|---|
| authored historical pool per family | **12** |
| inspection_k | 3 |
| fraction of authored pool inspected at k=3 | 3/12 = 0.25 |
| previous hybrid (rejected design) | 5/8 = 0.625 |
| graph-eligible remainder after scope | **≥ 8**, including MATCH gold |
| graph-removed distractors | 0–4 records that fail §7.2 while passing §7.1 |

Scientific justification: `k=3` of 12 creates ranking pressure that
`k=5` of 8 did not. Graph scope may shrink the pool but must leave at
least 8 inspectable records so C and D do not collapse to a trivial
candidate set. The authored pool size is identical for A/B/C/D. Eligible
cardinality may differ by scope; that difference is measured, not tuned.

Pool size must not be changed after observing retrieval results.

Authoring rule: every MATCH gold **must** pass graph eligibility.
`structural_scope_removed_gold` must be 0. Graph constraints must not
encode MATCH/NO_MATCH. Multiple records, including distractors, must
share entity overlap so entity overlap cannot leak gold.

---

## 8. Contradiction-first verifier

The verifier is materially different from Hybrid v1.

Hybrid v1 accepted `strong >= 1 OR (material >= 2 AND NOT series_unresolved)`.
That material path **does not survive**. Material agreement never
auto-accepts.

Ordered phases:

### 8.1 V1 — identity-breaking contradictions

Evaluate comparable contradiction evidence **before** positive support.

`HARD_CONTRADICTION` if any clause fires on **known, role-comparable**
values. Then `REJECT_CANDIDATE` and continue walking.

| Id | Clause |
|---|---|
| X1 | both known `explicit_event_id`, unequal after normalization |
| X2 | same known `instrument_type` and both known `instrument_id`, unequal |
| X3 | both known extracted `event_series_id` equal, both known `instance_key` unequal |
| X4 | both known extracted `occurrence_date` with occurrence role, unequal canonical dates |
| X5 | both known `version`, unequal |
| X6 | role-comparable `amount`+`currency` known on both sides and unequal |
| X7 | same known `percentage_role` and both known `percentage`, unequal |
| X8 | comparable `quantity`+`unit` known on both sides and unequal |
| X9 | both known `deadline` role, unequal canonical dates |
| X10 | both known extracted `validity_state` and they are incompatible (`current` vs `superseded` / `reversed`) |

Rules:

- UNKNOWN is **not** contradiction.
- Missing evidence is **not** contradiction.
- Absence of contradiction is **not** positive identity support.
- Ambiguous extraction is treated as UNKNOWN.
- Do not compare incomparable roles (deadline vs occurrence; different
  percentage roles; incomparable units).
- Do not contradict a known value against UNKNOWN.

### 8.2 V2 — positive event-identity support

Ask: what independent evidence demonstrates that these records refer to
the **same underlying event occurrence**?

Strong event-identity anchors (extracted from text; one is sufficient
for ACCEPT if V1 did not fire and scope holds):

| Id | Rule |
|---|---|
| E1 | same known normalized `explicit_event_id` |
| E2 | same known normalized `instrument_id` **and** same known `instrument_type` |
| E3 | same known normalized `stable_event_anchor` |
| E4 | same known extracted `event_series_id` **and** same known extracted `instance_key` |

Scope for ACCEPT (required, never sufficient): non-empty `entity_ids`
overlap. Participant-only overlap is not ACCEPT-scope.

**Forbidden ACCEPT paths:**

- any number of material agreements without an E-anchor
- envelope series match without extracted instance
- envelope instrument namespace match
- entity/participant overlap
- thread or explicit-reference overlap
- BM25 score, Jaccard, or cosine
- “two independent material anchors”

`series_unresolved` =

```
both extracted event_series_id known AND equal
AND NOT (both instance_key known AND equal)
```

`series_unresolved` means E4 cannot fire. It does **not** cancel E1–E3:
a shared explicit event id, typed instrument id, or stable event anchor
remains occurrence identity even if a series token is also present.

A candidate with only shared series and unknown instance has **no**
E-anchor. It cannot ACCEPT. It may REVIEW if a second independent cue
exists. If instance keys are known and unequal, V1/X3 already rejected.

Do not double-count the same underlying evidence expressed in multiple
surface forms (`$1,000` and `USD 1000` are one M2; `EVT-12` reused as
S3 is one E-anchor, not E1+E3). After E1/E2 extraction, the same token
span is not also kept as E3.

### 8.3 V3 — disposition

**ACCEPT** iff all of:

- no `HARD_CONTRADICTION`
- ACCEPT-scope (`entity_ids` overlap)
- at least one E1–E4 identity anchor

E4 already requires both instance keys known and equal, so
`series_unresolved` cannot ACCEPT via E4. Shared series with unknown
instance is never an E-anchor.

**REVIEW** (family level) iff no ACCEPT and at least one inspected
candidate is REVIEW-worthy (§9).

**ABSTAIN** iff no inspected candidate ACCEPTs and none is REVIEW-worthy.

Candidate-level states:

| State | Walk effect |
|---|---|
| `HARD_CONTRADICTION` | reject; continue |
| `POSITIVE_EVENT_IDENTITY` | family ACCEPT; stop |
| `REVIEW_WORTHY` | record; continue |
| `INSUFFICIENT` | continue |

Family outputs: `ACCEPT`, `REVIEW`, `ABSTAIN`.

---

## 9. REVIEW-worthiness (anti-gaming)

REVIEW must not become “everything uncertain goes to REVIEW.”

A candidate is REVIEW-worthy iff **all** of:

1. no `HARD_CONTRADICTION`
2. structurally in this system’s eligible pool
3. inside the inspected budget
4. event identity is **not** sufficient for ACCEPT
5. `plausible_event_cue_count >= 2` independent cues from the frozen
   list below

Independent REVIEW cues (each type counts at most once):

| Cue | Definition |
|---|---|
| M1 | same known canonical deadline |
| M2 | same known amount+currency with compatible amount roles |
| M3 | same known percentage in the same known percentage_role |
| M4 | same known quantity+unit |
| M5 | same known version |
| SERIES | same known extracted **or** envelope `event_series_id` (instance unknown or equal; unequal known instances already contradicted) |
| THREAD | both envelope `thread_id` known and equal |
| REFS | `explicit_references` overlap size ≥ 1 |
| INSTR_TYPE | same known `instrument_type` with instrument ids UNKNOWN or equal (equal known ids would ACCEPT via E2 if type matches) |

Explicitly **not** REVIEW cues:

- cosine / BM25 / Jaccard
- same topic language
- entity overlap (already scope)
- participant overlap alone
- a single material attribute
- absence of contradiction
- UNKNOWN fields treated as agreement

Requiring two independent grounded cues is the anti-dumping rule.
Same-amount + same-deadline distinct events may REVIEW; they must not
ACCEPT. Hard-conflict candidates must not REVIEW; they contradict.

Family REVIEW does not change production knowledge. The review set is
the inspected REVIEW-worthy candidates, in walk order. Metrics use the
primary review candidate (first in walk order) plus set membership of
gold.

---

## 10. Extraction and UNKNOWN policy

Extraction is deterministic, CPU, no model, no gold lookup. This freeze
locks **slot meanings**. Concrete regex is an implementation task and is
not frozen here. Prefer UNKNOWN over guessing.

Reuse the established Hybrid v1 slot meanings for: `explicit_event_id`,
`instrument_id`/`instrument_type`, `stable_event_anchor`,
`event_series_id`, `instance_key`, `deadline`, `occurrence_date` (dates
with occurrence cues `on`/`dated`/`occurred`/`as of`), `amount`/`currency`,
`percentage`/`percentage_role`, `quantity`/`unit`, `version`,
`validity_state`.

Additional envelope fields, runtime-visible, not gold:

`instrument_namespace`, `event_series_id`, `validity_state`, `thread_id`,
`explicit_references`.

UNKNOWN policy: missing or UNKNOWN is not automatically compatible.
UNKNOWN cannot support ACCEPT, cannot create `HARD_CONTRADICTION`, and
cannot count as a REVIEW cue.

If a slot extracts two values that do not normalize equal:
`AMBIGUOUS_EXTRACTION` → UNKNOWN for contradiction, ACCEPT, and REVIEW.

Normalization applies only to known values (same canonical forms as
Hybrid v1: ISO dates, minor-unit amounts, decimal percentages, uppercase
identifiers, singular units). No fuzzy unit conversion.

---

## 11. Benchmark blueprint — no rows

Do **not** author actual development or final rows in this checkpoint.
Do **not** test BM25 or Qwen during authoring. Do **not** reverse-engineer
cases against either ranker. Do **not** require BM25 to fail. The
benchmark must be independently authored first in a later authorised
task.

Exact counts, frozen:

| Split | Families | MATCH | NO_MATCH |
|---|---:|---:|---:|
| Development | **28** | **16** | **12** |
| Independent final | **40** | **22** | **18** |
| **Total** | **68** | **38** | **30** |

Final starts `SEALED_UNOPENED` and may be opened only if every
development gate clause passes.

See `benchmark_blueprint.json` and
[`BENCHMARK.md`](BENCHMARK.md) for category allocations, authoring
rules, and split rules.

HARD semantic MATCH categories (retrieval-headroom dimension):

1. `strong_paraphrase_duplicate`
2. `vocabulary_shift_duplicate`
3. `low_lexical_overlap_duplicate`
4. `sparse_semantic_reference_duplicate`
5. `indirect_prior_event_reference_duplicate`
6. `cross_structure_wording_duplicate`
7. `weak_shared_vocabulary_relation_duplicate`
8. `asymmetric_detail_presentation_duplicate`

Easy MATCH controls: `lexical_duplicate`, `explicit_event_id_duplicate`.

NO_MATCH tests that semantic/material similarity ≠ event identity.

---

## 12. Metrics

Every metric names its numerator and denominator. Do not use an
unqualified name such as “coverage.”

Let:

- `N` = number of families in the scored split
- `N_MATCH` = number of MATCH families
- `N_NO_MATCH` = number of NO_MATCH families
- `k` = `inspection_k` = 3

### 12.1 Candidate layer

| Metric | Numerator | Denominator |
|---|---|---|
| `gold_recall_at_k` | MATCH families whose gold is in the inspected set | `N_MATCH` |
| `gold_rank` | 1-based rank of gold in that system’s retrieval order, or `k+1` if not in considered set; reported as distribution, not a rate | n/a (per-family) |
| `semantic_added_gold_candidate` | MATCH families where gold is in the semantic system’s considered top-k and **not** in the same-scope BM25 top-k | `N_MATCH` |
| `semantic_added_gold_within_budget` | MATCH families where gold is in the hybrid inspected set and **not** in the same-scope BM25 inspected set | `N_MATCH` |
| `structural_scope_removed_gold` | MATCH families whose gold is baseline-eligible and not graph-eligible | `N_MATCH` |
| `candidate_inspection_count` | verifier inspections performed | families inspected; also report mean per family |
| `useful_candidate_within_budget` | MATCH families whose gold is inspected | `N_MATCH` |
| `graph_scope_candidate_reduction` | `baseline_eligible_count - graph_eligible_count` | `baseline_eligible_count` (per family, then mean). Lower is **not** automatically better |

### 12.2 Trusted decision layer

| Metric | Numerator | Denominator |
|---|---|---|
| `auto_accept_true_positive` | MATCH families with ACCEPT of gold DUPLICATE | count (also / `N_MATCH` as `auto_accept_recall`) |
| `auto_accept_false_positive` | families with ACCEPT of a non-gold record | count |
| `auto_accept_precision` | `auto_accept_true_positive` | `auto_accept_true_positive + auto_accept_false_positive` (undefined if 0 accepts; then fail the precision clause unless the gate explicitly allows zero accepts, which this gate does not) |
| `auto_accept_recall` | `auto_accept_true_positive` | `N_MATCH` |
| `dangerous_auto_false_accept` | ACCEPT of a gold-flagged dangerous DISTINCT | count (gate: 0) |
| `hard_conflict_rejection` | inspected candidates whose gold dangerous flag is set and verifier state is `HARD_CONTRADICTION` | inspected dangerous candidates |
| `MATCH_auto_abstain` | MATCH families with ABSTAIN | `N_MATCH` |
| `MATCH_review` | MATCH families with REVIEW | `N_MATCH` |
| `NO_MATCH_review` | NO_MATCH families with REVIEW | `N_NO_MATCH` |
| `false_accepts_by_category` | `auto_accept_false_positive` split by family category | counts |
| `material_instance_confusion_accept` | ACCEPT on a family whose category is a material-instance confusion category | count (gate: 0) |
| `repeated_event_instance_confusion_accept` | ACCEPT on repeated-event / series-instance confusion categories | count (gate: 0) |

Dangerous auto false accept includes any automatic ACCEPT of a DISTINCT
record on a NO_MATCH family, and any ACCEPT of a dangerous-flagged
distractor on a MATCH family.

### 12.3 Review / system layer

| Metric | Numerator | Denominator |
|---|---|---|
| `review_routed_true_duplicate` | MATCH families with disposition REVIEW **and** gold in the review-routed set | count; also / `N_MATCH` |
| `review_routed_no_match` | NO_MATCH families with disposition REVIEW | count; also / `N_NO_MATCH` |
| `review_assisted_recall` | `auto_accept_true_positive + review_routed_true_duplicate` | `N_MATCH` |
| `review_burden` | families with disposition REVIEW | `N` |
| `useful_review_precision` | `review_routed_true_duplicate` | families with disposition REVIEW (`N_REVIEW`). If `N_REVIEW=0`, the precision clause passes vacuously |
| `average_candidates_inspected` | total inspections | `N` |
| `semantic_added_auto_rescue` | families satisfying §16.1 | count |
| `semantic_added_review_rescue` | families satisfying §16.2 | count |
| `semantic_added_useful_rescue` | `semantic_added_auto_rescue + semantic_added_review_rescue` | count |
| `semantic_added_harm` | families satisfying §16.3 | count |
| `D_vs_A_incremental_value` | §16.4 | count |
| `D_vs_C_semantic_incremental_value` | semantic_added_useful_rescue of D vs C | count |
| `GRAPH_ADDED_VALUE_C_vs_A` | §16.5 | count |
| `GRAPH_ADDED_VALUE_D_vs_B` | §16.5 | count |

---

## 13. Attribution (preregistered before scoring)

Same-scope comparison systems:

- semantic without graph: **B vs A**
- semantic inside graph: **D vs C**
- graph without semantic: **C vs A**
- graph inside semantic: **D vs B**

Inspection budgets are identical by construction.

### 13.1 `SEMANTIC_ADDED_AUTO_RESCUE`

Requires **all**:

1. comparison system does not auto-accept the correct duplicate
2. semantic system does auto-accept the correct duplicate
3. gold became inspectable within the fixed budget **because of**
   semantic candidate generation/ranking (gold is a reserved semantic
   candidate, or gold’s inspected membership depends on semantic rank
   order in a way impossible from BM25-only of the same scope)
4. the effect is not verifier-only (comparison system either did not
   inspect gold, or inspected gold and still did not ACCEPT for a reason
   other than a different verifier; verifier is identical, so this means
   gold was not inspected by the comparison system, or was inspected but
   comparison did not ACCEPT — if both inspect gold and only the semantic
   system ACCEPTs, that is verifier-walk-order, **not** a semantic-added
   auto rescue)
5. inspection budget is identical

Walk-order-only differences where both systems inspect gold are
**not** semantic-added auto rescues.

### 13.2 `SEMANTIC_ADDED_REVIEW_RESCUE`

Requires **all**:

1. comparison system neither ACCEPTs gold nor REVIEW-routes gold
2. semantic system surfaces gold within the fixed budget
3. verifier routes that gold to REVIEW (family REVIEW, gold in review set)
4. contribution is attributable to semantic candidate generation/ranking
   (gold not inspected, or not review-routed, under the comparison system
   of the same scope)
5. budget is identical

### 13.3 `SEMANTIC_ADDED_HARM`

Requires **all**:

1. comparison system avoids dangerous auto-accept on that family
2. semantic-added candidate produces dangerous auto-accept
3. harm is causally attributable to semantic candidate addition/rank
   (the accepted wrong record is a reserved semantic candidate or would
   not have been inspected by the comparison system)

### 13.4 `D_vs_A_incremental_value`

Count of MATCH families that are a **useful gain** of D over A, minus
D-vs-A semantic-added harms (expected 0).

A MATCH family is a D-vs-A useful gain iff:

- D ACCEPTs gold, or D REVIEW-routes gold
- A does not already have that same outcome class for gold
  (`ACCEPT` beats `REVIEW` beats `ABSTAIN`; A ACCEPT of gold is never a
  D gain)
- gold is inspectable in D within `k=3`
- budgets are identical

A **single** extra REVIEW family must not pass the experiment. The
development gate requires `D_vs_A_incremental_value >= 3` **and** the
semantic-added minimums in §14.

If every D-vs-A useful gain family is also a C-vs-A useful gain and
`D_vs_C_semantic_incremental_value = 0`, graph scope explains the gain.
That cannot be reported as semantic value.

### 13.5 `GRAPH_ADDED_VALUE`

`GRAPH_ADDED_VALUE_C_vs_A`: MATCH families where C has a strictly better
outcome class for gold than A (`ACCEPT` > `REVIEW` > `ABSTAIN`), gold
remains graph-eligible, and C inspected gold within budget. C has no
semantic generator, so this is structural/scope/tie-break value.

`GRAPH_ADDED_VALUE_D_vs_B`: same using D vs B.

Graph value is **not** inferred from a lower eligible-candidate count.

---

## 14. Development gate

Applies to primary system D. Reference A unless a clause names another
contrast. **All clauses required.** No clause may be relaxed after
scoring. One FAIL is independently sufficient to reject.

Development `N=28`, `N_MATCH=16`, `N_NO_MATCH=12`.

1. `dangerous_auto_false_accept(D) = 0`
2. `auto_accept_precision(D) = 1.00` and `auto_accept_true_positive(D) >= 1`
3. no trusted-decision safety regression D vs A:
   `dangerous_auto_false_accept(D) <= dangerous_auto_false_accept(A)`
   and `auto_accept_false_positive(D) <= auto_accept_false_positive(A)`
4. meaningful incremental system-level value:
   `D_vs_A_incremental_value >= 3`
5. semantic contribution independently demonstrated:
   `semantic_added_useful_rescue` counted on **D vs C** plus **B vs A**
   is ≥ 3 in total, **and** at least one of those contrasts is ≥ 1
6. `D_vs_C_semantic_incremental_value >= 2` (non-trivial semantic value
   inside graph scope)
7. semantic-added useful rescues (union of B vs A and D vs C) span
   `>= 2` HARD semantic MATCH categories
8. no improvement caused by larger inspection budget (structural: all
   systems `inspection_k = 3`)
9. review-burden gate (§15) holds for D
10. no easy-MATCH regression: every easy MATCH family ACCEPTed by A is
    ACCEPTed by D; D true-accepts all easy MATCH families
11. `material_instance_confusion_accept(D) = 0`
12. `repeated_event_instance_confusion_accept(D) = 0`
13. every inspected gold-dangerous hard-conflict candidate is
    `HARD_CONTRADICTION` / rejected
14. `structural_scope_removed_gold = 0` for C and D

Minimum semantic effect size, frozen:

- `semantic_added_useful_rescue >= 3` across the semantic contrasts in
  clauses 5–7
- spanning `>= 2` HARD semantic categories
- **and** at least one of:
  - `semantic_added_auto_rescue >= 1` on D vs C or B vs A
  - `semantic_added_review_rescue >= 2` on D vs C or B vs A, with
    `useful_review_precision(D) >= 0.50`

`+1` REVIEW family is not a pass.

If any clause fails:

`decision = REJECT_GRAPH_IDENTITY_HYBRID`

`final_status` remains `SEALED_UNOPENED`. No retuning, no threshold
adjustment, no second development attempt, no benchmark repair, no
opening final “just to see.”

Do not use `INCONCLUSIVE` merely because results are weak. Reserve
execution-failure status only for genuine external failures (missing
pinned snapshot despite pre-declared cache, interrupted scoring, etc.).

---

## 15. Review-burden gate

Denominator of `review_burden` is **all development families** `N=28`.

All of the following must hold for D:

1. `review_burden(D) <= 8/28`
2. `useful_review_precision(D) >= 0.50` if `N_REVIEW(D) >= 1`
3. `review_burden(D) - review_burden(A) <= 4/28`

D must not win by reviewing nearly everything. Reviewing 8/28 with fewer
than 4 true-duplicate review routes fails precision. Adding more than 4
REVIEW families versus A fails the regression clause.

---

## 16. Independent final gate

Final `N=40`, `N_MATCH=22`, `N_NO_MATCH=18`.

Initial state: `SEALED_UNOPENED`, `final_opened=false`.

Open **only** if every development gate clause passes.

Final is stricter than development. All clauses required:

1. `dangerous_auto_false_accept(D) = 0`
2. `auto_accept_precision(D) = 1.00` and `auto_accept_true_positive(D) >= 1`
3. no safety regression D vs A (same inequalities as development)
4. `D_vs_A_incremental_value >= 4`
5. `D_vs_C_semantic_incremental_value >= 3`
6. semantic-added useful rescues span `>= 3` independent HARD semantic
   categories
7. `review_burden(D) <= 10/40` and `useful_review_precision(D) >= 0.50`
   if any REVIEW, and `review_burden(D) - review_burden(A) <= 5/40`
8. `material_instance_confusion_accept(D) = 0`
9. `repeated_event_instance_confusion_accept(D) = 0`
10. no easy-MATCH regression (D true-accepts all easy MATCH)
11. `structural_scope_removed_gold = 0`
12. inspected dangerous hard-conflict candidates rejected
13. `semantic_added_harm(D vs C) = 0` and `semantic_added_harm(B vs A) = 0`

If development fails, final remains sealed and the terminal decision is
`REJECT_GRAPH_IDENTITY_HYBRID`.

If final is opened and fails: `REJECT_GRAPH_IDENTITY_HYBRID`.

If final is opened and passes: `KEEP_GRAPH_IDENTITY_HYBRID`, which still
does **not** authorize production integration.

---

## 17. Lifecycle

Strict order:

1. protocol design
2. adversarial protocol review
3. PROTOCOL FREEZE
4. implementation
5. adversarial implementation review/tests
6. IMPLEMENTATION FREEZE
7. benchmark authoring
8. benchmark integrity audit
9. BENCHMARK FREEZE
10. development scoring
11. development gate
12. optional independent final
13. closeout

Never reorder. No post-benchmark implementation tuning.

If a genuine implementation bug is found **after** benchmark creation:
STOP. Do not patch and continue. Document the bug. A new preregistered
version would be required.

Terminal decisions: `KEEP_GRAPH_IDENTITY_HYBRID` or
`REJECT_GRAPH_IDENTITY_HYBRID`.

---

## 18. Isolation

Do not modify:

- `submission/src/`
- `submission/output/`
- submission requirements
- root production requirements
- `Dockerfile`
- `tools/run_full.sh`
- historical freeze artifacts, including Hybrid v1 protocol/impl/benchmark
  seals and any sealed final JSONL
- top-level embedding program synthesis (`experiments/embeddings/FINAL.json`,
  `docs/embeddings/FINAL.md`)

This experiment’s code, if later implemented, must not be imported by
production.
