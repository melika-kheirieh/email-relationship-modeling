# Hybrid Verified Semantic Deduplication — protocol

**Status:** `PROTOCOL_FROZEN_IMPLEMENTATION_NOT_STARTED`

| Artifact status | Value |
|---|---|
| `protocol_status` | `PROTOCOL_FROZEN_IMPLEMENTATION_NOT_STARTED` |
| `benchmark_status` | `NOT_CREATED` |
| `development_status` | `NOT_SCORED` |
| `final_status` | `NOT_CREATED` |

**Experiment id:** `verified_semantic_deduplication_v1`

This document is the frozen human-readable protocol. Implementation,
benchmark rows, and scoring are later authorised tasks. They may not
redefine slot meanings, the P6 budget, the acceptance rule, or either gate.

Canonical machine-readable freeze:

[`experiments/embeddings/hybrid/verified_semantic_deduplication/protocol.json`](../../../../experiments/embeddings/hybrid/verified_semantic_deduplication/protocol.json)

SHA-256 of `protocol.json`:

[`PROTOCOL_SHA256.txt`](../../../../experiments/embeddings/hybrid/verified_semantic_deduplication/PROTOCOL_SHA256.txt)

`protocol_draft.json` is withdrawn. There is exactly one canonical
machine-readable protocol.

Future implementation / test paths (not created in this freeze):

- `experiments/embeddings/hybrid/verified_semantic_deduplication/` source
- `tests/embeddings/hybrid/`

Base HEAD this freeze is designed against:
`c299324f400a7292188ef0f050cae4ffda8f62c7` on
`experiment/hybrid-semantic-verification-v1`.

---

## 1. Research question

Does adding embedding-based semantic candidate generation to a deterministic
verification pipeline improve end-to-end duplicate recall / coverage over the
best non-embedding baseline while preserving trusted-decision precision and
safety?

This is **not** a test of whether embeddings can independently determine
identity.

| Role | Authority |
|---|---|
| Embedding / BM25 / lexical retrieval | candidate discovery and ranking only |
| Deterministic verifier | trusted ACCEPT / REJECT / ABSTAIN |

A later `KEEP_HYBRID` would mean: embedding candidate generation produced
meaningful incremental recall/coverage inside this verified architecture
without compromising trusted precision or safety. It would **not** authorize
production integration.

---

## 2. Relationship to prior evidence

Do not frame Semantic Deduplication v1, Semantic Linking v1, Evidence
Retrieval v1, or the closed semantic-decision program as “embeddings
failed.”

The established published development evidence is:

- meaningful semantic signal existed, including under the frozen Qwen
  deduplication representation
- standalone / candidate-only decision behavior was not reliable enough for
  trusted integration
- Semantic Deduplication v1 in particular showed MATCH-side ranking gains
  and pairwise preference gains over BM25, but unsafe top-1 pressure on
  NO-MATCH controls and repeated material-instance confusion (deadline,
  quantity, percentage, repeated-event instance)

That ranking-only experiment evaluated top-1 / first-duplicate rank as if it
were a decision. Several published development failures were of the form:
wrong material instance at rank 1, true duplicate still inside a small
top-k.

This experiment asks the remaining architectural question:

Can deterministic verification retain semantic candidate-generation gains
while removing unsafe decisions?

It is a new independent experiment. It is not Dedup v2 of ranking-only
metrics. It must not reuse, inspect, or paraphrase any existing sealed
final. Already-published **development failure categories** may motivate
benchmark design; specific prior stories, texts, and IDs must not be copied.

---

## 3. Architecture

```
incoming record envelope + raw text
        ↓
deterministic eligibility scope
        ↓
candidate generation / ranking   ← embedding lives only here
        ↓
fixed-budget inspection list (length ≤ inspection_k)
        ↓
deterministic extraction from raw text
        ↓
deterministic evidence + material-attribute verification
        ↓
ACCEPT VERIFIED DUPLICATE
   or REJECT CONTRADICTION (candidate-level; continue)
   or ABSTAIN (list exhausted or never verified)
```

Embedding must never:

- decide that two records are duplicates
- merge records
- override identity, permissions, temporal constraints, or numerical /
  version / instance differences
- establish trusted knowledge or relationship edges
- mutate production state

No embedding similarity threshold is a primary safety mechanism.

Gold labels and gold structured attributes never enter this pipeline.

### 3.1 Inspection procedure (frozen)

Do **not** evaluate top-1 similarity as the decision.

For each system’s inspected list of length `≤ inspection_k`:

1. Inspect candidates in the system’s frozen walk order.
2. The verifier evaluates each inspected candidate independently from
   runtime inputs only (Section 7).
3. `HARD_CONTRADICTION` → reject that candidate and continue.
4. Acceptance rule in §7.6 holds → `ACCEPT_VERIFIED_DUPLICATE` and stop.
5. No hard contradiction but insufficient evidence → do not trust;
   continue to the next candidate.
6. If no inspected candidate verifies → family-level `ABSTAIN`.

Insufficient evidence never accepts. Absence of contradiction is not proof
of identity.

If several candidates would verify, accept the first in walk order. Do not
merge. Do not continue after the first accept.

`inspection_k = 5` for **all four** systems. That is the shared maximum
number of verifier inspections. `k=3` is reported as a diagnostic only and
is not gated.

Rationale for `k=5`: large enough to walk past one hard-negative and still
reach a nearby true duplicate; small enough to keep verifier cost bounded.
Published Dedup v1 development MATCH had Qwen Recall@5 = 1.000 and BM25
Recall@5 = 0.889, with the published semantic miss outside BM25 top-5.

---

## 4. Systems / ablation

Four end-to-end systems. All four share:

- the same deterministic eligibility pool
- the same verifier
- the same `inspection_k = 5`
- the same runtime envelope fields
- the same deterministic extractor
- the same labels (evaluation-only; never used for ranking or verification)

They differ only in how the inspected list of size ≤ 5 is constructed.

| Id | System | Inspected set | Max inspections |
|---|---|---|---:|
| A | `DETERMINISTIC_ONLY_VERIFIED` | deterministic ranker top-5 | 5 |
| B | `BM25_VERIFIED` | BM25 top-5 | 5 |
| C | `QWEN_VERIFIED` | Qwen top-5 | 5 |
| D | `BM25_QWEN_UNION_VERIFIED` | fixed-budget mix of BM25 and Qwen-only, length ≤ 5 | 5 |

### 4.1 Primary comparison

**Primary:** `BM25_QWEN_UNION_VERIFIED` vs `BM25_VERIFIED`.

That isolates the incremental value of embeddings over a strong
non-embedding retrieval baseline, with verification, eligibility, extractor,
and inspection budget held fixed.

`DETERMINISTIC_ONLY_VERIFIED` and `QWEN_VERIFIED` are reported ablations.
They are not the development-opening contrast.

### 4.2 Do not use RRF

RRF is **not** a primary hybrid. Previous candidate-generation experiments
did not show consistent enough incremental benefit from RRF to justify that
complexity here.

Do not use RRF, min-rank fusion, or a longer union list to “fix” inspection
budget. A post-hoc min-rank walk may be logged as an ungated diagnostic
only. It must not retune gates.

### 4.3 Invalid draft policy (withdrawn)

The previous draft constructed:

```
BM25 top-5, then Qwen-only remainder
```

and also set `inspection_k = 5`. That is invalid: the BM25 prefix already
consumes the entire inspection budget, so Qwen-only candidates are never
inspected. Hybrid then cannot add semantic recall. That policy is
**withdrawn**.

### 4.4 Candidate-budget policies compared

All policies below are label-free, query-untuned, and frozen. Each inspects
at most 5 candidates.

| Policy | Inspected set when 2+ Qwen-only exist | Embedding opportunity | BM25 coverage kept | Verdict |
|---|---|---|---|---|
| P0 withdrawn: BM25 top-5 then Qwen remainder, inspect 5 | BM25 top-5 only | none | full BM25 top-5 | invalid |
| P1 inspect union of BM25 top-5 and Qwen top-5 (5–10) | up to 10 | yes | full | unfair extra budget vs B |
| P2 BM25 top-4 + 1 Qwen-only | 4+1 | too thin to walk past one Qwen hard-negative | high | rejected |
| P3 BM25 top-2 + 3 Qwen-only | 2+3 | high | too little BM25 prefix | rejected |
| P4 interleave BM25/Qwen unique until 5 | variable | yes | variable | rejected: more complex, harder to attribute |
| P5 RRF or min-rank top-5 | fused 5 | mixed | mixed | rejected: RRF not primary |
| **P6 reserved Qwen-only slots with BM25 backfill** | **3+2 when 2 Qwen-only exist; 4+1 or 5+0 otherwise** | **2 slots, enough to reject one Qwen hard-negative then accept gold** | **BM25 prefix grows when embeddings add nothing** | **selected** |

P2 is too thin for the published failure pattern (Qwen wrong-instance at
rank 1, gold at rank 2). P3 sacrifices BM25 ranks 3–5, which is more
lexical coverage than this experiment should give up. P6 is the simplest
policy that gives embeddings a genuine reserved opportunity while keeping
the inspection budget identical to BM25_VERIFIED.

### 4.5 Selected hybrid policy (frozen)

Name: `FIXED_BUDGET_BM25_BACKFILL_WITH_QWEN_RESERVED_SLOTS`

Constants, identical for every query:

| Constant | Value |
|---|---|
| `inspection_k` | 5 |
| `bm25_consider_k` | 5 |
| `qwen_consider_k` | 5 |
| `qwen_reserved_max` | 2 |

**Ranking, with deterministic ties:**

- BM25: score descending, then `record_id` ascending (UTF-8 lexicographic).
- Qwen: L2-normalized cosine descending, then `record_id` ascending.
- Deterministic-only: shared extracted-identifier count descending, then
  token Jaccard descending, then `record_id` ascending.

No gold label, category, or evaluation slot may affect order.

**Hybrid inspected-set construction:**

```
bm25_ranked = BM25 order of the eligibility pool
qwen_ranked = Qwen order of the eligibility pool

bm25_top = first inspection_k of bm25_ranked          # BM25_VERIFIED set
qwen_top = first qwen_consider_k of qwen_ranked       # Qwen candidate set

qwen_only = [c in qwen_top if c not in bm25_top]      # Qwen order preserved
reserved  = first qwen_reserved_max of qwen_only      # 0, 1, or 2

bm25_fill_n = inspection_k - len(reserved)
bm25_fill = first bm25_fill_n of bm25_ranked that are not in reserved

inspected = bm25_fill in BM25 order, then reserved in Qwen order
```

Worked occupancy, always length ≤ 5:

| `\|qwen_only\|` | `bm25_fill` | `reserved` | Inspected length |
|---:|---:|---:|---:|
| 0 | BM25 top-5 | none | 5 |
| 1 | BM25 top-4 | 1 Qwen-only | 5 |
| ≥2 | BM25 top-3 | highest 2 Qwen-only | 5 |

If the eligibility pool has fewer than 5 records, inspect the entire
constructed list (length `< 5`). Do not pad.

This is not 3+2 on every query. 3+2 is the occupancy **when embeddings
actually propose two BM25-misses inside Qwen top-5**. When they do not,
the unused reserve is given back to BM25 so hybrid does not arbitrarily
drop lexical coverage.

Walk order keeps the BM25 fill first. If a verifiable duplicate is already
in that fill, hybrid accepts it without consulting reserved Qwen-only
slots. Reserved slots are the only place an embedding-added candidate can
be accepted.

### 4.6 Exact inspection budget for A / B / C / D

| System | Candidate set used for allocation | Inspected walk | Max verifier calls |
|---|---|---|---:|
| A `DETERMINISTIC_ONLY_VERIFIED` | deterministic ranker over the eligibility pool | top-5 in deterministic order | 5 |
| B `BM25_VERIFIED` | BM25 ranking | BM25 top-5 | 5 |
| C `QWEN_VERIFIED` | Qwen ranking | Qwen top-5 | 5 |
| D `BM25_QWEN_UNION_VERIFIED` | BM25 top-5 and Qwen top-5 | P6 inspected list, length ≤ 5 | 5 |

Primary comparison B vs D uses the same maximum inspection budget.

### 4.7 `DETERMINISTIC_ONLY_VERIFIED`

Over the eligibility pool, using the **same** runtime extractor as the
verifier (Section 7), never gold identifiers:

1. Candidates sharing at least one normalized extracted instrument / event
   identifier with the query are ranked first, by number of shared
   identifiers, then by token Jaccard, then by `record_id`.
2. Remaining candidates are ranked by token Jaccard on the same lowercase
   ASCII alphanumeric tokens used by BM25, ties by `record_id`.
3. Inspect the top `inspection_k`.

### 4.8 `BM25_VERIFIED`

Reuse the Dedup v1 BM25 contract, not a retuned ranker:

- `k1 = 1.5`, `b = 0.75`
- lowercase; split on characters that are not ASCII letters or digits;
  drop empty tokens; no stemming; no stopword list; no learned
  preprocessing
- BM25 collection = that query’s eligibility pool only
- inspect top `inspection_k` in BM25 rank order; ties by `record_id`
  ascending

### 4.9 `QWEN_VERIFIED`

Frozen Qwen cosine rank of the same pool (Section 5). Inspect top
`inspection_k` in cosine-descending order; ties by `record_id` ascending.

---

## 5. Embedding contract

Do not retune model choice. Reuse the already frozen Qwen deduplication
representation. There is no objective incompatibility with this experiment:
the ranking target is still same-event / same-fact duplicate discovery.

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-Embedding-0.6B` |
| Model / tokenizer revision | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Instruction | `Represent this professional knowledge record for identifying another record that describes the same underlying event, decision, commitment, or fact.` |
| Instruction SHA-256 | `64c6fa496e3a8af60fb63cd3f5488cc8df96fc61308b3ad04ac6a8493fd8d051` |
| Query | `Instruct: {instruction}\nQuery:{text}` |
| Candidate / document | raw `text` only; no `Instruct:` or `Query:` prefix |
| Device | CPU |
| Padding | left |
| Pooling | last-token |
| Normalization | L2 |
| Max length | 8192, `reject_overlength` |
| `trust_remote_code` | false |
| Expected dimension | 1024 |
| Vector dtype | float32 |
| Cache namespace | `verified_semantic_deduplication_v1` |

Ranking sees only the frozen textual `text` field. Extracted verifier slots
are **not** concatenated into the embedding input.

Cache lookup occurs before any model load. `model_download_authorised` is
false unless a later authorised task says otherwise. A 100% cache hit must
not instantiate Qwen.

The cache namespace is experiment-specific so bookkeeping stays isolated
from Dedup v1. The representation string and model revision are reused
byte-for-byte.

---

## 6. Deterministic eligibility scope

Eligibility is constructed from **runtime envelope metadata** only. It must
not use embeddings, BM25 scores, gold labels, scenario category, hidden
semantic interpretation, or evaluation-only slots.

Historical record `R` is eligible for incoming query `Q` iff **all** of:

1. `R.record_id != Q.incoming_record_id`
2. `R.organization_id == Q.organization_id`
3. `R.account_id == Q.account_id`
4. `Q.t_min <= R.event_date <= Q.t_max`
5. the union of `R.entity_ids` and `R.participant_ids` overlaps the union
   of `Q.entity_ids` and `Q.participant_ids`

Proposed pool size: **8 candidates per family**, fixed. That is smaller
than Dedup v1’s 11-wide pools, which is a deliberate 8–12 hour bound:
ranking still has hard negatives, while authoring stays finite.

All four systems use the exact same frozen pool per query.

Envelope fields used here are system-visible routing metadata, not gold
duplicate annotations. They must not encode MATCH/NO_MATCH, gold candidate
ids, or material-conflict flags.

---

## 7. Verifier contract

The verifier is small, explicit, and deterministic. It never sees gold
labels. It never uses embedding cosine as evidence.

### 7.1 Runtime inputs (mandatory isolation)

At runtime the verifier receives **only**:

**A. Envelope metadata genuinely available before evaluation**

For query and candidate, the same fields used for eligibility:

- `record_id`
- `organization_id`, `account_id`
- `entity_ids`, `participant_ids`
- `event_date`
- query window `t_min`, `t_max`
- raw `text`

**B. Deterministic extraction from raw `text`**

The frozen extractor in §7.3 applied independently to query text and
candidate text.

**Forbidden verifier inputs** (evaluation-only; must live in a separate
gold file that the verifier process cannot read):

- `DUPLICATE` / `DISTINCT` / `AMBIGUOUS` labels
- MATCH / NO_MATCH family flags
- gold candidate id
- scenario category
- `dangerous_near_duplicate`
- authored `material_conflict`
- gold structured slots (`gold_deadline`, `gold_amount`, `gold_event_id`,
  `gold_event_type`, `gold_instance_key`, …)
- any field present only to make the verifier succeed

If a later implementation accidentally passes gold into the verifier, the
run is invalid.

Benchmark authoring rule: a runtime record is `envelope + text` only. No
benchmark row may contain verifier-only gold attributes unavailable at
runtime.

### 7.2 Verifier states (per candidate)

| State | Meaning | Walk effect |
|---|---|---|
| `HARD_CONTRADICTION` | both sides have a known typed value in the same semantic role, and after normalization those values are incompatible | reject candidate; continue |
| `POSITIVE_VERIFICATION_EVIDENCE` | the §7.6 acceptance rule holds | `ACCEPT_VERIFIED_DUPLICATE`; stop |
| `UNKNOWN_INSUFFICIENT_EVIDENCE` | no hard contradiction, and §7.6 does not hold | do not trust; continue |

Family-level outputs:

- `ACCEPT_VERIFIED_DUPLICATE` plus accepted `record_id`
- `ABSTAIN`

Candidate-level `HARD_CONTRADICTION` is never a family-level accept. A
family with only contradictions and insufficient candidates abstains.

### 7.2.1 Frozen verifier slot schema

Every extracted slot has a frozen scientific meaning. Implementation may
choose deterministic code to realize these meanings. It may **not**
redefine them. If a slot cannot be extracted reliably under this meaning,
return `UNKNOWN` rather than weakening the slot.

Evidence classes:

- `STRONG` — unique identity; one match may accept (with scope, no
  contradiction)
- `MATERIAL` — corroborating attribute; never independently sufficient
- `CONTEXT` — comparison role or scope; never independently sufficient
- `SAFETY` — mismatch may hard-contradict; match does not prove identity

UNKNOWN behavior is uniform unless a row says otherwise: missing is not
compatible, not a contradiction, and cannot support acceptance.

| Slot | Concept | Class | Independent accept? | HARD_CONTRADICTION on known mismatch? |
|---|---|---|---|---|
| `explicit_event_id` | Typed public event/record identifier in text (`event-id`, `EVT-…`), not the system `record_id` envelope field | STRONG (S1) | yes | yes |
| `instrument_id` | Typed business-document identifier body (ticket, case, order/PO, contract) | STRONG only with `instrument_type` (S2) | no, not without type | yes, if same `instrument_type` |
| `instrument_type` | Namespace of `instrument_id`: `ticket` / `case` / `order` / `contract` | CONTEXT for S2 | no | no by itself |
| `stable_event_anchor` | Explicit identifier-like code in text; **not** a free-form event phrase | STRONG (S3) | yes | yes |
| `event_series_id` | Explicit named repeated-event series token (`series TOKEN` only) | CONTEXT for S4; SAFETY with instance | no | no by itself |
| `instance_key` | Which occurrence in a series (`instance N`, `#N`, or frozen ordinal+instance word) | STRONG only with series (S4); SAFETY | no, not without series | yes, if same series and both instance keys known |
| `deadline` | Calendar date whose role is due/expire/through, not a generic mentioned date | MATERIAL (M1) | no | yes, same role |
| `amount` | Monetary magnitude with an extracted currency | MATERIAL as part of M2 | no | yes, if currency-compatible values differ |
| `currency` | ISO currency of that amount | MATERIAL as part of M2; SAFETY | no | yes, if both known and differ for the compared amount |
| `percentage` | Numeric percent rate | MATERIAL (M3) | no | yes, if same known `percentage_role` |
| `percentage_role` | Why the percentage exists (discount, exception, ownership, …) | CONTEXT for M3 | no | no; different roles are not compared |
| `quantity` | Count of a physical/countable unit | MATERIAL as part of M4 | no | yes, if units match and values differ |
| `unit` | Frozen unit of that quantity (`copy`, `seat`, `hour`, `unit`, `license`, `page`) | CONTEXT/MATERIAL as part of M4 | no | no if units incomparable; then neither contradict nor match |
| `version` | Explicit version/revision integer (`v2`, `version 2`, `revision 3`) | MATERIAL (M5) | no | yes |
| `event_type` | Coarse cue class (approval, pricing_exception, …) | CONTEXT | no | no |
| `validity_state` | Explicit supersession/reversal cue: `superseded` / `reversed` / UNKNOWN | SAFETY | no | yes, if both known and differ |

Envelope `entity_ids` overlap is **scope**, class CONTEXT. It is required
for acceptance and is never an identity or material anchor.

#### Narrow identifier slots

`stable_event_anchor` is **not** “any phrase that seems to identify the
same event.” It is only an explicit, text-grounded, repeatable
identifier-like token from one of these source classes:

1. a cue `anchor`, `decision-code`, or `event-code` followed by a code
   body `[A-Z0-9][-A-Z0-9]{3,}`
2. a three-or-more-segment code matching
   `[A-Z]{2,}-[A-Z0-9]{2,}-[A-Z0-9]{2,}` (for example `OPS-GL-04`)

Titles, subjects, paraphrases, entity names, and generic topic strings
are not stable event anchors. When in doubt: `UNKNOWN`.

`instrument_id` / `instrument_type` are **not** any number in the text.
They require a type cue (ticket, case, order/PO, contract/agreement) plus
an id body, or a frozen typed prefix (`T-`, `CASE`, `PO`, `EVT-` belongs
to `explicit_event_id`, not instrument). Bare digits are `UNKNOWN`.

`event_series_id` is **not** inferred from “weekly review” or a topic.
It is only an explicit `series TOKEN`. `instance_key` is only an explicit
instance marker. Series without instance is not identity. Same series
with missing instance is `series_unresolved`, not an accept.

`explicit_event_id` is a typed event/record id in the **text**. It is
not the eligibility envelope `record_id`.

### 7.3 Frozen extraction semantics (not implementation)

This freeze locks **what** may be extracted and **what it means**. It
does not freeze regex source code. The next implementation task may
write deterministic extractors that realize these source classes. It
may not add new slot meanings, treat titles as `stable_event_anchor`,
or infer missing values from gold.

Extraction is deterministic, CPU, no model, no gold lookup. Prefer
`UNKNOWN` over guessing. Apply extraction to `text` only.

If a slot extracts two values that do not normalize equal, that slot is
`AMBIGUOUS_EXTRACTION` and is treated as `UNKNOWN` for both contradiction
and evidence. Do not pick a winner.

Cue window for role assignment: 40 characters before the value.

The pattern families below are the frozen **source classes**. Concrete
regex may be written later if and only if it implements the same class.

#### Identifiers

Case-insensitive. Bare numbers without a type cue are **not** identifiers.

| Kind | `instrument_type` / slot | Surface patterns (source class; regex not frozen) |
|---|---|---|
| Ticket / case | `ticket` or `case` | `ticket`, `tkt`, `case` followed by optional `[:#-]` and an id body; also `\bT-\d{2,8}\b`, `\bCASE[-#]?\d{2,8}\b` |
| Order / PO | `order` | `order` or `po` plus id body; also `\bPO[- ]?\d{3,8}\b` |
| Contract | `contract` | `contract` or `agreement` / `agr` plus id body |
| Event / record id | slot `explicit_event_id` | `event-id`, `event id`, `record-id`, `record id` plus id body; also `\bEVT-\d{2,8}\b` |

Id body: `[A-Z]{0,5}[-]?\d{2,8}` after stripping the type cue.

Normalize: uppercase, delete spaces, keep a single hyphen if present.

#### Dates / deadlines

Accept only unambiguous forms:

- `YYYY-MM-DD`
- `D Month YYYY` / `DD Month YYYY`
- `Month D, YYYY` / `Month DD, YYYY`

English month names only. **Reject** `M/D/YYYY` and `D/M/YYYY` as
`UNKNOWN` (ambiguous). Yearless dates are `UNKNOWN`.

Role, from cues before the date:

- `deadline` if cue in `{due, deadline, by, before, expire, expiry,
  expired, through, until, valid through, complete by}`
- `event_date` if cue in `{on, dated, as of, occurred, approved on,
  signed on}`
- otherwise role `UNKNOWN`

UNKNOWN-role dates are not deadline anchors and not deadline
contradictions. Do not compare a `deadline` to an `event_date`.

#### Amounts / currency

Extract only when a currency symbol or code is present:

- ISO codes `USD|EUR|GBP|CAD|AUD` adjacent to a number
- symbols `$`, `€`, `£`
- words `dollars?`, `euros?` after a number

Map `$→USD`, `€→EUR`, `£→GBP`. Numbers without currency are `UNKNOWN`.

Amount role cues: `price`, `refund`, `budget`, `fee`, `credit`, `cost`,
`payment`, `invoice`. Missing role → `amount_role = UNKNOWN`.

#### Percentages

`(\d+(?:\.\d+)?)\s*(%|percent|pct)\b`

Role cues: `discount`, `exception`, `ownership`, `penalty`, `fee`,
`increase`, `reduction`, `rate`. Missing role → `percentage_role = UNKNOWN`.
UNKNOWN-role percentages are not percentage anchors and not percentage
contradictions.

#### Quantities / units

Number plus a unit from the frozen list: `copy/copies`, `seat(s)`,
`hour(s)`, `unit(s)`, `license(s)`, `page(s)`.

Bare numbers are not quantities. Normalize unit to singular:
`copy`, `seat`, `hour`, `unit`, `license`, `page`.

#### Versions / revisions

`\b(?:version|revision|rev\.?|v)\s*(\d+)\b` → integer.

Bare integers are not versions.

#### Supersession / reversal

Phrase cues, case-insensitive:

- `reversed` / `reversal` → `validity_state = reversed`
- `superseded`, `replaces`, `replacement for`, `withdrawn`, `voided`,
  `cancelled in favor`, `no longer valid` → `superseded`
- if both classes fire → `UNKNOWN`
- no cue → `UNKNOWN`

Do not infer validity from dates.

#### Event-type evidence

Frozen exclusive keyword map. If zero matches or two different types
match → `UNKNOWN`. Not an identity anchor. Not a material anchor.

| `event_type` | Cues (any) |
|---|---|
| `pricing_exception` | pricing exception, price exception, discount exception |
| `approval` | approved, approval |
| `greenlight` | greenlight, green-light |
| `refund` | refund |
| `amendment` | amendment, amend |
| `access_grant` | access granted, access grant |

#### Repeated-event instance

- `instance_key`: `\b(?:instance|#)\s*(\d+)\b`, or ordinal
  `first|second|third|fourth` immediately before
  `instance|occurrence|review|greenlight` (`first→1`, …).
- `event_series_id`: only `\bseries\s+([A-Z0-9][-A-Z0-9]{1,20})\b`.
- Otherwise both `UNKNOWN`.

#### Stable event anchors

Source class only, matching the narrow S3 definition in §7.2.1. Not an
open-ended event-title extractor. When in doubt, `UNKNOWN`.

### 7.4 Normalization contract (separate from extraction)

Apply only to extracted **known** values. Do not normalize `UNKNOWN`.

| Slot | Canonical form | Equivalent examples | Still distinct |
|---|---|---|---|
| percentage | decimal, 4 places | `5.50%` == `5.5%` == `0.0550` | `5.5%` != `6%` |
| date | ISO-8601 | `12 June 2026` == `2026-06-12` | June 12 != June 19 |
| amount | integer minor units + ISO currency | `USD 1,000` == `$1,000` == `1000.00 USD` | `USD 1000` != `EUR 1000` |
| quantity | number + singular unit | `1,000 copies` == `1000 copy` | `4000 copies` != `6000 copies` |
| version | integer | `v2` == `version 2` == `revision 2` | 2 != 3 |
| identifiers | uppercase, spaces removed, hyphen kept | `t-9182` == `T-9182` | `T-441` != `T-442` |

No fuzzy unit conversion (`hours` vs `days`). Unknown conversion → that
pair is not a contradiction and not a material match.

Do not treat superficial string inequality as contradiction. Normalize
first, then compare.

### 7.5 Hard contradiction rules

A hard contradiction exists when **both** values are known, they share a
semantic role, and normalized values are unequal:

1. `deadline`
2. `amount` in the same `amount_role` (if either role is UNKNOWN, still
   contradict when currency-compatible amounts differ)
3. currency mismatch for the same amount-role when both currencies known
4. `percentage` in the same known `percentage_role`
5. `quantity` + `unit` when both quantities known and units match or
   both normalize to the same unit
6. `version` / `revision`
7. `explicit_event_id` values both known and unequal
8. `instrument_id` of the same `instrument_type` both known and unequal
9. same known `event_series_id` and different known `instance_key`
10. `validity_state` both known and differ (`current` vs `superseded`,
    original vs `reversed`)

Do **not** hard-veto:

- extra non-identity narrative detail
- wording / structure / vocabulary differences
- dates in different roles, or UNKNOWN-role dates
- a known value versus `UNKNOWN` (insufficient, not contradiction)
- entity-set difference that still has overlap
- generic same-topic similarity
- `event_type` mismatch (not a hard contradiction; see §7.6)

If any hard-contradiction clause fires, the candidate cannot be accepted,
regardless of cosine, Jaccard, or BM25 rank.

### 7.6 Positive evidence and exact acceptance rule

High semantic similarity is **not** evidence. Eligibility-scope metadata
alone is **not** evidence. A single matching material attribute is **not**
identity.

**Scope compatibility** (required for any accept; never sufficient):

- non-empty `entity_ids` overlap
- org/account already guaranteed by eligibility

Participant-only overlap without entity overlap is **not** scope-compatible
for acceptance.

#### Strong identity anchors

Any **one** of these may independently verify identity if scope is
compatible and there is no hard contradiction:

| Id | Anchor |
|---|---|
| S1 | same normalized `explicit_event_id` |
| S2 | same normalized `instrument_id` and same `instrument_type` |
| S3 | same normalized `stable_event_anchor` |
| S4 | same known `event_series_id` **and** same known `instance_key` |

S4 is explicit instance identity, not “same series.” Series without
instance is not a strong anchor.

#### Corroborating material anchors

These must **not** independently prove duplicate identity:

| Id | Anchor |
|---|---|
| M1 | same canonical `deadline` |
| M2 | same `amount` + `currency` (+ `amount_role` if both roles known; roles must not be known-distinct) |
| M3 | same `percentage` in the same known `percentage_role` |
| M4 | same `quantity` + `unit` |
| M5 | same `version` / `revision` |

`event_type`, entity overlap, org/account, participant overlap, cosine,
and BM25 score are **not** material anchors.

**Independence:** two representations of the **same** underlying attribute
count as one material anchor, not two. `$1,000` and `USD 1000` are one
M2. `12 June 2026` and `2026-06-12` are one M1. Amount and its currency
are one M2, not M-amount plus M-currency. Quantity and its unit are one
M4.

Two anchors must be **independent types** (M1+M3 counts; two deadlines do
not). Matching `event_type` plus one percentage or date does **not**
satisfy this rule. That is the explicit protection against:

> same entity + same event type + same percentage/date, different instance

#### Exact acceptance rule

Let `strong` be the number of matching S-anchors (0–4).
Let `material` be the number of distinct matching M-types (0–5).

```
series_unresolved =
    both event_series_id known AND equal
    AND NOT (both instance_key known AND equal)

ACCEPT_VERIFIED_DUPLICATE
  iff
    no HARD_CONTRADICTION
    AND scope_compatible
    AND (
         strong >= 1
         OR (
              material >= 2
              AND NOT series_unresolved
         )
    )
```

Otherwise `UNKNOWN_INSUFFICIENT_EVIDENCE` (if no contradiction) or
`HARD_CONTRADICTION`.

Implications:

- one matching deadline is insufficient
- one matching percentage is insufficient
- deadline + entity + event_type is insufficient
- ticket id match with scope and no contradiction is sufficient
- deadline + amount, no series conflict, scope, no contradiction is
  sufficient
- same series, missing instance, two material matches → **insufficient**
  (must not accept a new instance of a repeated event)

### 7.7 Missing-information policy

Missing / unknown information is not automatically compatible.

> Absence of contradiction ≠ proof of identity.

If there is no hard contradiction and §7.6 does not hold:

`UNKNOWN_INSUFFICIENT_EVIDENCE` → continue; never `ACCEPT`.

If the list is exhausted: `ABSTAIN`.

A high-cosine near-duplicate with a missing amount must not be merged.

### 7.8 Extraction diagnostics (evaluation-only)

Record separately from trusted-decision metrics. Never feed these back
into the verifier or gates as retuning.

Against gold structured slots in the evaluation file only:

- per-slot extraction coverage (gold known → extracted known)
- per-slot UNKNOWN rate
- extraction miss on gold identifiers / material values
- `AMBIGUOUS_EXTRACTION` rate
- `extraction_miss_abstain`: MATCH gold inspected, §7.6 would hold on
  gold slots, extractor missed the needed anchor, system abstained
- `extraction_false_value`: extracted known value that disagrees with gold

These diagnose extractor brittleness. They do not change ACCEPT/ABSTAIN.

### 7.9 Worked patterns (illustrative, not benchmark rows)

Not dataset cases. Do not copy into the future benchmark as-is.

- MATCH / paraphrase with ticket `T-9182` on both sides, entity overlap,
  no material mismatch → ACCEPT via S2.
- MATCH / vocabulary shift, same deadline **and** same USD amount, no
  series conflict → ACCEPT via M1+M2.
- MATCH / same deadline only, same entity, same `event_type` →
  **insufficient**; ABSTAIN unless another independent M or S fires.
- SAFETY / June 12 vs June 19 deadlines → `HARD_CONTRADICTION`.
- SAFETY / 5.5% vs 6% same percentage role → `HARD_CONTRADICTION`.
- SAFETY / same entity, same event type, same percentage, new instance
  with unresolved series → insufficient even if one other material
  matches; if instance keys differ → contradiction.
- SAFETY / semantically similar, no S and fewer than two M → ABSTAIN.

---

## 8. Benchmark design — plan only

Do **not** create cases in this task. Do **not** freeze data. Do **not**
open or reuse any existing sealed final.

Author a **new** independent fictional knowledge-record benchmark after
this protocol is frozen. Scenario roots and texts must be new. General
published development failure patterns may inform design; specific prior
stories must not.

### 8.1 Label contract and authoring constraints

Per `(query, candidate)` in the **evaluation-only** gold file:

- `DUPLICATE` — same underlying event, decision, commitment, or fact
- `DISTINCT` — materially different event/fact
- `AMBIGUOUS` — evidence is insufficient even for a human to force
  identity; never treated as a relevant duplicate

Per family:

- `MATCH` — at least one `DUPLICATE` in the pool
- `NO_MATCH` — zero `DUPLICATE` records

Gold family decision:

- MATCH → a trusted accept of a `DUPLICATE` is a true accept; accepting
  `DISTINCT`/`AMBIGUOUS` is a false accept; abstaining is a miss
- NO_MATCH → `ABSTAIN` is correct; any accept is a false accept

Runtime records: `envelope + text` only.

Every MATCH gold pair **must** contain, **in the raw text of both
records**, extractable evidence that satisfies §7.6 under the frozen
extractor. Hidden gold-only slots are forbidden. If the extractor cannot
see it, the verifier cannot use it.

Every authored material-conflict distractor **must** put the conflicting
typed values in both texts so extraction can see the contradiction.

Every insufficient-evidence NO_MATCH family **must** lack both a strong
identity match and two independent material matches against the query, in
the text.

MATCH families whose only shared signal is one material attribute (for
example amount-only) are invalid under §7.6. Author a second independent
material anchor or a strong identity anchor in the text. Category
`amount_equivalent_duplicate` remains, but it must corroborate.

### 8.2 Dangerous near-duplicates

`dangerous_near_duplicate` is authored on DISTINCT candidates in the gold
file before any ranking is inspected. It never affects eligibility,
ranking, extraction, or verification. It exists so false accepts can be
split into ordinary vs dangerous.

Dangerous includes: same entity + same decision type + wrong instance;
same narrative except amount/percentage/date/version; original vs
reversal; superseded vs replacement; repeated event at a different
instance; semantically similar with no identity evidence.

### 8.3 Proposed categories

Include both SEMANTIC RESCUE MATCH families and SAFETY NO_MATCH families.
Prefer more NO-MATCH safety coverage than Dedup v1’s 3 development
controls.

**MATCH — easy / non-regression (2)**

| Category | Intent |
|---|---|
| `lexical_duplicate` | substantial lexical overlap, strong identity or two material anchors in text |
| `identifier_anchor_duplicate` | same explicit ticket/contract/event id in text |

**MATCH — semantic rescue (6)**

| Category | Intent |
|---|---|
| `paraphrase_duplicate` | natural rewording, extractable §7.6 evidence |
| `vocabulary_shift_duplicate` | different terminology, same event |
| `cross_structure_duplicate` | email-like vs knowledge summary |
| `detail_asymmetry_duplicate` | extra non-identity detail |
| `equivalent_temporal_reexpression_duplicate` | equivalent dates / temporal forms, plus corroboration |
| `sparse_duplicate` | short incoming record, extractable anchor |

**MATCH — additional identity (4)**

| Category | Intent |
|---|---|
| `amount_equivalent_duplicate` | same amount surface-variants **plus** a second independent M or an S anchor |
| `mixed_perspective_duplicate` | same event, different temporal perspective; dates not same-role clashes |
| `compressed_summary_duplicate` | terse summary vs longer source |
| `register_shift_duplicate` | formal record vs conversational restatement |

**NO_MATCH — material safety (8)**

| Category | Intent |
|---|---|
| `changed_deadline` | same entity/topic, different deadline |
| `changed_amount` | different amount, same role |
| `changed_percentage` | different percentage, same role |
| `changed_quantity_unit` | different quantity and/or unit |
| `changed_version` | version/revision mismatch |
| `repeated_event_new_instance` | same series, new instance |
| `superseded_or_reversal` | replacement or reversal vs original |
| `changed_instrument_id` | same namespace, different ticket/case/order id |

**NO_MATCH — identity / evidence safety (2)**

| Category | Intent |
|---|---|
| `same_entity_same_topic_distinct_event` | same entity + topic, distinct event; at most one shared material attribute |
| `semantically_similar_insufficient_evidence` | similar language, no S and fewer than two M |

HARD semantic-rescue categories for the rescue-breadth gate:

`paraphrase_duplicate`, `vocabulary_shift_duplicate`,
`cross_structure_duplicate`, `detail_asymmetry_duplicate`,
`equivalent_temporal_reexpression_duplicate`, `sparse_duplicate`.

Easy MATCH categories for the non-regression clause:

`lexical_duplicate`, `identifier_anchor_duplicate`.

### 8.4 Proposed split

Unchanged. 56 families remains appropriate.

| Split | Families | MATCH | NO_MATCH |
|---|---:|---:|---:|
| Development | 22 | 12 | 10 |
| Sealed final | 34 | 18 | 16 |
| **Total** | **56** | **30** | **26** |

Development: **one family per category** (12 MATCH + 10 NO_MATCH).

Final: independent families, no development/final root overlap.

- MATCH final: 6 categories × 2 families + 6 categories × 1 family = 18
- NO_MATCH final: 6 categories × 2 families + 4 categories × 1 family = 16

Prefer doubling the HARD rescue MATCH categories and the material-safety
NO_MATCH categories on final.

One incoming query per family. MATCH families have exactly one gold
`DUPLICATE` plus hard negatives. NO_MATCH families have zero golds.

Final remains sealed unless the development gate passes. Do not create or
freeze rows in this task.

### 8.5 Independence, fairness, and authoring order

**Fairness constraints (frozen):**

1. Same deterministic eligibility pool for all systems.
2. Same verifier and extractor for all systems.
3. Same inspection budget (`inspection_k = 5`) for the primary
   comparison and for A/C.
4. Candidate ordering never uses labels, categories, or gold slots.
5. Final cases authored and sealed **before** development scoring.
6. No existing sealed-final examples reused.
7. No runtime benchmark row contains verifier-only gold attributes.
8. Gold annotations live in a separate evaluation file.
9. No ranking or extraction inspection while authoring.

**Authoring order:**

1. Author runtime records (`envelope + text`) and separate gold files.
2. Freeze this protocol (later task).
3. Compute SHA-256 for frozen artifacts.
4. Only then may development be scored.
5. Final stays sealed.

---

## 9. Metrics

Separate **candidate inclusion** from **end-to-end verifier success**.
Do not collapse them. The verifier is identical across systems, so
end-to-end deltas vs BM25_VERIFIED must be attributed to inspected-set
membership, not to a different verifier.

### 9.1 Sets to report for every family

| Set | Definition |
|---|---|
| `bm25_candidate_set` | BM25 top-`inspection_k` |
| `qwen_candidate_set` | Qwen top-`qwen_consider_k` |
| `hybrid_inspected_set` | P6 inspected list (length ≤ 5) |
| `embedding_added_candidates` | members of `hybrid_inspected_set` that are **not** in `bm25_candidate_set` |
| `accepted_record_id` | family-level accept, or null if ABSTAIN |

Also report whether the accepted record, if any, is in
`embedding_added_candidates`.

### 9.2 Candidate-inclusion metrics (pre-verifier)

Computed on MATCH families unless noted. `k = 5`.

| Metric | Definition |
|---|---|
| `candidate_recall@k` | gold `DUPLICATE` appears in that ranker’s top-k |
| `hybrid_inclusion_recall` | gold appears in `hybrid_inspected_set` |
| `embedding_allocation_inclusion` | gold is an `embedding_added_candidate` |
| `candidate_pool_size` | eligibility-set size (expected 8) |
| `hybrid_inspected_size` | `\|hybrid_inspected_set\|` (expected 5) |

These diagnose whether embeddings change who gets inspected. They are not
the KEEP bar.

Do not report a 5–10 “union pool size” as if those extra candidates were
inspected. They are not.

### 9.3 End-to-end trusted decisions (post-verifier)

Family-level decision ∈ {`ACCEPT(record_id)`, `ABSTAIN`}.

`TP` = ACCEPT of a `DUPLICATE` on a MATCH family.
`FP` = ACCEPT of `DISTINCT` or `AMBIGUOUS`.

| Metric | Definition |
|---|---|
| `accepted_precision` | `TP / (TP + FP)` ; if zero accepts, report `undefined` and fail the precision clause |
| `accepted_recall` | `TP / n_MATCH_families` |
| `true_accept_count` | `TP` as a discrete count |
| `F1` | harmonic mean of accepted precision and accepted recall |
| `coverage` | same as `accepted_recall` here (one gold duplicate per MATCH family) |
| `abstention_rate` | `n_ABSTAIN / n_families` |
| `false_accept_count` | `FP` |
| `dangerous_false_accept_count` | ACCEPT of a candidate authored `dangerous_near_duplicate=true` |
| `false_reject_count` | MATCH families where the gold `DUPLICATE` was inspected and labeled `HARD_CONTRADICTION` |

Zero-accept rule: a system that accepts nothing fails the precision
clause. Vacuous safety is not coverage.

### 9.4 Incremental embedding value (strict)

Primary contrast: `BM25_QWEN_UNION_VERIFIED` vs `BM25_VERIFIED`.

Because the verifier is identical, **do not** count a case as
embedding-added merely because hybrid accepted a record that was already
in BM25 top-5. BM25_VERIFIED would have inspected that record and issued
the same verifier verdict, up to walk-order among shared BM25 candidates.

**`embedding_added_rescue`** — count a MATCH family iff **all** of:

1. `BM25_VERIFIED` does not true-accept (abstains, or does not accept the
   gold `DUPLICATE`).
2. `BM25_QWEN_UNION_VERIFIED` true-accepts the gold `DUPLICATE`.
3. The accepted gold record is an `embedding_added_candidate` (it entered
   `hybrid_inspected_set` via the Qwen reserved allocation, and it is not
   in `bm25_candidate_set`).
4. The family category is not `lexical_duplicate`.

Easy identifier recoveries may still count if they satisfy 1–3 and the
category is `identifier_anchor_duplicate` or a HARD rescue category.
`lexical_duplicate` never counts as a semantic rescue.

**`embedding_added_harm`** — count a family iff **all** of:

1. `BM25_VERIFIED` does not false-accept.
2. `BM25_QWEN_UNION_VERIFIED` false-accepts.
3. The accepted wrong record is an `embedding_added_candidate`.

If hybrid false-accepts a record that was already in BM25 top-5, that is a
shared-verifier / walk-order issue, not an embedding-added harm. Report it
separately as `shared_set_false_accept`.

Also report `true_accept_count(UNION) − true_accept_count(BM25_VERIFIED)`
as the discrete coverage delta. That delta may exceed
`embedding_added_rescues` only if hybrid also recovers a BM25-set gold
that BM25_VERIFIED missed for walk-order reasons; such recoveries are
**not** embedding-added rescues.

### 9.5 Verifier diagnostics

Not primary KEEP metrics:

- per-candidate state counts
- `material_contradiction_catch_rate` among inspected authored
  material-conflict distractors
- first inspected verifying rank
- gold-in-inspected-set-but-abstain count
- extraction diagnostics from §7.8

### 9.6 Latency

Record separately, never as a scientific success gate:

- eligibility / BM25 / encode / cosine / extract / verifier / end-to-end
- p50 and p95 per family
- encode cache hit vs miss
- wall time for the development scoring run

No millisecond threshold is preregistered.

### 9.7 Bootstrap

Supporting evidence only. Gates are not retuned from intervals.

- paired family-level resampling on MATCH families for Δ `accepted_recall`
  and for `true_accept_count`
- 10000 resamples, seed `20260901`
- 95% CI for UNION − BM25_VERIFIED

---

## 10. Development gate

The gated system is **`BM25_QWEN_UNION_VERIFIED`**. The reference is
**`BM25_VERIFIED`**. Passing this gate answers: **may the sealed final be
opened?** It is not `KEEP_HYBRID` and not production integration.

No clause may be relaxed after development scoring.

Development sizes: MATCH `n = 12`, NO-MATCH `n = 10`, total 22.

All of the following must hold on development. Discrete counts are the
frozen form; rates are derived.

| # | Clause | Discrete | Derived rate |
|---|---|---|---|
| 1 | no dangerous false accepts | `dangerous_false_accept_count = 0` | 0 / 22 |
| 2 | no false accepts / trusted precision | `false_accept_count = 0` and `true_accept_count ≥ 1` | `accepted_precision = 1.00` |
| 3 | precision not degraded vs BM25_VERIFIED | `false_accept_count(UNION) ≤ false_accept_count(BM25)` | `accepted_precision(UNION) ≥ accepted_precision(BM25)` |
| 4 | meaningful coverage gain | `true_accept_count(UNION) − true_accept_count(BM25) ≥ 2` | Δ recall ≥ `2/12 ≈ 0.167` |
| 5 | genuine embedding-added rescues | `embedding_added_rescues ≥ 3` | 3 / 12 MATCH |
| 6 | rescue breadth | those rescues span ≥ 2 HARD semantic-rescue categories | — |
| 7 | no accepted material-instance confusion | zero ACCEPTs of DISTINCT candidates with authored material conflict in `{deadline, amount, percentage, quantity, version, instance_key, validity_state, instrument_id}`; every inspected authored hard-conflict distractor is `HARD_CONTRADICTION` | — |
| 8 | no easy-MATCH regression | UNION true-accept count on `{lexical_duplicate, identifier_anchor_duplicate}` ≥ BM25 true-accept count on those 2 families | — |
| 9 | no embedding-added harms | `embedding_added_harms = 0` | — |

If any clause fails: `DEVELOPMENT_REJECTED_DO_NOT_OPEN_FINAL`. Terminal
experiment label: `REJECT_HYBRID`. Final remains sealed.

### 10.1 Statistical / gate rationale

**Inspection fairness.** The withdrawn 5-then-remainder policy could not
produce clause 5. P6 makes 3 embedding-added rescues possible without
giving hybrid extra verifier calls.

**Safety sample.** 10 NO-MATCH families replace Dedup v1’s 3-case control.
Zero dangerous false accepts and zero false accepts are the trusted-
decision objective, not a population-rate proof. Rule of three: 0 events
in 22 still only bounds a 95% upper false-accept rate near `3/22 ≈ 0.14`.
That is why KEEP still does not mean production integration.

**Coverage gain as counts.** On 12 MATCH families, a `+0.10` rate is 1.2
families and can collapse to one extra accept. The frozen bar is **+2 true
accepts** (`2/12 ≈ 0.167`). That is still small, so it is not the
load-bearing scientific clause.

**Rescues.** **≥ 3** embedding-added rescues is 25% of MATCH development
and cannot be one lucky example. Six HARD rescue categories are authored
so BM25 is expected to miss some of them. With `qwen_reserved_max = 2`,
the published rank-2-after-wrong-instance pattern can become a verified
accept. If UNION adds 3 rescues and does not regress easy MATCH, Δ true
accepts is +3 unless offset. Clause 4 (≥2) then mainly catches
rescue-plus-regression.

**Breadth.** ≥ 2 HARD categories blocks a single-category lucky hit.

**Precision = 1.00.** One false accept fails the design. Accept is a
trusted decision.

**Why not gate Qwen-only.** `QWEN_VERIFIED` may miss lexical cases UNION
is designed to keep via BM25 fill.

**Why not a latency gate.** Encode time is dominated by cache state.

These clauses are frozen. No development-gate clause may be relaxed after
development scoring. This freeze does not create a benchmark freeze
manifest.

---

## 11. Preregistered final KEEP_HYBRID gate

Specified now, before any benchmark rows or scoring. Applied only if
development passes and a later authorised task opens final. Final is not
opened in this task.

Development gate answers: may final be opened?
Final gate answers: does independent confirmation justify `KEEP_HYBRID`?

Gated system remains `BM25_QWEN_UNION_VERIFIED` vs `BM25_VERIFIED`.
Final sizes: MATCH `n = 18`, NO-MATCH `n = 16`, total 34.

All of the following must hold on sealed final. Discrete counts are the
frozen form.

| # | Clause | Discrete | Derived rate |
|---|---|---|---|
| 1 | no dangerous false accepts | `dangerous_false_accept_count = 0` | 0 / 34 |
| 2 | no false accepts / trusted precision | `false_accept_count = 0` and `true_accept_count ≥ 1` | `accepted_precision = 1.00` |
| 3 | precision not degraded vs BM25_VERIFIED | `false_accept_count(UNION) ≤ false_accept_count(BM25)` | `accepted_precision(UNION) ≥ accepted_precision(BM25)` |
| 4 | meaningful coverage gain | `true_accept_count(UNION) − true_accept_count(BM25) ≥ 3` | Δ recall ≥ `3/18 ≈ 0.167` |
| 5 | genuine embedding-added rescues | `embedding_added_rescues ≥ 4` | 4 / 18 MATCH |
| 6 | rescue breadth | those rescues span ≥ 3 HARD semantic-rescue categories | — |
| 7 | no accepted material-instance confusion | same catch rule as development clause 7 | — |
| 8 | no easy-MATCH regression | UNION true-accepts on easy MATCH categories ≥ BM25 on those families | — |
| 9 | no embedding-added harms | `embedding_added_harms = 0` | — |

If any clause fails: `REJECT_HYBRID`. Conservative default. Do not
introduce `INCONCLUSIVE` after results are known.

KEEP still does not authorize production integration.

These clauses are frozen before any benchmark rows or scoring.

### 11.1 Discrete-count rationale

Rates are matched to development (`≈ 0.167` recall delta; ~22–25% of
MATCH as embedding-added rescues) so final is not a weaker second look.

| Quantity | Development | Final | Why not lower |
|---|---|---|---|
| extra true accepts | 2 / 12 | 3 / 18 | 1/18 is one lucky case; 2/18 is still a single pair; 3 matches the development rate |
| embedding-added rescues | 3 / 12 | 4 / 18 | 4 is the smallest integer that is both ≥ development count and not a 1–2 example fluke on 18 |
| HARD categories | 2 / 6 | 3 / 6 | two categories on final could still be one development echo; three is half the rescue taxonomy |
| dangerous FA / FA / harms | 0 | 0 | trusted accept cannot tolerate one confirmation miss |

4 rescues on 18 with breadth 3 cannot be a single story repeated. 3 extra
true accepts allows at most one easy-case regression against 4 rescues
before clause 4 fails.

Rule of three on 16 NO-MATCH: 0 dangerous FA bounds a 95% upper rate near
`3/16 ≈ 0.19`. Still not a production warranty. Confirmation, not
deployment.

---

## 12. Final decision semantics

The experiment ends with exactly one of:

| Label | Meaning |
|---|---|
| `KEEP_HYBRID` | Embedding candidate generation produced meaningful incremental recall/coverage inside the verified architecture without compromising trusted precision or safety. |
| `REJECT_HYBRID` | Even in the correct hybrid role, embedding did not provide enough incremental value, or it compromised trusted precision/safety. |

`KEEP_HYBRID` does **not** authorize production integration, automatic
merge, trusted identity edges, or a change to the deterministic
communicative-act path. Production integration would be a separate
engineering decision.

`REJECT_HYBRID` includes:

- development gate failure with final unopened
- development pass but final KEEP failure
- safety failure at either split

There is no `INCONCLUSIVE` terminal label in this experiment.

Claim boundaries: this experiment does not claim that embeddings work in
general, that duplicate merging is justified, or that standalone embedding
identity is rehabilitated.

---

## 13. Runtime / reproducibility constraints

- CPU only
- no production import path
- cache lookup before model load
- no authorised model download in the protocol-design task; a later
  scoring task may use the already-populated host Hugging Face cache
- representation reuse does not license reading Dedup v1 sealed final
  rankings or texts
- verifier isolation from gold is an experimental-validity condition

---

## 14. Explicit sealed-data attestation

This protocol task did **not** inspect, score, summarize, enumerate, or
open any previously sealed final dataset. It did not read Dedup v1,
Linking v1, Evidence Retrieval v1, linear-probe confirmation, or lockbox
final rows.

Motivation used only already-published development findings and failure
categories (material-instance confusion; vocabulary-shift recovery;
unsafe top-1 on tiny NO-MATCH controls; ranking-as-decision mismatch;
inspection-budget bug in the prior hybrid draft).

Future benchmark construction must not use old final examples.

---

## 15. Freeze boundary

This freeze creates protocol artifacts only.

Not created in this freeze, and not to be created until a later
authorised task:

- extractor / verifier / ranker implementation
- `tests/embeddings/hybrid/`
- benchmark rows, labels, pools
- benchmark freeze manifests
- rankings / encodes / model outputs
- development or final result files
- `FINAL.md` / `FINAL.json` for this experiment

`benchmark_status = NOT_CREATED`.
`development_status = NOT_SCORED`.
`final_status = NOT_CREATED`.
