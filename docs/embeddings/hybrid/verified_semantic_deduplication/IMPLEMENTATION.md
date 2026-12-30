# Hybrid Verified Semantic Deduplication — implementation

**Status:** `IMPLEMENTATION_FROZEN_BENCHMARK_NOT_CREATED`

This is the frozen deterministic implementation of the already frozen
protocol in
[`protocol.json`](../../../../experiments/embeddings/hybrid/verified_semantic_deduplication/protocol.json).
Machine-readable freeze:

[`implementation_manifest.json`](../../../../experiments/embeddings/hybrid/verified_semantic_deduplication/implementation_manifest.json)

After this freeze, benchmark construction and scoring may not change the
deterministic implementation.

Unit fixtures are implementation-only:

`IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK = true`

Do not copy them into the later scientific benchmark.

## Module responsibilities

| Module | Role |
|---|---|
| `src/models.py` | Typed envelopes, `Maybe` UNKNOWN/AMBIGUOUS/KNOWN, walk types, gold-field rejection |
| `src/extraction.py` | Conservative text extractors for frozen slots |
| `src/normalization.py` | Canonical forms; applied only to known values |
| `src/verification.py` | Contradictions, S/M anchors, `series_unresolved`, acceptance |
| `src/eligibility.py` | Frozen pool membership |
| `src/bm25.py` | Frozen Okapi BM25, pool-local collection |
| `src/deterministic_ranker.py` | Identifier-count, then Jaccard, then `record_id` |
| `src/hybrid_policy.py` | P6 inspected-set construction over precomputed ranks |
| `src/walk.py` | Inspect → extract → normalize → verify; accept first or abstain |
| `src/walk.py` `SemanticRankerProtocol` | Interface for later semantic ranks; no model load |

## Runtime `text` contract

`RecordEnvelope.text` is assumed to contain the current knowledge-record
body already selected for evaluation.

The Hybrid extractor does **not** perform authored-region / quoted-text
filtering.

Quoted or forwarded material included inside `text` may therefore be
parsed as current evidence.

This is a known frozen limitation, not permission to add a new
preprocessing layer after benchmark inspection.

Production authored-region logic is not used here and must not be
modified for this experiment.

## Extraction rules actually implemented

Raw `text` only. Normalization never invents a slot that extraction did
not type. Conflicting values that do not share a canonical form →
`AMBIGUOUS` → treated as UNKNOWN. Equivalent surface forms of one value
collapse to one known extraction. Cue window: 40 characters before the
value. Single-word cues use word boundaries; multi-word cues remain
phrase matches. No first-regex-hit selection when several typed values
remain after canonical collapse. Frozen protocol has no current-vs-old
chronology cues, so phrases such as “old deadline” / “replaced by” do
not pick a winner.

| Slot | Implemented source class |
|---|---|
| `explicit_event_id` | `EVT-\d{2,8}` or `event-id` / `record-id` plus id body. Bare `event 12` is not an id |
| `instrument_id` / `instrument_type` | ticket `T-` / `ticket`; case `CASE`; order `PO` / `order`; contract cue plus id body. Bare digits ignored. Typed ids canonicalized to `T-{n}`, `CASE-{n}`, `PO-{n}` |
| `stable_event_anchor` | cue `anchor` / `decision-code` / `event-code` plus code body, or uppercase three-segment `AA-BB-CC`. After S1/S2 extraction, the same token/span is not also kept as S3 |
| `event_series_id` | `series TOKEN` only |
| `instance_key` | `instance N`, `#N`, or first/second/third/fourth immediately before instance/occurrence/review/greenlight |
| `deadline` | Unambiguous ISO or English month dates with deadline cues only. Slash dates rejected. `on`/`dated` dates are not deadlines |
| `amount` / `currency` | Number with ISO code, `$€£`, or dollar/euro words. No currency → UNKNOWN. No conversion |
| `amount_role` | Word-boundary context cue: price, refund, budget, fee, credit, cost, payment, invoice |
| `percentage` / `percentage_role` | Number plus `%` / percent / pct. Role cues required for M3 and percentage contradiction |
| `quantity` / `unit` | Number plus frozen unit list; singularized; quantity+unit is one pair |
| `version` | `version` / `revision` / `rev` / `v` plus integer |
| `event_type` | Exclusive frozen cue map; collision → UNKNOWN |
| `validity_state` | `reversed`/`reversal` or superseded-class phrases including `superseded`/`supersedes`/`replaces`; both classes → UNKNOWN. `current` is never inferred |

### Cross-slot identifier precedence

S1 and S2 are extracted first. A `stable_event_anchor` hit is dropped when
its span overlaps an S1/S2 hit or its normalized value equals a claimed
S1/S2 identifier. Distinct independent tokens may still yield S1 and S3
together (for example `EVT-123` and `OPS-GL-04`). This is extracted-evidence
deduplication, not a change to slot meanings.

## Normalization rules

- Percentage → decimal, 4 places (`5.50%` == `5.5%` == `0.0550`)
- Dates → `datetime.date` / ISO calendar date
- Amount → integer minor units + ISO currency (`USD 1,000` == `$1,000`)
- Quantity → decimal + singular unit
- Version → integer
- Identifiers → uppercase, spaces removed, hyphen kept
- UNKNOWN is not normalized

## Contradiction table

Fired only when both sides are known (UNKNOWN never contradicts):

| Clause | Condition |
|---|---|
| deadline | known canonical deadlines differ |
| amount | currency-compatible amounts differ; known-distinct amount roles are not compared |
| currency | both currencies known and differ for a comparable amount |
| percentage | same known `percentage_role` and values differ |
| quantity | same unit and values differ |
| version | known integers differ |
| explicit_event_id | known ids differ |
| instrument_id | same `instrument_type` and ids differ |
| instance_key | same known series and known instance keys differ |
| validity_state | known states differ |
| stable_event_anchor | known codes differ |

Not contradictions: `event_type` mismatch, unknown-role dates, missing vs
known, incomparable units.

## Positive-anchor table

| Id | Rule |
|---|---|
| S1 | same `explicit_event_id` |
| S2 | same `instrument_id` and `instrument_type` |
| S3 | same `stable_event_anchor` |
| S4 | same `event_series_id` and `instance_key` |
| M1 | same deadline |
| M2 | same amount+currency (one anchor; roles must not be known-distinct) |
| M3 | same percentage and same known percentage_role |
| M4 | same quantity+unit (one anchor) |
| M5 | same version |

Identifier tokens for the deterministic ranker are S1/S2/S3 only.
Material values are not counted as identifiers.

## UNKNOWN handling

`Maybe` distinguishes UNKNOWN, AMBIGUOUS, and KNOWN. AMBIGUOUS is treated
as UNKNOWN for contradiction and evidence. Missing is not compatible.
UNKNOWN is never positive evidence and never a contradiction.

## Acceptance rule

Implemented exactly:

```
no HARD_CONTRADICTION
AND entity_ids overlap
AND (strong >= 1 OR (material >= 2 AND NOT series_unresolved))
```

Entity overlap alone, event_type + entity, one material + entity,
similarity, and absence of contradiction do not accept.

## series_unresolved

True when both `event_series_id` values are known and equal, and instance
keys are not both known and equal. Blocks the material path. S4 still
accepts when instance keys are both known and equal. Different known
instances are a hard contradiction.

## P6

`qwen_only` = Qwen top-5 minus BM25 top-5; reserve min(2, n); fill the rest
from BM25 rank order excluding reserved; inspect BM25 fill then reserved.
Inputs are precomputed id lists, order-deduplicated before slicing. Qwen
is not executed. Output length ≤ 5, no duplicates, at most two Qwen-only
ids, BM25 and Qwen-only relative orders preserved.

## Walk

Inspects at most `inspection_k = 5` candidates. For each: extract,
normalize, verify. Contradiction continues; accept stops; insufficient
continues; exhaustion abstains. First verifying candidate wins. No merge.
No candidate score argument exists; extra kwargs are rejected.

## Gold isolation

`RecordEnvelope` is a kw-only dataclass (unexpected fields `TypeError`).
`parse_runtime_record` and public runtime functions reject evaluation-only
keys such as `gold_label`, `category`, `dangerous_flag`, `gold_slots`,
`expected_duplicate_id` with `ValueError` rather than ignoring them.

## Implementation fixtures (do not copy into a benchmark)

Future benchmark generation must not copy these strings or identifiers
verbatim. They exist only in Hybrid unit tests.

- Envelope helpers: `entity-1`, `org-1`, `acct-1`, `record_id` values
  `q`, `c`, `c1`–`c4`, `gold`, `id`, `lex`, `a`, `b`, `m`, `z`
- Identifiers: `EVT-123`, `EVT-124`, `EVT-125`, `T-441`, `T-442`,
  `T-9182`, `PO-44019`, `OPS-GL-04`, `OPS-GL-05`, `DECISION-99A`,
  `CONTRACT-ABC-123`, `PO-ABC-123`, `EVT-ABC-123`, series `ABC` / `XYZ`
- Material surfaces: `USD 1,000`, `$1,000`, `5.5%`, `5.50%`,
  `12 June 2026`, `2026-06-12`, `19 June 2026`, `1,000 copies`,
  `version 2`, `version 3`

`IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK = true`

## Known limitations

- `current` validity is never extracted, so current-vs-superseded
  contradiction only fires for extracted `reversed` vs `superseded`.
- Deadline cue `by` remains a frozen word cue; unknown-role dates are
  dropped. Cue matching now uses word boundaries, so `maybe` / `overdue`
  no longer count as `by` / `due`.
- Three-segment `AA-BB-CC` anchors can match any such uppercase code
  that is not already claimed as S1/S2.
- Amount/percentage role uses a 40-character window; colliding cues in
  that window leave role UNKNOWN.
- Quoted or forwarded clauses inside `text` are extracted as current
  evidence. That follows the frozen input contract; it is not a silent
  authored-region layer.
- `replaced by` is not a frozen validity cue, so two versions stay
  AMBIGUOUS rather than selecting the later one.

## PRE_FREEZE_ADVERSARIAL_REVIEW

Review compared implementation modules to frozen `protocol.json`
(`627b02c4791b9b33a6681d37b18eac3b71ff31fa90d320b4b39c865f0bce5135`).
Protocol bytes were not changed.

### Issues found

- One textual identifier could populate S1 or S2 and also S3.
- `event` / `record` cues treated `id` as optional, so `event 12` could
  extract an event id.
- Single-word cues used substring matching (`by` inside `maybe`).
- Uniqueness used raw strings, so equivalent amounts/dates/percents
  became AMBIGUOUS instead of one known value.
- Multiple typed percentage values could leave a leftover first-window
  role as KNOWN.
- Walk inspected more than `inspection_k = 5`.
- P6 did not order-deduplicate input rank lists.
- `supersedes` (verb) was not recognized as the frozen superseded class.

### Fixes made

- Extracted-evidence precedence: S1/S2 spans and normalized ids suppress
  the same token as S3.
- Event-id cues require `event-id` or `record-id`.
- Word-boundary matching for single-word cues.
- Canonical-key uniqueness after typed extraction.
- Ambiguous values force the paired role to AMBIGUOUS.
- `supersedes` maps to the existing superseded validity class.
- Walk capped at 5; P6 unique-preserve; public APIs reject gold kwargs.

### Unresolved limitations

- Quoted/historical clauses inside `text` still extract. Acceptable:
  frozen Hybrid `text` is already the current record body; adding
  authored-region semantics would broaden the protocol.
- No frozen chronology resolver for old/new/superseding values.
  Remaining AMBIGUOUS is required conservatism, not a blocker.
- `by` as a deadline word cue is still broad English. Acceptable: it is
  a frozen cue; unknown-role dates still drop.
- Three-segment codes remain a closed regex, not open phrase matching.

These limitations are not implementation-blocking under the frozen
contract.

### Status after review

`HYBRID_IMPLEMENTATION_PRE_FREEZE_REVIEW_PASSED`

These bugs were fixed before implementation freeze, from the contract
review, not from benchmark data:

- cross-slot S1/S2/S3 collision
- event/record id cue strictness
- word-boundary cue handling
- canonical uniqueness
- percentage-role ambiguity
- walk inspection cap
- P6 order deduplication
- runtime gold-field rejection

No benchmark rows. No model execution. No development scoring.

## IMPLEMENTATION_FREEZE

**Status:** `IMPLEMENTATION_FROZEN_BENCHMARK_NOT_CREATED`

| Field | Value |
|---|---|
| benchmark_status | `NOT_CREATED` |
| development_status | `NOT_SCORED` |
| final_status | `NOT_CREATED` |
| fixtures | `IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK = true` |

After this implementation freeze, benchmark construction and scoring may
**not** change the frozen deterministic implementation.

If a genuine implementation bug is discovered after benchmark creation:

- do not patch in place
- do not continue scoring as if nothing happened
- stop the experiment
- document the issue
- require a new preregistered implementation version / experiment if needed

No post-benchmark tuning.
