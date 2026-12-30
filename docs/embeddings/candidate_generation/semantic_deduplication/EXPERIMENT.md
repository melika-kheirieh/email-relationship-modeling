# Semantic Deduplication v1

Independent candidate-generation experiment. Not Evidence Retrieval v2.
Not Semantic Linking v2. Not a semantic-decision experiment. Not production.

Final is **SEALED_UNOPENED** (`final_scored=false`) until a later authorised
task opens it. This document freezes the protocol before development scoring.

## Research question

After deterministic scope constraints have already reduced knowledge records
to a small set of plausible duplicate candidates, can a frozen embedding
representation rank records describing the SAME underlying event, decision,
commitment, or fact materially better than a lexical baseline, while avoiding
systematic confusion with semantically similar but materially DISTINCT records?

## Distinction from prior tracks

Evidence Retrieval asked: given a current query, retrieve relevant historical
evidence from a corpus.

Semantic Linking asked: given a current reference, identify which prior event
the reference points to.

Semantic Deduplication asks: given an incoming knowledge/event record,
identify whether another record describes the SAME underlying event/fact.

The core distinction is **event / knowledge-record identity**, not topical
relevance and not referential linking.

Example duplicate: two wordings of one approved pilot extension through
30 September.

Example distinct: a 5.5% pricing exception versus a 6% pricing exception.
Shallow semantic similarity must be punished.

## Architecture

```
incoming normalized knowledge record
        ↓
deterministic scope constraints
        ↓
small plausible duplicate-candidate pool
        ↓
semantic candidate ranking
        ↓
deterministic evidence / attribute verification
        ↓
merge candidate, human/review decision, or abstention
```

Embedding is **only a candidate generator / ranker**. It must never:

- decide that two records are duplicates
- merge records
- override identity, permissions, temporal constraints, or numerical/version
  differences
- establish trusted knowledge or relationship edges
- mutate production state

Even a later KEEP would mean: embedding may propose duplicate candidates
only. Evidence/attribute verification retains authority.

## Frozen representation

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
| Cache namespace | `semantic_deduplication_v1` |

Cache lookup occurs before any model load. A 100% cache hit must not
instantiate Qwen. Ranking sees only the frozen textual `text` field.

## Baselines

- **BM25**: `k1=1.5`, `b=0.75`, lowercase ASCII alphanumeric tokens, no
  stemming or stopword tuning, collection = that query's frozen pool only.
- **Qwen**: normalized cosine ranking under the frozen representation.
- **RRF**: equal-weight fusion of BM25 and Qwen ranks, `k=60`. No alpha
  tuning, no learned reranker, no threshold tuning.

## Metrics

MATCH families: Recall@1/3/5, MRR, nDCG@3/5, first-DUPLICATE rank,
exact duplicate top-1 accuracy on single-gold cases, hard-negative-above-all-duplicate
rate, and duplicate-vs-distinct pairwise preference accuracy (ties = 0.5;
macro-average of family-level values). Only DUPLICATE is relevant.
AMBIGUOUS is not relevant.

NO-MATCH families have no retrieval positive. Report top-1 id/class,
dangerous-near-duplicate flags, max Qwen cosine, top-3 dangerous count, and
`dangerous_top1_rate`. Do not fabricate Recall/MRR.

Genuine semantic win (frozen): first-DUPLICATE rank of A is <= 3 AND either
B has no DUPLICATE in top-3 OR A improves first-DUPLICATE rank by at least 3
positions. 3→2 or 2→1 is TIE, not a genuine win.

Bootstrap: paired family-level, MATCH only, 10000 resamples, seed 20260901.
Supporting evidence only; gates are not retuned from CIs.

## Development opening gate

Qwen or RRF may earn permission to consider opening final only if ALL hold
on development MATCH families:

1. Recall@1 >= 0.67
2. Recall@3 >= 0.89
3. MRR >= 0.75
4. pairwise preference accuracy >= 0.85
5. at least 3 genuine semantic wins over BM25
6. genuine wins span at least 2 HARD MATCH categories
7. no catastrophic `lexical_duplicate` regression
8. `dangerous_top1_rate` on the 3 NO-MATCH development controls <= 1/3
9. no repeated numerical/version/instance confusion (>= 2 independent
   development families with the same material failure pattern)

This gate does not authorize KEEP or production integration.

## Final KEEP gate

Frozen before development. Not applied in this task. Final remains sealed.

Qwen may become `KEEP_FOR_SEMANTIC_DEDUP_CANDIDATE_GENERATION` only if sealed
final later satisfies the frozen KEEP bar in `config.json`. RRF may become
`KEEP_HYBRID_FOR_SEMANTIC_DEDUP_CANDIDATE_GENERATION` only under the same
reliability and safety bar and a material improvement over BM25. Otherwise
`REJECT_TESTED_DEDUP_DESIGN` or `INCONCLUSIVE`. No result authorizes
automatic merge.

## Claim boundaries

This experiment does not claim that embeddings work in general, that
duplicate merging is justified, or that production identity/threading should
change.
