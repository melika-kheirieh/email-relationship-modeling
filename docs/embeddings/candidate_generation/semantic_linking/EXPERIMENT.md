# Semantic Linking v1 — experiment protocol

Independent context-constrained candidate-generation experiment on branch
`experiment/semantic-linking-v1`, from `main` @
`4ed06ae437967d4e1f52af2ea97f9fe00b2302d1`.

This is **not** Evidence Retrieval v2 and **not** semantic-decision v4.
Historical v1/v2/v3 results are not reinterpreted. Evidence Retrieval remains
`CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`. Production is unchanged.

## Research question

After deterministic context constraints have already reduced historical email
knowledge to a small set of plausible prior events, can a frozen embedding
representation rank the truly referenced event materially better than a
lexical baseline?

## Architecture under test

```
current email/reference
        ↓
deterministic context constraints
        ↓
small plausible historical-event candidate pool
        ↓
semantic ranking
        ↓
evidence / attribute verification
        ↓
trusted link or abstention
```

Embedding is **only a candidate ranker inside a frozen pool**. It must not
determine identity, override permissions, establish trusted relationship
edges, perform final event linking, merge knowledge records, or bypass
temporal / entity / evidence validation.

This experiment stops at ranking. It does not open trusted linking.

## Scientific difference from Evidence Retrieval

Evidence Retrieval v1 ranked a query against a large shared historical corpus.

Semantic Linking v1 ranks a current email/reference **only inside a small
deterministic pre-eligible candidate set**. Membership is not embedding
similarity, BM25 rank, or gold labels. BM25 IDF is computed on that query's
pool only.

The question is event/reference resolution: which of these contextually
plausible historical events is the current email actually referring to?

## Frozen representation

Exactly one linking instruction, frozen before any scoring:

`Represent this professional email reference for identifying the prior event, decision, or commitment it refers to.`

SHA-256: `65073ff00f069332997c9b676e24b9623e9c4605f761a662274f8c820da7d2fb`

| Field | Frozen value |
|---|---|
| Model | `Qwen/Qwen3-Embedding-0.6B` |
| Revision | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Tokenizer revision | same SHA |
| Query format | `Instruct: {instruction}\nQuery:{text}` |
| Document format | raw candidate event text; no `Instruct:` / `Query:` prefix |
| Query/corpus | asymmetric; documents are unprefixed |
| Device | CPU |
| Padding | left |
| Pooling | last-token |
| Normalization | explicit L2 |
| Max length | 8192 |
| Truncation | `reject_overlength` |
| `trust_remote_code` | false |
| HF cache | `$HOME/.cache/huggingface` |
| Offline | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| Cache namespace | `semantic_linking_v1` |

If the pinned snapshot is missing locally, evaluation must STOP. No download.
Do not reuse Evidence Retrieval vectors unless every representation field is
identical. This experiment uses independent cache provenance.

## Baselines

A. Deterministic BM25. `k1 = 1.5`, `b = 0.75`. Tokenization: lowercase, split
on non-alphanumeric ASCII, no stemming, no stopword list. Collection = the
query's frozen candidate pool only.

B. Frozen Qwen cosine ranking of pool members.

C. Reciprocal Rank Fusion, `k = 60`, equal BM25 and embedding rank
contribution. No alpha tuning.

## Metrics

Primary: Recall@1, Recall@3, MRR.

Secondary: Recall@5, nDCG@3, nDCG@5.

Also: mean and median first-relevant rank, hard-negative-above-all-relevant
rate, exact-link accuracy for single-gold-event families.

nDCG treatment: binary. RELEVANT gain = 1. AMBIGUOUS and IRRELEVANT gain = 0.
Multi-relevance queries use the same binary gains; every RELEVANT item is
equally useful. Recall@k is `|retrieved RELEVANT ∩ top-k| / |RELEVANT|`.
AMBIGUOUS ranks are reported separately and do not contribute to Recall, MRR,
nDCG, first-relevant rank, or exact-link accuracy.

A **genuine semantic win** of A over B requires that A recovers at least one
RELEVANT item in top-3, AND either B recovers none in top-3 OR
(A first-relevant rank + 3 ≤ B first-relevant rank AND A first-relevant rank
≤ 3). Rank 3→2 while both already recover in top-3 is a TIE, not a genuine
win.

Family outcomes: `LEXICAL_WIN`, `EMBEDDING_WIN`, `HYBRID_WIN`, `TIE`,
`ALL_FAIL`.

Paired family-level bootstrap: 10000 resamples, seed `20260901`, 95% CI for
ΔMRR and ΔRecall@1 (Qwen−BM25 and RRF−BM25). Bootstrap is supporting evidence
only. Gates are not modified after seeing development.

## Development opening gate (frozen before scoring)

Open final only if Qwen **or** RRF satisfies all of:

1. Recall@1 ≥ 0.60
2. Recall@3 ≥ 0.85
3. MRR ≥ 0.70
4. ≥ 3 genuine semantic wins over BM25
5. those wins span ≥ 2 HARD categories
6. no catastrophic lexical_easy regression
7. no repeated false linking to same-entity/wrong-event candidates

This gate is **permission to consider opening final**. It is not a KEEP /
integration decision.

## Final KEEP gate (frozen, not applied in this task)

Qwen may become `KEEP_FOR_CONSTRAINED_SEMANTIC_LINKING` only if sealed final
satisfies all of:

- Recall@1 ≥ 0.75
- Recall@3 ≥ 0.90
- MRR ≥ 0.80
- absolute Recall@1 gain over BM25 ≥ 0.10 **or** absolute MRR gain ≥ 0.08
- ≥ 4 genuine semantic wins over BM25 spanning ≥ 3 hard categories
- no systematic same-entity/wrong-event false linking
- no catastrophic lexical_easy regression
- numerical-instance failure behavior explicitly reported

RRF may become `KEEP_HYBRID_FOR_CONSTRAINED_LINKING` only if it meets the same
reliability bar and materially improves over BM25 without cloning the stronger
component.

Otherwise: `REJECT_TESTED_LINKING_DESIGN` or `INCONCLUSIVE`.

Even a KEEP result would **not** authorise production trusted linking.

Final remains `SEALED_UNOPENED` (`final_scored=false`) in this task.

## Claim boundaries

A passing development gate does not mean embeddings should perform trusted
event linking. Ranking inside a deterministic pool is not identity, is not a
relationship edge, and is not production integration.

Code: [`experiments/embeddings/candidate_generation/semantic_linking/`](../../../../experiments/embeddings/candidate_generation/semantic_linking/).
