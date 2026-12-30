# Evidence Retrieval v1 — experiment protocol

Independent candidate-generation experiment on branch
`experiment/evidence-retrieval-v1`, from `main` @
`0aa8571c4ec22f11934b3664f0c4f474ca6319b9`.

This is **not** semantic-decision v4. Historical v1/v2/v3 results are not
reinterpreted. Production is unchanged.

## Research question

Can a frozen embedding representation retrieve semantically relevant prior
email context/evidence materially better than a lexical baseline, especially
when relevant context is expressed with different wording?

Embeddings are used as:

current email/query → semantic retrieval → historical evidence candidates
→ later deterministic/evidence validation.

They are **not** a trusted semantic decision.

## Frozen representation

Exactly one retrieval instruction, frozen before any scoring:

`Represent this professional email text for retrieving semantically related prior email context and evidence.`

SHA-256: `f9811f40a81dc4bcc7b27c00b399884c608f49c6b7b84ab8e9f9beaa9c60f32a`

| Field | Frozen value |
|---|---|
| Model | `Qwen/Qwen3-Embedding-0.6B` |
| Revision | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Tokenizer revision | same SHA |
| Format | query `Instruct: {instruction}\nQuery:{text}`; document raw text |
| Query/corpus | asymmetric; documents are unprefixed |
| Device | CPU |
| Padding | left |
| Pooling | last-token |
| Normalization | explicit L2 |
| Max length | 8192 |
| Truncation | reject overlength |
| trust_remote_code | false |
| HF cache | `$HOME/.cache/huggingface` |
| Offline | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |

If the pinned snapshot is missing locally, evaluation must STOP. No download.

## Lexical baseline

Deterministic BM25. `k1 = 1.5`, `b = 0.75`. Tokenization: lowercase, split on
non-alphanumeric ASCII, no stemming, no stopword list, no learned features.

## Hybrid

Exactly one hybrid: Reciprocal Rank Fusion, `k = 60`, equal BM25 and embedding
rank contribution. No alpha tuning.

## Metrics

Per candidate: Recall@1/3/5, MRR, nDCG@5, median and mean first-relevant rank,
`hard_negative_above_all_relevant_rate`.

nDCG treatment: binary. RELEVANT gain = 1. AMBIGUOUS and IRRELEVANT gain = 0.
Multi-relevance queries use the same binary gains; every RELEVANT item is
equally useful. AMBIGUOUS ranks are reported separately.

A **genuine semantic win** requires recovery of a RELEVANT item in top-5, and
either the loser recovers none in top-5 or the winner’s first-relevant rank is
at least 3 positions better and still in top-5. Tiny rank differences while
both recover in top-5 are ties.

## Development opening gate (frozen before scoring)

Open final only if embedding **or** RRF satisfies all of:

- Recall@5 ≥ 0.75
- ≥ 3 genuine semantic wins over BM25
- those wins span ≥ 2 hard categories
- no catastrophic lexical_easy regression
- no obvious unrelated-retrieval collapse

This is permission to open final, not KEEP evidence.

## Final success gate (frozen before scoring; not applied in this task)

Pure embedding may be `KEEP_FOR_CANDIDATE_GENERATION` only if final satisfies
all of: Recall@5 ≥ 0.90, Recall@3 ≥ 0.80, MRR ≥ 0.65, ≥ 3 genuine semantic
wins over BM25 spanning ≥ 3 hard categories, no catastrophic lexical_easy
regression, and hard-negative-above-all-relevant behaviour is reported and
acceptably low.

Hybrid `KEEP_HYBRID_FOR_CANDIDATE_GENERATION` requires the same reliability
gates, material improvement over BM25, and not being identical to the
strongest component everywhere.

Otherwise `REJECT_TESTED_RETRIEVAL_DESIGN` or `INCONCLUSIVE`.

These decisions do **not** authorise production integration.

## This task

Development was scored after freeze. Final remains permanently
`SEALED_UNOPENED`. Final rankings were not inspected.

See [`AMENDMENT.md`](AMENDMENT.md) for the document-side contract correction.
The original development run is historical pre-amendment evidence.
Canonical closeout: [`FINAL.md`](FINAL.md).

Code: [`experiments/embeddings/candidate_generation/evidence_retrieval/`](../../../../experiments/embeddings/candidate_generation/evidence_retrieval/).
Dataset: [`DATASET.md`](DATASET.md).
Development record: [`DEVELOPMENT.md`](DEVELOPMENT.md).
