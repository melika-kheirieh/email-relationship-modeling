# Evidence Retrieval v1 — closeout

**Status:** `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`

Qwen showed some aggregate retrieval signal relative to BM25, but the
corrected retrieval design did not demonstrate sufficiently broad or reliable
semantic wins on development data to justify opening the sealed final set.

- Development Recall@5 floor was met (0.75).
- The semantic-win breadth gate failed.
- Only one genuine semantic-win family (QDEV10).
- Only `sparse_context` produced a genuine win.
- Final was therefore not opened.

This does **not** claim that embeddings do not work for retrieval, that Qwen
is worse than lexical retrieval in general, that candidate-generation
embeddings are disproven, or that production integration is justified.

## Canonical representation

Corrected Qwen query/document **asymmetric** retrieval contract:

- Query: `Instruct: <frozen retrieval instruction>\nQuery:<query text>`
- Document: raw document text, no instruction/prefix

Model: `Qwen/Qwen3-Embedding-0.6B` revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`.

The pre-amendment symmetric Instruct/Query encode is historical provenance
only (`development_pre_amendment.json`). It is **not** the canonical result.

## Amendment history

Original development results were observed. The representation contract was
then objectively corrected. Benchmark, labels, gates, BM25, and RRF config
did not change. Final remained unopened throughout.

Preserved: `development_pre_amendment.json`, `config.pre_amendment.json`,
`freeze_manifest.pre_amendment.json`.

## Canonical development metrics

| Candidate | R@1 | R@3 | R@5 | MRR | nDCG@5 | HN-above-all |
|---|---|---|---|---|---|---|
| BM25 | 0.30 | 0.65 | 0.75 | 0.491 | 0.537 | 0.70 |
| Qwen corrected | 0.45 | 0.75 | 0.75 | 0.645 | 0.638 | 0.40 |
| RRF corrected | 0.35 | 0.75 | 0.75 | 0.582 | 0.588 | 0.60 |

Genuine semantic wins: **1**. Winning categories: `["sparse_context"]`.

## Final

`SEALED_UNOPENED`. `final_scored=false`. No final rankings exist.

Machine-readable closeout:
[`FINAL.json`](../../../../experiments/embeddings/candidate_generation/evidence_retrieval/FINAL.json).
