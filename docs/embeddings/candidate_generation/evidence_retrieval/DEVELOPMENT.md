# Evidence Retrieval v1 — development record

Development was scored **after** the complete benchmark and protocol were
frozen. Final remains **SEALED_UNOPENED**. Final rankings were not inspected.

A later **representation-contract amendment** corrected document encoding to
the canonical Qwen3 retrieval contract (query Instruct/Query; document raw).
The original development run is preserved as
[`development_pre_amendment.json`](../../../../experiments/embeddings/candidate_generation/evidence_retrieval/development_pre_amendment.json).
The amendment did not change the benchmark, BM25, RRF, metrics, or gates.

State: **CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**

Development opening gate: **FAILED** (`DO_NOT_OPEN_FINAL`). Canonical closeout:
[`FINAL.md`](FINAL.md). This is not KEEP. This is not production integration.

## Amendment

`amendment_reason`: document side was encoded with query instruction; corrected
to canonical query-instructed / document-unprefixed Qwen retrieval contract.

Development metrics had already been observed. Final rankings had not.
No benchmark or gate choice was changed after seeing development.

## Gate application (unchanged rule, post-amendment scores)

| Check | Embedding | RRF |
|---|---|---|
| Recall@5 | 0.75 pass | 0.75 pass |
| Genuine semantic wins over BM25 | 1 fail (need 3) | 1 fail (need 3) |
| Hard categories with those wins | sparse_context only | sparse_context only |
| Catastrophic lexical_easy regression | no | no |
| Unrelated-retrieval collapse | no | no |
| Candidate passes | no | no |

Verdict: **DO_NOT_OPEN_FINAL**

Pre-amendment verdict was also **DO_NOT_OPEN_FINAL**.

## Overall development metrics

| Metric | BM25 | Old embedding | Corrected embedding | Old RRF | Corrected RRF |
|---|---|---|---|---|---|
| Recall@1 | 0.30 | 0.55 | 0.45 | 0.65 | 0.35 |
| Recall@3 | 0.65 | 0.75 | 0.75 | 0.85 | 0.75 |
| Recall@5 | 0.75 | 0.85 | 0.75 | 0.85 | 0.75 |
| MRR | 0.491 | 0.738 | 0.645 | 0.788 | 0.582 |
| nDCG@5 | 0.537 | 0.731 | 0.638 | 0.774 | 0.588 |
| Median first-relevant rank | 3.0 | 1.0 | 1.5 | 1.0 | 2.0 |
| Mean first-relevant rank | 10.0 | 2.2 | 5.0 | 3.5 | 5.0 |
| HN above all relevant | 0.70 | 0.20 | 0.40 | 0.20 | 0.60 |

BM25 reproduced identically. Embedding/RRF changes are attributable only to
encoding corpus documents as raw text instead of Instruct/Query.

## Family comparison

| Family | Category | BM25 | Old emb | New emb | Old RRF | New RRF | Old outcome | New outcome |
|---|---|---|---|---|---|---|---|---|
| QDEV01 | lexical_easy | 1 | 1 | 1 | 1 | 1 | TIE | TIE |
| QDEV02 | paraphrase | 3 | 1 | 1 | 1 | 2 | TIE | TIE |
| QDEV03 | vocabulary_shift | 3 | 1 | 2 | 1 | 2 | TIE | TIE |
| QDEV04 | indirect_reference | 1 | 2 | 26 | 1 | 9 | TIE | LEXICAL_WIN |
| QDEV05 | same_entity_wrong_event | 4 | 2 | 2 | 2 | 3 | TIE | TIE |
| QDEV06 | same_topic_wrong_decision | 1 | 1 | 1 | 1 | 1 | TIE | TIE |
| QDEV07 | same_act_wrong_subject | 2 | 1 | 1 | 1 | 1 | TIE | TIE |
| QDEV08 | semantically_close_hard_negative | 75 | 8 | 12 | 23 | 27 | ALL_FAIL | ALL_FAIL |
| QDEV09 | multi_relevance | 3 | 1 | 1 | 1 | 1 | TIE | TIE |
| QDEV10 | sparse_context | 7 | 4 | 3 | 3 | 3 | EMBEDDING_WIN | EMBEDDING_WIN |

Genuine semantic-win families: **QDEV10 only** (sparse_context).

Lexical-regression families after correction: **QDEV04** (indirect_reference).
Not a catastrophic lexical_easy regression; lexical_easy remained rank 1.

The QDEV04 drop (embedding 2 → 26) is the clearest document-side effect: the
underspecified “Thursday hallway” query no longer matches prefixed document
text. Hard-negative-above-all-relevant rose for embedding (0.20 → 0.40).

## Provenance

Pre-amendment encode used Instruct/Query on both sides (135 misses).

Amended encode: query 10 legacy cache reuses (same query contract); document
125 misses (prefixed document vectors were not reused). Qwen loaded once from
the local pinned snapshot, ~19.6s encode, dim 1024, truncated=0.

Replay: 125 document hits + 10 query hits, model loader not called.

Final was not scored.
