# Semantic Linking v1

Independent context-constrained candidate-generation experiment. Not Evidence
Retrieval v2. Not a semantic-decision experiment. Not production. Final is
**SEALED_UNOPENED**.

Research question:

> After deterministic context constraints have already reduced historical
> email knowledge to a small set of plausible prior events, can a frozen
> embedding representation rank the truly referenced event materially better
> than a lexical baseline?

Role of embeddings: **rank inside a frozen deterministic candidate pool**,
not trusted identity, not a relationship edge, and not production linking.
Later evidence / attribute verification would still be required.

## Status

**CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**

Canonical closeout: [`FINAL.json`](FINAL.json),
[`docs/embeddings/candidate_generation/semantic_linking/FINAL.md`](../../../../docs/embeddings/candidate_generation/semantic_linking/FINAL.md).

Final remains permanently `SEALED_UNOPENED` (`final_scored=false`). Development
Recall@1 / Recall@3 / MRR met the numeric floors, but genuine semantic wins
over BM25 did not (2 < 3). See
[`docs/embeddings/candidate_generation/semantic_linking/DEVELOPMENT.md`](../../../../docs/embeddings/candidate_generation/semantic_linking/DEVELOPMENT.md).

The frozen KEEP names (`KEEP_FOR_CONSTRAINED_SEMANTIC_LINKING`,
`KEEP_HYBRID_FOR_CONSTRAINED_LINKING`) were not applied.

Evidence Retrieval = **CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**
Semantic Deduplication = **CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**

## Frozen representation

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-Embedding-0.6B` |
| Model / tokenizer revision | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Instruction | `Represent this professional email reference for identifying the prior event, decision, or commitment it refers to.` |
| Instruction SHA-256 | `65073ff00f069332997c9b676e24b9623e9c4605f761a662274f8c820da7d2fb` |
| Format | query: `Instruct: {instruction}\nQuery:{text}`; document: raw text, no prefix |
| Device | CPU |
| Padding | left |
| Pooling | last-token |
| Normalization | L2 |
| Max length | 8192, `reject_overlength` |
| `trust_remote_code` | false |

Do not reuse the Evidence Retrieval or communicative-act instructions.

## Candidates

A. Deterministic BM25 (`k1=1.5`, `b=0.75`), pool-local collection
B. Frozen Qwen cosine ranking inside the same pool
C. Reciprocal Rank Fusion (`k=60`, equal BM25 / embedding ranks)

No learned reranker. No alpha tuning. No instruction shopping on benchmark data.

## Vector cache

Namespace: `semantic_linking_v1` (local, gitignored). Cache is checked
**before** any Qwen instantiation. 100% cache hit must not load the model.

## Protocol freeze

[`config.json`](config.json) and [`freeze_manifest.json`](freeze_manifest.json)
were written **before** development metrics were inspected. Final status at
freeze: `SEALED_UNOPENED`.

## Commands

```bash
python3 experiments/embeddings/candidate_generation/semantic_linking/run_freeze.py
HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  .venv/bin/python experiments/embeddings/candidate_generation/semantic_linking/run_development.py
python3 -m pytest tests/embeddings/candidate_generation/test_semantic_linking.py -q
```

Do not pass `--split final`.
