# Evidence Retrieval v1

Independent candidate-generation experiment. Not a semantic-decision v4.
Not production. Final is **SEALED_UNOPENED**.

Research question:

> Can a frozen embedding representation retrieve semantically relevant prior
> email context/evidence materially better than a lexical baseline, especially
> when relevant context is expressed with different wording?

Role of embeddings: **retrieval of historical evidence candidates**, not a
trusted semantic decision. Later deterministic / evidence validation retains
authority. This task does not integrate retrieval into production.

## Status

**CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**

Canonical closeout: [`FINAL.json`](FINAL.json),
[`docs/embeddings/candidate_generation/evidence_retrieval/FINAL.md`](../../../../docs/embeddings/candidate_generation/evidence_retrieval/FINAL.md).

Final remains permanently `SEALED_UNOPENED` (`final_scored=false`). Development
Recall@5 passed the numeric floor, but genuine semantic wins over BM25 did not
meet the frozen opening gate. See
[`docs/embeddings/candidate_generation/evidence_retrieval/DEVELOPMENT.md`](../../../../docs/embeddings/candidate_generation/evidence_retrieval/DEVELOPMENT.md).

Semantic Linking = **CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**
Semantic Deduplication = **CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**

## Frozen representation

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-Embedding-0.6B` |
| Model / tokenizer revision | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Instruction | `Represent this professional email text for retrieving semantically related prior email context and evidence.` |
| Instruction SHA-256 | `f9811f40a81dc4bcc7b27c00b399884c608f49c6b7b84ab8e9f9beaa9c60f32a` |
| Format | query: `Instruct: {instruction}\nQuery:{text}`; document: raw text, no prefix |
| Device | CPU |
| Padding | left |
| Pooling | last-token |
| Normalization | L2 |
| Max length | 8192, `reject_overlength` |
| `trust_remote_code` | false |

Do not reuse the historical communicative-act instruction.

## Candidates

A. Deterministic BM25 (`k1=1.5`, `b=0.75`)
B. Frozen Qwen cosine retrieval
C. Reciprocal Rank Fusion (`k=60`, equal BM25 / embedding ranks)

No learned reranker. No alpha tuning. No instruction shopping on benchmark data.

## Vector cache

Namespace: `evidence_retrieval_v1` (local, gitignored). Cache is checked
**before** any Qwen instantiation. 100% cache hit must not load the model.

## Protocol freeze

[`config.json`](config.json) and [`freeze_manifest.json`](freeze_manifest.json)
were written **before** development metrics were inspected. Final status at
freeze: `SEALED_UNOPENED`.

## Commands

```bash
python3 experiments/embeddings/candidate_generation/evidence_retrieval/run_freeze.py
HF_HOME="$HOME/.cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  .venv/bin/python experiments/embeddings/candidate_generation/evidence_retrieval/run_development.py
python3 -m pytest tests/embeddings/candidate_generation/test_evidence_retrieval.py -q
```

Do not pass `--split final`.
