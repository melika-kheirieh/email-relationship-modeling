# Semantic Deduplication v1

Independent candidate-generation experiment. Not Evidence Retrieval v2.
Not Semantic Linking v2. Not a semantic-decision experiment. Not production.

Research question:

> After deterministic scope constraints have already reduced knowledge
> records to a small set of plausible duplicate candidates, can a frozen
> embedding representation rank records describing the SAME underlying
> event, decision, commitment, or fact materially better than a lexical
> baseline, while avoiding systematic confusion with semantically similar
> but materially DISTINCT records?

Role of embeddings: **rank duplicate candidates inside a frozen
deterministic pool**. Embedding must never merge records, override
identity, or establish trusted knowledge.

## Status

**CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**

Canonical closeout: [`FINAL.json`](FINAL.json),
[`docs/embeddings/candidate_generation/semantic_deduplication/FINAL.md`](../../../../docs/embeddings/candidate_generation/semantic_deduplication/FINAL.md).

Development was scored after a complete freeze. Final remains
`SEALED_UNOPENED` (`final_scored=false`). See
[`docs/embeddings/candidate_generation/semantic_deduplication/DEVELOPMENT.md`](../../../../docs/embeddings/candidate_generation/semantic_deduplication/DEVELOPMENT.md).

Evidence Retrieval = **CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**
Semantic Linking = **CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**

## Frozen representation

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-Embedding-0.6B` |
| Model / tokenizer revision | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Instruction | `Represent this professional knowledge record for identifying another record that describes the same underlying event, decision, commitment, or fact.` |
| Instruction SHA-256 | `64c6fa496e3a8af60fb63cd3f5488cc8df96fc61308b3ad04ac6a8493fd8d051` |
| Format | query: `Instruct: {instruction}\nQuery:{text}`; document: raw text, no prefix |
| Device | CPU |
| Padding | left |
| Pooling | last-token |
| Normalization | L2 |
| Max length | 8192, `reject_overlength` |
| `trust_remote_code` | false |
| Cache namespace | `semantic_deduplication_v1` |

## Protocol

36 independent fictional knowledge-record families (12 development / 24
final; 9+18 MATCH, 3+6 NO-MATCH). Candidate pools are constructed from
explicit metadata only. BM25 (`k1=1.5`, `b=0.75`), Qwen cosine, and RRF
(`k=60`) share the frozen pool.

KEEP names (`KEEP_FOR_SEMANTIC_DEDUP_CANDIDATE_GENERATION`,
`KEEP_HYBRID_FOR_SEMANTIC_DEDUP_CANDIDATE_GENERATION`) were not applied.
No production integration.
