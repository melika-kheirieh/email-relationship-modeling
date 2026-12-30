# Embedding evaluation

Development-only. Nothing in this namespace is imported by `submission/src/`
or `tools/run_full.sh`.

**Program status:** `CLOSED_NO_INTEGRATION`

```
Embeddings
├── Semantic Decision          CLOSED_NO_INTEGRATION
│   ├── 01 Prototype Margin    historical v1 — REJECT / INCONCLUSIVE
│   ├── 02 Encoder Comparison  historical v2 — all DROP
│   └── 03 Linear Probe        historical v3 — REJECT
│
├── Candidate Generation       CLOSED_NO_INTEGRATION
│   ├── Evidence Retrieval     CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED
│   ├── Semantic Linking       CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED
│   └── Semantic Deduplication CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED
│
└── Hybrid Verification        CLOSED_NO_INTEGRATION
    ├── Verified Semantic Deduplication
    │                          CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED
    │                          decision REJECT_HYBRID; final SEALED_UNOPENED
    └── Graph Identity Verified Retrieval
                               CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED
                               decision REJECT_GRAPH_IDENTITY_HYBRID
                               final SEALED_UNOPENED
```

Program summary: [`FINAL.json`](FINAL.json).
Historical semantic-decision closeout (byte-for-byte preserved):
[`semantic_decision/FINAL.json`](semantic_decision/FINAL.json).
Hybrid closeouts:
[`hybrid/verified_semantic_deduplication/FINAL.json`](hybrid/verified_semantic_deduplication/FINAL.json),
[`hybrid/graph_identity_verified_retrieval/FINAL.json`](hybrid/graph_identity_verified_retrieval/FINAL.json).
Human synthesis: [`docs/embeddings/FINAL.md`](../../docs/embeddings/FINAL.md).
Hybrid human closeouts:
[`docs/embeddings/hybrid/verified_semantic_deduplication/FINAL.md`](../../docs/embeddings/hybrid/verified_semantic_deduplication/FINAL.md),
[`docs/embeddings/hybrid/graph_identity_verified_retrieval/FINAL.md`](../../docs/embeddings/hybrid/graph_identity_verified_retrieval/FINAL.md).
Portability (cross-cutting runtime, not a scientific sub-experiment):
[`docs/embeddings/PORTABILITY.md`](../../docs/embeddings/PORTABILITY.md).

## Semantic decision

Closed research program. Do not retune. Do not integrate.

| Path | Historical | Result |
|---|---|---|
| [`semantic_decision/01_prototype_margin/`](semantic_decision/01_prototype_margin/) | v1 | candidate REJECT; representation INCONCLUSIVE |
| [`semantic_decision/02_encoder_comparison/`](semantic_decision/02_encoder_comparison/) | v2 | e5-small / e5-base / Qwen DROP |
| [`semantic_decision/03_linear_probe/`](semantic_decision/03_linear_probe/) | v3 | confirmation OPENED_AND_SCORED_ONCE; REJECT |

See [`semantic_decision/README.md`](semantic_decision/README.md).

## Candidate generation

Evidence Retrieval v1 is **CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**.
Final remains permanently `SEALED_UNOPENED`. Semantic Linking v1 is
**CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED** with final unopened. Semantic
Deduplication v1 is **CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED** with
final unopened. All three tested tracks failed their development gates. The
candidate-generation hypothesis is not generally disproven.

See [`candidate_generation/README.md`](candidate_generation/README.md).

## Hybrid verification

Later end-to-end architecture validation, not a third representation role.
Embeddings were candidate generation only; deterministic verification
retained trusted-decision authority.

Verified Semantic Deduplication is
**CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**. Development gate failed.
Final remains `SEALED_UNOPENED`. Decision: `REJECT_HYBRID`.

Graph Identity Verified Retrieval is a later independent experiment,
**CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED**. Safety and review-burden
clauses passed on development; the incremental-value gate failed because
BM25 already ranked every MATCH gold at rank 1. Final remains
`SEALED_UNOPENED`. Decision: `REJECT_GRAPH_IDENTITY_HYBRID`.

Neither result disproves hybrid retrieval or embeddings generally.

See [`hybrid/README.md`](hybrid/README.md).

No further embedding experiment is currently planned.
