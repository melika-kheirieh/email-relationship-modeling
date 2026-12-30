# Embeddings

Program-level navigation for embedding evaluation. Production inference does
not import this namespace.

**Program status:** `CLOSED_NO_INTEGRATION`

Two conceptual embedding roles, plus one later end-to-end architecture check:

**Semantic decision** — the embedding representation contributes directly to a
trusted semantic label. Historical evidence: tested historical v1/v2/v3
designs were not reliable enough for integration.

**Candidate generation** — the embedding proposes semantically relevant
candidates. Evidence / identity / temporal / deterministic validation retains
authority. Evidence Retrieval, Semantic Linking, and Semantic Deduplication
are each `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`.

**Hybrid verification** — not a third representation role. It is an
end-to-end architecture validation: embeddings remain candidate generation
only, while a frozen deterministic verifier retains trusted accept / reject /
abstain / review authority. Two independent Hybrid experiments are closed:

- Verified Semantic Deduplication: `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`;
  decision `REJECT_HYBRID`; final `SEALED_UNOPENED`.
- Graph Identity Verified Retrieval: `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`;
  decision `REJECT_GRAPH_IDENTITY_HYBRID`; final `SEALED_UNOPENED`.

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

[`FINAL.md`](FINAL.md) is the program-level synthesis.
[`semantic_decision/FINAL.md`](semantic_decision/FINAL.md) is the historical
semantic-decision closeout.
[`hybrid/verified_semantic_deduplication/FINAL.md`](hybrid/verified_semantic_deduplication/FINAL.md)
is the first Hybrid closeout.
[`hybrid/graph_identity_verified_retrieval/FINAL.md`](hybrid/graph_identity_verified_retrieval/FINAL.md)
is the Graph Identity Hybrid closeout. [`PORTABILITY.md`](PORTABILITY.md) is
cross-cutting runtime documentation, not a scientific sub-experiment.

Machine-readable program state:
[`experiments/embeddings/FINAL.json`](../../experiments/embeddings/FINAL.json).
Preserved historical closeout:
[`experiments/embeddings/semantic_decision/FINAL.json`](../../experiments/embeddings/semantic_decision/FINAL.json).
Hybrid closeouts:
[`experiments/embeddings/hybrid/verified_semantic_deduplication/FINAL.json`](../../experiments/embeddings/hybrid/verified_semantic_deduplication/FINAL.json),
[`experiments/embeddings/hybrid/graph_identity_verified_retrieval/FINAL.json`](../../experiments/embeddings/hybrid/graph_identity_verified_retrieval/FINAL.json).

Code: [`experiments/embeddings/`](../../experiments/embeddings/).
