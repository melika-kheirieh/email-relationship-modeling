# Candidate generation

Embedding proposes semantically relevant candidates. Evidence / identity /
temporal / deterministic validation retains authority.

Candidate-generation-only authority remains a hypothesis. Evidence Retrieval
v1 and Semantic Linking v1 are both closed at development with finals
unopened. Semantic Deduplication v1 is
**CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED** with final unopened. This
does not disprove the candidate-generation hypothesis.

## Tracks

| Track | Status |
|---|---|
| Evidence Retrieval | CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED |
| Semantic Linking | CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED |
| Semantic Deduplication | CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED |

Evidence Retrieval v1 used frozen Qwen retrieval against BM25 and RRF on a
new independent benchmark. Development Recall@5 met the floor, but genuine
semantic-win breadth did not. Final remains permanently `SEALED_UNOPENED`.
See [`evidence_retrieval/`](evidence_retrieval/).

Semantic Linking v1 ranked current-email references **inside frozen
deterministic candidate pools**. Development Recall@1 / Recall@3 / MRR met
the numeric floors, and Qwen produced two genuine hard-category wins, but the
preregistered gate required three. Final remains `SEALED_UNOPENED`. See
[`semantic_linking/`](semantic_linking/) and
[`docs/embeddings/candidate_generation/semantic_linking/FINAL.md`](../../../docs/embeddings/candidate_generation/semantic_linking/FINAL.md).

Semantic Deduplication v1 scored development only. Final remains
`SEALED_UNOPENED`. See [`semantic_deduplication/`](semantic_deduplication/)
and
[`docs/embeddings/candidate_generation/semantic_deduplication/FINAL.md`](../../../docs/embeddings/candidate_generation/semantic_deduplication/FINAL.md).
