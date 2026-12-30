# Semantic Linking v1 — closeout

**Status:** `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`

Within deterministic context-constrained candidate pools, Qwen semantic
ranking showed meaningful aggregate improvement over BM25 and produced two
genuine semantic wins across two hard categories. However, the preregistered
development gate required at least three genuine semantic wins, and the
development evidence also showed hard-negative and reference-resolution
failure modes. The experiment therefore does not justify opening the sealed
final set.

- Development Recall@1 / Recall@3 / MRR floors were met.
- The genuine-win breadth gate failed (`genuine_semantic_wins=2`; required ≥3).
- Wins spanned two hard categories: `same_project_wrong_decision` and
  `temporally_close_events`.
- Final was therefore not opened.

This does **not** claim that embeddings do not work, that semantic linking is
disproven, that Qwen is generally worse than BM25, or that production linking
is justified.

## Canonical representation

Asymmetric Qwen retrieval contract, frozen before scoring:

- Query: `Instruct: <frozen linking instruction>\nQuery:<current email/reference>`
- Document: raw historical-event text, no instruction/prefix

Instruction:

`Represent this professional email reference for identifying the prior event, decision, or commitment it refers to.`

SHA-256: `65073ff00f069332997c9b676e24b9623e9c4605f761a662274f8c820da7d2fb`

Model: `Qwen/Qwen3-Embedding-0.6B` revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`.

Ranking is inside frozen deterministic candidate pools only. Embedding does
not determine identity or trusted links.

## Canonical development metrics

| Candidate | R@1 | R@3 | R@5 | MRR | nDCG@3 | nDCG@5 | HN-above-all |
|---|---|---|---|---|---|---|---|
| BM25 | 0.542 | 0.833 | 0.917 | 0.741 | 0.741 | 0.777 | 0.167 |
| Qwen | 0.625 | 0.917 | 1.000 | 0.812 | 0.824 | 0.860 | 0.333 |
| RRF | 0.625 | 1.000 | 1.000 | 0.806 | 0.855 | 0.855 | 0.333 |

Qwen ΔMRR vs BM25 = **+0.071**. Qwen ΔRecall@1 vs BM25 = **+0.083**.

Bootstrap 95% CI (Qwen − BM25): ΔMRR `[−0.042, +0.235]`; ΔRecall@1
`[0.000, +0.250]`.

## Genuine semantic wins

| Family | Category | BM25 | Qwen |
|---|---|---:|---:|
| SLDEV07 | `same_project_wrong_decision` | 7 | 1 |
| SLDEV11 | `temporally_close_events` | 4 | 2 |

`genuine_semantic_wins=2`. The frozen development gate required ≥3. The gate
was not changed after seeing development.

## Failure modes

- **SLDEV03** `indirect_reference` — Qwen top-1 hard negative
- **SLDEV04** `sparse_reference` — Qwen rank 4 vs BM25 rank 2
- **SLDEV10** `numerical_attribute_hard_negative` — wrong 6% instance ranks
  above gold 5.5%
- **SLDEV11** — Qwen improves materially but still ranks a nearby outage first

## Final

`SEALED_UNOPENED`. `final_scored=false`. `final_rankings_inspected=false`.
No `runs/final/` directory. No final ranking artifact.

Family-level development record:
[`DEVELOPMENT.md`](DEVELOPMENT.md).

Machine-readable closeout:
[`FINAL.json`](../../../../experiments/embeddings/candidate_generation/semantic_linking/FINAL.json).
