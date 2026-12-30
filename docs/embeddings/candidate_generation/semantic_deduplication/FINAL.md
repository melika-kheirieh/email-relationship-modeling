# Semantic Deduplication v1 — closeout

**Status:** `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`

Within deterministic scope-constrained duplicate-candidate pools, Qwen showed
meaningful semantic signal and materially improved several MATCH-family
aggregate metrics over BM25, including MRR and pairwise duplicate-vs-distinct
preference. However, the preregistered development gate was not met: Qwen
produced only one genuine semantic win, failed the NO-MATCH dangerous-top-1
safety requirement, and showed repeated material-instance confusion involving
dates, quantities, percentages, and repeated-event identity. The experiment
therefore does not justify opening the sealed final set or integrating
embedding-based deduplication.

- Development Recall@1 / Recall@3 floors were not met.
- MRR and pairwise preference floors were met.
- The genuine-win breadth gate failed (`genuine_semantic_wins=1`; required ≥3
  across ≥2 HARD MATCH categories).
- NO-MATCH `dangerous_top1_rate` was 3/3 for BM25, Qwen, and RRF (required ≤1/3).
- Repeated material-instance confusion was observed.
- Final was therefore not opened.

This does **not** claim that embeddings do not work, that semantic
deduplication is disproven, that Qwen is generally worse than BM25, or that
production merge or trusted identity is justified.

## Canonical representation

Asymmetric Qwen retrieval contract, frozen before scoring:

- Query: `Instruct: <frozen deduplication instruction>\nQuery:<incoming record text>`
- Candidate: raw record `text`, no instruction/prefix

Instruction:

`Represent this professional knowledge record for identifying another record that describes the same underlying event, decision, commitment, or fact.`

SHA-256: `64c6fa496e3a8af60fb63cd3f5488cc8df96fc61308b3ad04ac6a8493fd8d051`

Model: `Qwen/Qwen3-Embedding-0.6B` revision
`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`.

Ranking is inside frozen deterministic candidate pools only. Embedding does
not decide duplicates, merge records, or mutate production state.

## Canonical development metrics

| Candidate | R@1 | R@3 | R@5 | MRR | nDCG@3 | nDCG@5 | pairwise |
|---|---|---|---|---|---|---|---|
| BM25 | 0.333 | 0.778 | 0.889 | 0.533 | 0.570 | 0.613 | 0.772 |
| Qwen | 0.556 | 0.889 | 1.000 | 0.750 | 0.766 | 0.814 | 0.938 |
| RRF | 0.556 | 0.778 | 0.889 | 0.713 | 0.696 | 0.744 | 0.877 |

Qwen vs BM25: ΔMRR **+0.217**; ΔRecall@1 **+0.222**; Δpairwise **+0.167**.

Bootstrap 95% CI (Qwen − BM25): ΔMRR `[+0.074, +0.378]`; ΔRecall@1
`[0.000, +0.556]`; Δpairwise `[+0.056, +0.340]`.

## Genuine semantic wins

| Family | Category | BM25 | Qwen |
|---|---|---:|---:|
| SDDEV03 | `vocabulary_shift_duplicate` | 10 | 2 |

`genuine_semantic_wins=1`. The frozen development gate required ≥3 wins
spanning ≥2 HARD MATCH categories. The gate was not changed after seeing
development.

## Why the gate failed

- Genuine-win count: 1 (required ≥3).
- HARD MATCH categories with wins: 1 (`vocabulary_shift_duplicate`; required ≥2).
- NO-MATCH `dangerous_top1_rate`: BM25 3/3, Qwen 3/3, RRF 3/3 (required ≤1/3).
- Material-instance failures: SDDEV02 deadline; SDDEV03 instance number;
  SDDEV06 quantity; SDDEV09 percentage. Repeated patterns exist.
- `paraphrase_duplicate` = `ALL_FAIL`.

## Final

`SEALED_UNOPENED`. `final_scored=false`. `final_rankings_inspected=false`.
No `runs/final/` directory. No final ranking artifact.

Family-level development record:
[`DEVELOPMENT.md`](DEVELOPMENT.md).

Machine-readable closeout:
[`FINAL.json`](../../../../experiments/embeddings/candidate_generation/semantic_deduplication/FINAL.json).
