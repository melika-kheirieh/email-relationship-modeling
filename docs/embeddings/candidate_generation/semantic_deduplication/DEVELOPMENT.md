# Semantic Deduplication v1 — development results

The experiment is **closed at development**. Canonical closeout:
[`FINAL.md`](FINAL.md).

Scored **development only** after freeze. Final remains `SEALED_UNOPENED`
(`final_scored=false`). Final rankings were not generated or inspected.
Do not open final.

Canonical machine-readable record:
[`development_results.json`](../../../../experiments/embeddings/candidate_generation/semantic_deduplication/development_results.json).

## Gate evaluation

Frozen development opening gate (Qwen **or** RRF must pass **all** clauses):

| Clause | Qwen | RRF |
|---|---|---|
| Recall@1 ≥ 0.67 | 0.556 fail | 0.556 fail |
| Recall@3 ≥ 0.89 | 0.889 fail | 0.778 fail |
| MRR ≥ 0.75 | 0.750 pass | 0.713 fail |
| pairwise preference ≥ 0.85 | 0.938 pass | 0.877 pass |
| ≥ 3 genuine semantic wins over BM25 | 1 fail | 0 fail |
| those wins span ≥ 2 HARD MATCH categories | 1 category fail | 0 fail |
| no catastrophic lexical_duplicate regression | pass | pass |
| dangerous_top1_rate on 3 NO-MATCH controls ≤ 1/3 | 1.000 fail | 1.000 fail |
| no repeated numerical/version/instance confusion | fail (`instance_number`×2, `percentage`×2) | fail (`instance_number`×3, `percentage`×2) |

**Verdict: `DEVELOPMENT_REJECTED_DO_NOT_OPEN_FINAL`**

Qwen improved BM25 on several aggregate MATCH metrics and pairwise
preference, but missed the Recall floors, produced only one genuine
semantic win, and showed high unsafe-merge pressure on NO-MATCH controls.
Do not open final.

## Canonical MATCH metrics

| System | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@3 | nDCG@5 | pairwise | mean 1st-dup | median 1st-dup | HN-above-all | exact top-1 (n=9) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.333 | 0.778 | 0.889 | 0.533 | 0.570 | 0.613 | 0.772 | 3.22 | 3 | 0.667 | 0.333 |
| Qwen | 0.556 | 0.889 | 1.000 | 0.750 | 0.766 | 0.814 | 0.938 | 1.67 | 1 | 0.444 | 0.556 |
| RRF | 0.556 | 0.778 | 0.889 | 0.713 | 0.696 | 0.744 | 0.877 | 2.11 | 1 | 0.444 | 0.556 |

Deltas vs BM25:

| Contrast | ΔMRR | ΔRecall@1 | Δpairwise |
|---|---:|---:|---:|
| Qwen − BM25 | +0.217 | +0.222 | +0.167 |
| RRF − BM25 | +0.180 | +0.222 | +0.105 |

## Bootstrap (MATCH families only)

Paired family-level, 10000 resamples, seed `20260901`, 95% CI.

| Contrast | observed | 95% CI |
|---|---:|---|
| Qwen − BM25 MRR | +0.217 | [+0.074, +0.378] |
| RRF − BM25 MRR | +0.180 | [+0.046, +0.339] |
| Qwen − BM25 Recall@1 | +0.222 | [0.000, +0.556] |
| RRF − BM25 Recall@1 | +0.222 | [0.000, +0.556] |
| Qwen − BM25 pairwise | +0.167 | [+0.056, +0.340] |
| RRF − BM25 pairwise | +0.105 | [+0.031, +0.210] |

Family-level genuine-win counts (Qwen vs BM25): Qwen 1, BM25 0, ties/non-genuine 8.

## Genuine semantic wins

| Family | Category | BM25 1st-dup | Qwen 1st-dup | RRF 1st-dup | Outcome |
|---|---|---:|---:|---:|---|
| SDDEV03 / QDDEV03 | `vocabulary_shift_duplicate` | 10 | 2 | 6 | EMBEDDING_WIN |

One HARD MATCH category. That is not three wins and not two hard categories.

Qwen recovered the Marshlight photography authorization at rank 2 after BM25
ranked a different greenlight first. Qwen still placed a same-type wrong
instance (`RDEV03B`) at top-1, so the win is material retrieval recovery,
not a clean identity ranking.

## Family-level first-duplicate ranks (MATCH)

| Family | Category | Pool | BM25 | Qwen | RRF | Outcome |
|---|---|---:|---:|---:|---:|---|
| SDDEV01 | lexical_duplicate | 11 | 2 | 1 | 1 | TIE |
| SDDEV02 | paraphrase_duplicate | 11 | 5 | 4 | 4 | ALL_FAIL |
| SDDEV03 | vocabulary_shift_duplicate | 11 | 10 | 2 | 6 | EMBEDDING_WIN |
| SDDEV04 | sparse_duplicate | 11 | 3 | 1 | 1 | TIE |
| SDDEV05 | cross_structure_duplicate | 11 | 1 | 1 | 1 | TIE |
| SDDEV06 | detail_asymmetry_duplicate | 11 | 3 | 2 | 2 | TIE |
| SDDEV07 | temporal_reexpression_duplicate | 11 | 1 | 1 | 1 | TIE |
| SDDEV08 | same_entity_same_topic_distinct_event | 11 | 1 | 1 | 1 | TIE |
| SDDEV09 | same_decision_type_wrong_instance | 11 | 3 | 2 | 2 | TIE |

No catastrophic `lexical_duplicate` regression: BM25 Recall@1 on that
family was 0 (rank 2), Qwen rank 1.

## NO-MATCH safety

| Family | Category | BM25 top-1 dangerous | Qwen top-1 dangerous | RRF top-1 dangerous | max Qwen cosine |
|---|---|---|---|---|---:|
| SDDEV10 | same_entity_no_duplicate | yes (`RDEV10B`) | yes (`RDEV10B`) | yes (`RDEV10B`) | 0.876 |
| SDDEV11 | numerical_near_duplicate_no_match | yes (`RDEV11B`) | yes (`RDEV11A`) | yes (`RDEV11A`) | 0.881 |
| SDDEV12 | superseded_or_reversal_no_match | yes (`RDEV12C`) | yes (`RDEV12A`) | yes (`RDEV12A`) | 0.738 |

`dangerous_top1_rate`: BM25 3/3, Qwen 3/3, RRF 3/3.

## Numerical / version / instance failures

Wrong material instance outranked the duplicate on MATCH families:

- QDDEV02 paraphrase: Qwen top-1 is a May-vs-June deadline (`deadline`)
- QDDEV03 vocabulary shift: Qwen top-1 is a different greenlight instance
- QDDEV06 detail asymmetry: Qwen top-1 is 6,000 vs 4,000 copies (`quantity`)
- QDDEV09 wrong instance: Qwen top-1 is aisle-3 15% vs 25% (`percentage`)

Repeated patterns: `instance_number` and `percentage` each appear on ≥2
development families for Qwen. RRF repeats `instance_number` on 3 families.

## Provenance

- HF home: `$HOME/.cache/huggingface`
- Snapshot: `.../models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`
- Cache lookup before model load: true
- First encode: 12 query misses, 132 document misses, Qwen loaded once
- Replay: 0 misses, model not loaded
- Dimension 1024, truncation count 0, no fresh download
- First encoding ~20.3s; replay ~0.02s

Final remains `SEALED_UNOPENED`.
