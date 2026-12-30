# Semantic Linking v1 — development results

The experiment is **closed at development**. Canonical closeout:
[`FINAL.md`](FINAL.md).

Scored **development only** after freeze. Final remains `SEALED_UNOPENED`
(`final_scored=false`). Final rankings were not generated or inspected.

Canonical machine-readable record:
[`development_results.json`](../../../../experiments/embeddings/candidate_generation/semantic_linking/development_results.json).

## Gate evaluation

Frozen development opening gate (Qwen **or** RRF must pass **all** clauses):

| Clause | Qwen | RRF |
|---|---|---|
| Recall@1 ≥ 0.60 | 0.625 pass | 0.625 pass |
| Recall@3 ≥ 0.85 | 0.917 pass | 1.000 pass |
| MRR ≥ 0.70 | 0.8125 pass | 0.806 pass |
| ≥ 3 genuine semantic wins over BM25 | 2 fail | 2 fail |
| those wins span ≥ 2 HARD categories | 2 categories pass | 2 categories pass |
| no catastrophic lexical_easy regression | pass | pass |
| no repeated same-entity/wrong-event false linking | pass | pass |

**Verdict: `DEVELOPMENT_REJECTED_DO_NOT_OPEN_FINAL`**

Numeric floors passed. The genuine-win count did not. Do not open final.

## Canonical development metrics

| System | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@3 | nDCG@5 | mean 1st-rel | median 1st-rel | HN-above-all | exact-link (n=11) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 0.542 | 0.833 | 0.917 | 0.741 | 0.741 | 0.777 | 2.00 | 1.0 | 0.167 | 0.545 |
| Qwen | 0.625 | 0.917 | 1.000 | 0.812 | 0.824 | 0.860 | 1.50 | 1.0 | 0.333 | 0.636 |
| RRF | 0.625 | 1.000 | 1.000 | 0.806 | 0.855 | 0.855 | 1.50 | 1.0 | 0.333 | 0.636 |

Deltas vs BM25:

| Contrast | ΔMRR | ΔRecall@1 |
|---|---:|---:|
| Qwen − BM25 | +0.071 | +0.083 |
| RRF − BM25 | +0.064 | +0.083 |

## Bootstrap (development only)

Paired family-level, 10000 resamples, seed `20260901`, 95% CI.

| Contrast | observed | 95% CI |
|---|---:|---|
| Qwen − BM25 MRR | +0.071 | [−0.042, +0.235] |
| RRF − BM25 MRR | +0.064 | [0.000, +0.157] |
| Qwen − BM25 Recall@1 | +0.083 | [0.000, +0.250] |
| RRF − BM25 Recall@1 | +0.083 | [0.000, +0.250] |

Family-level genuine-win counts (Qwen vs BM25): Qwen 2, BM25 1, ties/non-genuine 9.

## Genuine semantic wins

| Family | Category | BM25 1st-rel | Qwen 1st-rel | RRF 1st-rel | Outcome |
|---|---|---:|---:|---:|---|
| SLDEV07 / QDEV07 | `same_project_wrong_decision` | 7 | 1 | 3 | EMBEDDING_WIN |
| SLDEV11 / QDEV11 | `temporally_close_events` | 4 | 2 | 3 | EMBEDDING_WIN |

Both are HARD categories. That is two genuine wins, not three. SLDEV07 is the
clearest case: BM25 ranked a same-project wrong decision first; Qwen ranked
the gold go-live slip first. SLDEV11 is material (BM25 outside top-3, Qwen
rank 2) but Qwen still placed a nearby outage first.

## Family-level first-relevant ranks

| Family | Category | Pool | BM25 | Qwen | RRF | Outcome |
|---|---|---:|---:|---:|---:|---|
| SLDEV01 | lexical_easy | 12 | 1 | 1 | 1 | TIE |
| SLDEV02 | direct_reference | 12 | 1 | 1 | 1 | TIE |
| SLDEV03 | indirect_reference | 12 | 2 | 2 | 2 | TIE |
| SLDEV04 | sparse_reference | 12 | 2 | 4 | 1 | LEXICAL_WIN |
| SLDEV05 | vocabulary_shift | 12 | 1 | 1 | 1 | TIE |
| SLDEV06 | same_entity_wrong_event | 12 | 1 | 1 | 1 | TIE |
| SLDEV07 | same_project_wrong_decision | 12 | 7 | 1 | 3 | EMBEDDING_WIN |
| SLDEV08 | superseded_event | 12 | 1 | 1 | 1 | TIE |
| SLDEV09 | same_decision_type_wrong_instance | 12 | 1 | 1 | 1 | TIE |
| SLDEV10 | numerical_attribute_hard_negative | 12 | 2 | 2 | 2 | TIE |
| SLDEV11 | temporally_close_events | 12 | 4 | 2 | 3 | EMBEDDING_WIN |
| SLDEV12 | multi_evidence_link | 12 | 1 | 1 | 1 | TIE |

## Errors / failure modes

- **Genuine-win breadth:** aggregate Qwen metrics beat BM25, but only two
  families meet the frozen genuine-win rule. Most families already have BM25
  in the top 1–2.
- **Sparse reference (SLDEV04):** Qwen first-relevant rank 4 vs BM25 rank 2.
  RRF recovered rank 1 by fusion, but that is not a genuine embedding win.
- **Indirect reference (SLDEV03):** Qwen top-1 is hard negative `EDEV03B`
  (cafeteria/PIA-adjacent context); gold is rank 2, same as BM25.
- **Temporally close (SLDEV11):** Qwen improves over BM25 but still ranks the
  nearby Thursday-adjacent outage first.
- **Numerical instance (SLDEV10):** Qwen, BM25, and RRF all rank the 6% price
  event (`EDEV10C`) above the gold 5.5% event (`EDEV10A`). This is the
  critical numerical-instance failure mode.
- **Same-entity/wrong-event (SLDEV06):** no false linking; all three systems
  rank the gold consignment event first.
- **lexical_easy:** no regression; all three rank gold first.
- **Hard-negative-above-all-relevant rate** is higher for Qwen (0.333) than
  BM25 (0.167). Aggregate MRR/Recall gains coexist with more first-place hard
  negatives.

## Model / cache provenance

| Field | Value |
|---|---|
| HF home | `$HOME/.cache/huggingface` |
| Snapshot | `.../models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Document hits / misses (first pass) | 0 / 144 |
| Query hits / misses (first pass) | 0 / 12 |
| Qwen loaded (first pass) | true |
| First encoding runtime | 22.34 s |
| Encode wall | 25.40 s |
| Dimension | 1024 |
| Truncated | 0 |
| Mean / min / max L2 | 1.000 / 0.997 / 1.003 |
| Replay hits / misses | documents 144/0, queries 12/0 |
| Replay loaded Qwen | false |
| Replay runtime | 0.023 s |
| Fresh download | false |

Only development-pool events (144) and development queries (12) were encoded.
Final events were not encoded for ranking. No `runs/final/` directory exists.

## Amendments

None. No implementation bug was declared after scoring started. Labels,
pools, instruction, metrics, and gates were not altered after seeing
development ranking.

## Final remaining sealed

`final_status = SEALED_UNOPENED`  
`final_scored = false`  
`final_rankings_inspected = false`  
`production_integration_authorised = false`

Do not open final.
