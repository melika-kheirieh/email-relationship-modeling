# Hybrid Verified Semantic Deduplication — benchmark

**Status:** `BENCHMARK_FROZEN`

| Field | Value |
|---|---|
| protocol SHA-256 | `627b02c4791b9b33a6681d37b18eac3b71ff31fa90d320b4b39c865f0bce5135` |
| implementation manifest SHA-256 | `4f724909219ce3f26e6846fdb95272a74a111d60b413f6749df2b65800967a68` |
| blueprint SHA-256 | see `BENCHMARK_BLUEPRINT_SHA256.txt` |
| benchmark_status | `BENCHMARK_FROZEN` |
| development_status | `NOT_SCORED` |
| final_status | `SEALED_UNOPENED` |

Canonical machine-readable freeze:

[`benchmark_manifest.json`](../../../../experiments/embeddings/hybrid/verified_semantic_deduplication/benchmark_manifest.json)

## Access discipline

- Development may be opened and scored next.
- Final remains sealed.
- Final may be opened only if every preregistered development gate passes.
- Hash-only final integrity checks are allowed.
- No semantic inspection of final rows is allowed before that gate pass.
- No final scoring code is provided in this freeze.

Do not treat a passing hash check as permission to read `data/final/`.

## What was authored

Exactly 56 logical families. Each family has one incoming record and eight
eligible historical candidates. Pool size is exactly 8.

| Split | Families | MATCH | NO_MATCH |
|---|---|---|---|
| development | 22 | 12 | 10 |
| final | 34 | 18 | 16 |

MATCH families have exactly one authored true duplicate in the pool.
NO_MATCH families have zero authored true duplicates.

Runtime files contain only envelope fields. Gold files are separate.

## HARD semantic MATCH design

The six HARD categories test candidate discovery, not lexical-ID lookup.
They were authored toward the frozen material-pair verification path, with
normalization-equivalent but different surface forms, reduced event-description
overlap, and topically plausible distractors.

A HARD category is only an opportunity for semantic rescue. Whether BM25 or
Qwen retrieves the gold is discovered during scoring, not during authoring.
No ranker, verifier, extractor, P6, or walk was run on these rows before
seal.

Protocol registry names for later scoring gates:

| Benchmark `category` | Protocol HARD name |
|---|---|
| `paraphrase_duplicate` | `paraphrase_duplicate` |
| `vocabulary_shift_duplicate` | `vocabulary_shift_duplicate` |
| `cross_structure_duplicate` | `cross_structure_duplicate` |
| `detail_asymmetry_duplicate` | `detail_asymmetry_duplicate` |
| `temporal_reexpression_duplicate` | `equivalent_temporal_reexpression_duplicate` |
| `sparse_semantic_duplicate` | `sparse_duplicate` |

Easy MATCH categories: `lexical_duplicate`, `explicit_event_id_duplicate`.

## Runtime `text` contract

Rows are current knowledge-record bodies. They do not contain forwarded or
quoted historical blocks.

## Isolation

- Implementation fixtures were excluded; exact test identifiers and surfaces
  were not copied.
- Previously sealed finals from other embedding experiments were not opened
  or copied.
- Production `submission/src/` was not used.
- The frozen implementation was not modified.

## Authoring-script hygiene

The temporary pre-seal benchmark authoring script was intentionally not
retained after freeze to avoid an alternate semantic access path to sealed
final content.

## Lifecycle-test exception

The implementation itself remains byte-for-byte frozen.

One Hybrid test assertion represented PRE-BENCHMARK lifecycle state, not
scientific implementation behavior: it required that the experiment `data/`
directory must not yet exist. That assertion was retired only because
benchmark creation intentionally transitions `benchmark_status` from
`NOT_CREATED` to `BENCHMARK_FROZEN`. The replacement check only asserts the
frozen layout filenames (`runtime.jsonl` / `gold.jsonl`) and rejects legacy
`families.json` / `labels.jsonl` names. No behavioral or scientific
implementation test was altered. This is not implementation tuning.

## After this freeze

Benchmark construction is closed. Scoring may not retune rows. If a genuine
authoring error is found after scoring starts, stop; do not patch in place.
