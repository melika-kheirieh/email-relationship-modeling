# Graph Identity Hybrid — benchmark freeze

**Status:** `BENCHMARK_FROZEN`

**Experiment id:** `graph_identity_verified_retrieval_v1`

This freeze seals authored development and independent final JSONL. It
does not change the frozen protocol, blueprint, or implementation
source. Scoring and model execution are not part of this freeze.

Machine-readable freeze: `benchmark_manifest.json` next to
`experiments/embeddings/hybrid/graph_identity_verified_retrieval/`.

`SEALED_UNOPENED` in frozen `protocol.json` remains the preregistered
final-gate lifecycle string from Checkpoint 1. Scientific freeze status
for these rows is `benchmark_manifest.json`.

## What is frozen

| Split | Families | MATCH | NO_MATCH | Pool |
|---|---:|---:|---:|---:|
| Development | 28 | 16 | 12 | 12 |
| Final | 40 | 22 | 18 | 12 |

Development may be parsed and later scored. Final may be integrity-checked
by SHA-256 only until every preregistered development gate clause passes.

Do not semantically access `data/final/runtime.jsonl` or
`data/final/gold.jsonl` after this freeze.

## Guards at freeze

- No BM25 on the new benchmark
- No Qwen / embedding execution
- No verifier or walk execution on these rows
- No systems A/B/C/D
- Implementation `src/*.py` SHA-256 unchanged from implementation freeze
- Authoring script and local specs deleted from the tree that is frozen
  (they lived only under untracked `.cursor-progress/`)

## Post-seal access

Development: open for scoring in a later authorized checkpoint.

Final: `SEALED_UNOPENED`. Hash-only integrity checks are allowed.
Open final only if every development gate clause passes.
