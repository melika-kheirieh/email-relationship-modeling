# Hybrid Verified Semantic Deduplication

**Status:** `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`

**Decision:** `REJECT_HYBRID`

**Final:** `SEALED_UNOPENED` (never opened)

| Status | Value |
|---|---|
| protocol | frozen; SHA locked; not rewritten |
| implementation | frozen; SHA locked; not rewritten |
| benchmark | frozen; SHA locked; not rewritten |
| development | scored; gate failed. See [DEVELOPMENT.md](../../../../docs/embeddings/hybrid/verified_semantic_deduplication/DEVELOPMENT.md) |
| closeout | [FINAL.md](../../../../docs/embeddings/hybrid/verified_semantic_deduplication/FINAL.md) / [`FINAL.json`](FINAL.json) |
| final | `SEALED_UNOPENED` (hash-only; never parsed, encoded, ranked, or scored) |

The sealed final set was never opened because the preregistered development
gate failed. Production was not changed. P6, the verifier, the extractor,
and the Qwen representation were not retuned after development.

Canonical protocol freeze:

- [`protocol.json`](protocol.json)
- [`PROTOCOL_SHA256.txt`](PROTOCOL_SHA256.txt)

Canonical implementation freeze:

- [`src/`](src/)
- [`implementation_manifest.json`](implementation_manifest.json)
- [`IMPLEMENTATION_MANIFEST_SHA256.txt`](IMPLEMENTATION_MANIFEST_SHA256.txt)

Canonical benchmark freeze:

- [`benchmark_blueprint.json`](benchmark_blueprint.json)
- [`benchmark_manifest.json`](benchmark_manifest.json)
- [`data/development/`](data/development/)
- [`data/final/`](data/final/) (sealed; hash-only access)
- [`FINAL_SHA256.txt`](FINAL_SHA256.txt)

Closeout seal:

- [`FINAL.json`](FINAL.json)
- [`FINAL_RESULT_SHA256.txt`](FINAL_RESULT_SHA256.txt)

Human docs:

[`docs/embeddings/hybrid/verified_semantic_deduplication/PROTOCOL.md`](../../../../docs/embeddings/hybrid/verified_semantic_deduplication/PROTOCOL.md)

[`docs/embeddings/hybrid/verified_semantic_deduplication/IMPLEMENTATION.md`](../../../../docs/embeddings/hybrid/verified_semantic_deduplication/IMPLEMENTATION.md)

[`docs/embeddings/hybrid/verified_semantic_deduplication/BENCHMARK.md`](../../../../docs/embeddings/hybrid/verified_semantic_deduplication/BENCHMARK.md)

[`docs/embeddings/hybrid/verified_semantic_deduplication/DEVELOPMENT.md`](../../../../docs/embeddings/hybrid/verified_semantic_deduplication/DEVELOPMENT.md)

[`docs/embeddings/hybrid/verified_semantic_deduplication/FINAL.md`](../../../../docs/embeddings/hybrid/verified_semantic_deduplication/FINAL.md)

## Evaluation code

| Path | Class |
|---|---|
| `evaluation/development_runner.py` | TRACK |
| `evaluation/semantic_encoder.py` | TRACK |
| `evaluation/metrics.py` | TRACK |
| `evaluation/schemas.py` | TRACK |
| `evaluation/hashing.py` | TRACK |
| `evaluation/__init__.py` | TRACK |
| development result JSON/JSONL and SHA files | TRACK |
| `evaluation/vector_cache/` JSON vectors | LOCAL_ONLY |
| Hugging Face model weights | LOCAL_ONLY; never in git |

Unit tests: `tests/embeddings/hybrid/` (implementation fixtures remain
excluded from this benchmark). Benchmark seal tests may hash the final
files; they must not parse final content.

After implementation freeze, this benchmark must not change `src/`.
After this closeout, do not open final, retune, or create a second
development iteration inside this experiment.
