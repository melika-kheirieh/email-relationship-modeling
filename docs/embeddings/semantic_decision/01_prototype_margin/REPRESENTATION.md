# Embedding representation layer — A3

Canonical Track A report: [`EXPERIMENT.md`](EXPERIMENT.md)
(COMPLETE — REJECT for integration; representation-level conclusion
INCONCLUSIVE). This file is the A3 representation diary. The model is a
frozen starting candidate, not a claimed best embedding.

This document records the frozen semantic representation layer introduced in
Block A3 of `embedding-v1`. It is an experiment-only starting candidate, not a
claimed best embedding model, and it does **not** classify acts or set
thresholds. The existing production semantic pipeline remains unchanged.

## 1. Frozen model and runtime

| Field | Value |
|---|---|
| Experiment ID | `embedding-v1` |
| Block | A3 — add a frozen embedding representation |
| Model repository | `intfloat/multilingual-e5-small` |
| Model revision | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Tokenizer revision | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Prefix | `query: ` |
| Pooling | mean pooling over the attention mask |
| Normalization | L2 normalization |
| Maximum input length | 512 tokens |
| Preprocessing / schema version | `a2-authored-text-v1` |
| Device/backend on this machine | CPU via `transformers` / `AutoTokenizer` / `AutoModel` |
| Python | 3.11.9 |
| `torch` | 2.13.0 |
| `transformers` | 5.16.1 |
| `sentence-transformers` | not used |

The model-card prefix decision is taken directly from the pinned Hugging Face
card for `intfloat/multilingual-e5-small`: use `query: ` for symmetric tasks and
for embeddings-as-features / classification-style probing. No alternative prefix
was model-shopped.

The repository-level production requirements remain unchanged. The embedding
runtime is isolated in [`experiments/embeddings/semantic_decision/01_prototype_margin/requirements.txt`](../../../../experiments/embeddings/semantic_decision/01_prototype_margin/requirements.txt)
and is only used for the experiment-local smoke/integration command.

## 2. Input boundary

The A3 encoder consumes the A2 manifest `text` field only.

It does **not** use:

- `raw_body`
- quoted history
- signatures
- headers
- identity metadata
- public labels

The same authored semantic boundary from A2 is reused as-is. The final
diagnostic is not encoded, scored or inspected in A3.

## 3. Cache and provenance design

The representation layer uses an experiment-local cache under
`experiments/embedding/v1/.cache/embeddings/`.

### Cache key

The cache key is a SHA-256 over the complete semantic configuration plus the
`text` field hash. The semantic configuration includes:

- model ID
- model revision
- tokenizer revision
- prefix
- pooling strategy
- normalization strategy
- maximum input length
- preprocessing version
- device
- backend
- batch size
- cache namespace
- text field name
- vector dtype
- tokenizer truncation policy
- runtime versions when recorded

The cache is local-only and ignored by Git. It is not committed because the
vectors are derived artefacts, not source inputs, and the experiment can be
reproduced from the manifests plus the frozen model revision.

### Provenance record

Each encoded item written by the smoke command records:

- `example_id`
- `text_sha256`
- model ID and revisions
- prefix
- pooling and normalization strategies
- preprocessing version
- embedding dimensionality
- token count
- support/unsupported status
- unsupported reason, when applicable

The smoke command also writes a provenance JSONL artifact to
`experiments/embedding/v1/runs/embedding_smoke/encoded_items.jsonl`. The run
directory is ignored by Git.

## 4. Token-length policy

The encoder checks token length before encoding and never silently truncates.

- If an input fits within 512 tokens, it is encoded normally.
- If an input exceeds the limit, it is marked unsupported by the semantic arm
  and the reason is recorded.

No A3 inputs exceeded the limit in the current prototype/development selection.
Coverage was 65/65 supported, with token counts from 17 to 47.

## 5. Measured behaviour

Current development-only smoke command (optional model environment):

```sh
python3 experiments/embeddings/semantic_decision/01_prototype_margin/run_embedding_smoke.py \
  --output-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/embedding_smoke
```

Measured on this machine after the first cold model download/load:

| Metric | Value |
|---|---:|
| Model load time | 7.8805 s |
| Smoke uncached first inference | 0.2718 s |
| Smoke uncached repeat inference | 0.0280 s |
| Full prototype/development uncached time | 0.5245 s |
| Cache population time | 0.5254 s |
| Cache-hit time | 0.0105 s |
| Smoke batch size | 4 |
| Selected examples encoded | 65 |
| Supported examples | 65 |
| Unsupported examples | 0 |
| Coverage rate | 1.0 |
| Token count min / max / mean | 17 / 47 / 30.1385 |
| Embedding dimensionality | 384 |
| Smoke max absolute diff between repeated uncached runs | 0.0 |
| Smoke vector norm min / max / mean | 0.9999999412 / 1.0000000352 / 0.9999999985 |

The very first end-to-end fetch/load on this machine, before the Hugging Face
cache existed locally, took 95.7413 s. The table above uses the repeatable
cached-load figure, which is the steady-state load cost once the weights are on
disk.

Interpretation:

- Model load time is reported separately from inference.
- Cache-hit time is not model inference speed.
- The first cold load is the meaningful end-to-end setup cost on this machine.
- The vectors are numerically finite and, when normalized, are effectively unit
  length.

## 6. Semantic coverage

The A3 representation is intentionally narrow. It encodes only the 65 rows from
the prototype and development manifests, i.e. 22 independent scenario families.
It covers all seven communicative acts through the A2 data roles, but it does
not classify them and it does not touch the frozen final diagnostic.

The final diagnostic remains frozen at SHA-256
`413d134fa0770f37b39c4b0d14bb6521edb468831b3fc518a52991d1de22b7ae` and was
not passed through the encoder in A3.

## 7. Platform caveat

The reported timings were measured on macOS 26.6.1 arm64 with CPython 3.11.9 on
the local CPU backend. They are descriptive, not portable promises. The same
model revision on another device may produce slightly different timings even if
the embeddings remain semantically consistent.

## 8. What A3 does not do

- No act classifier.
- No thresholds.
- No hybrid policy.
- No use of the final diagnostic.
- No run against the old lockbox as a holdout.
- No modification of production inference, tone rules, authored-region
  extraction, identity resolution or relationship publication.

## 9. Dependency isolation

The production `requirements.txt` remains unchanged. The embedding runtime is
isolated in `experiments/embeddings/semantic_decision/01_prototype_margin/requirements.txt` so the ordinary
offline submission path does not depend on embedding packages or model weights.

The smoke run confirms this boundary: all eight production semantic artifacts
remain byte-identical to the A1 baseline commit, and the experiment-local cache
is ignored by Git.
