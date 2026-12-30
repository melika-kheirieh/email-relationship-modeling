# Embedding semantic challenger — experiment directory

Development-only experiment directory for `embedding-v1`. Nothing here runs in
production inference, and nothing here is imported by `submission/src/` or by
`tools/run_full.sh`.

**Current state: Track A COMPLETE — REJECT for integration of this candidate.
Representation-level conclusion: INCONCLUSIVE.** Canonical report:
[`docs/embeddings/semantic_decision/01_prototype_margin/EXPERIMENT.md`](../../../../docs/embeddings/semantic_decision/01_prototype_margin/EXPERIMENT.md).
Historical semantic-decision closeout: [`docs/embeddings/semantic_decision/FINAL.md`](../../../../docs/embeddings/semantic_decision/FINAL.md).
Track B is not started for this candidate.

The experiment contract, arms, constraints and stop rules live in
[`docs/embeddings/semantic_decision/01_prototype_margin/BASELINE.md`](../../../../docs/embeddings/semantic_decision/01_prototype_margin/BASELINE.md). The data-role
design, label conventions and limitations live in
[`docs/embeddings/semantic_decision/01_prototype_margin/DATASET.md`](../../../../docs/embeddings/semantic_decision/01_prototype_margin/DATASET.md). The frozen
representation is recorded in
[`docs/embeddings/semantic_decision/01_prototype_margin/REPRESENTATION.md`](../../../../docs/embeddings/semantic_decision/01_prototype_margin/REPRESENTATION.md).
The A4 challenger, scoring rule and development results are recorded in
[`docs/embeddings/semantic_decision/01_prototype_margin/CHALLENGER.md`](../../../../docs/embeddings/semantic_decision/01_prototype_margin/CHALLENGER.md). The A5
freeze is [`docs/embeddings/semantic_decision/01_prototype_margin/A5_FREEZE.md`](../../../../docs/embeddings/semantic_decision/01_prototype_margin/A5_FREEZE.md).
Confirmation results are [`docs/embeddings/semantic_decision/01_prototype_margin/FINAL.md`](../../../../docs/embeddings/semantic_decision/01_prototype_margin/FINAL.md).
The machine-readable snapshot is `experiment_summary.json`.

## Contents

| Path | Purpose |
|---|---|
| `data/prototype.jsonl` | Fit material: semantic reference examples, positive and near-negative. Never scored as evaluation. |
| `data/development.jsonl` | Threshold selection and error analysis. Hybrid design was a permitted A2 use; A4 found insufficient evidence, so no hybrid was built. |
| `data/final_diagnostic.jsonl` | Frozen confirmation set. Run once per frozen arm, in A5 only. |
| `data/scenario_families.json` | Family registry, role definitions, leakage rules, and the role assigned to every pre-existing evaluation asset. |
| `data/FINAL_DIAGNOSTIC_SHA256.txt` | Freeze record for the confirmation set. |
| `embedding_core.py` / `embedding_backend.py` | Pure-stdlib experiment core plus optional transformer-backed encoder. |
| `semantic_challenger.py` | Prototype-bank construction, cosine-margin scoring, shared threshold. Standard library only. |
| `a5_freeze.py` | Frozen A5 constants, hash checks, family-level aggregation. Standard library only. |
| `run_challenger.py` | Explicit real-model development run. Encodes prototype+development only. |
| `score_challenger.py` | Development evaluation and body-text baseline comparison. |
| `run_final_diagnostic.py` | One-shot confirmation encode/predict of the frozen final set. |
| `score_final_diagnostic.py` | Confirmation scoring, family summaries, aligned lexical comparator. |
| `run_embedding_smoke.py` | Explicit real-model smoke/integration command for the frozen representation. |
| `requirements.txt` | Experiment-only dependency pin file. |
| `experiment_summary.json` | Machine-readable Track A snapshot: REJECT, family-level counts, hashes. |

## Validate

```sh
python3 experiments/embeddings/semantic_decision/01_prototype_margin/validate_data.py
python3 experiments/embeddings/semantic_decision/01_prototype_margin/validate_data.py --report /tmp/embedding_support.json
python3 experiments/embeddings/semantic_decision/01_prototype_margin/run_embedding_smoke.py \
  --output-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/embedding_smoke
python3 experiments/embeddings/semantic_decision/01_prototype_margin/run_challenger.py \
  --output-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/development
python3 experiments/embeddings/semantic_decision/01_prototype_margin/score_challenger.py \
  --run-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/development
python3 experiments/embeddings/semantic_decision/01_prototype_margin/run_final_diagnostic.py \
  --output-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/final_diagnostic
python3 experiments/embeddings/semantic_decision/01_prototype_margin/score_final_diagnostic.py \
  --run-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/final_diagnostic
```

Exit status is non-zero if any hard finding is raised. Sparse-support entries are
disclosure rather than failure. The same invariants are re-checked independently
by `tests/embeddings/semantic_decision/test_prototype_margin_data.py`, which runs in the ordinary test
suite and therefore in `tools/run_full.sh`.

The smoke command and the A4 challenger both encode only the prototype and
development manifests. Neither command loads, inspects, predicts or scores the
final diagnostic. Ordinary pytest uses fake vectors and does not download the
model.

## Freeze

```sh
shasum -a 256 -c experiments/embeddings/semantic_decision/01_prototype_margin/data/FINAL_DIAGNOSTIC_SHA256.txt
```

`final_diagnostic.jsonl` is frozen. A5 ran it once under the freeze in
[`docs/embeddings/semantic_decision/01_prototype_margin/A5_FREEZE.md`](../../../../docs/embeddings/semantic_decision/01_prototype_margin/A5_FREEZE.md). It must not
be edited or used to retune the challenger. A later change to prototypes,
threshold or scoring would need a new confirmation set.

## Rules that apply to anything added here later

- No dependency belongs in the repository `requirements.txt`. When A3 needs
  model packages, they go in an experiment-local requirements file, following the
  precedent in `experiments/llm_shadow/requirements.txt`, so the offline rule-only
  pipeline and the ordinary CI run keep working with no model present.
- The experiment-local cache lives under `experiments/embeddings/semantic_decision/01_prototype_margin/.cache/`
  and is ignored by Git. Cache entries are keyed by the full semantic
  configuration plus text hash; caches are local-only and may be deleted safely.
- Reuse the existing authored-region extraction. Do not re-implement quote or
  signature handling here.
- Keep challenger predictions in sidecar outputs. Never overwrite
  `submission/output/`.
- Similarity must never feed identity merges, threading, scope, permissions or
  structural relationship publication.
- Do not commit private vectors, caches or corpus text.
