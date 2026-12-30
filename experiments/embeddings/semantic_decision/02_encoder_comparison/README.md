# embedding-v2 screening experiment

Development-only. Nothing here is imported by `submission/src/` or
`tools/run_full.sh`. Historical 01 Prototype Margin artefacts under
`experiments/embeddings/semantic_decision/01_prototype_margin/` are not
modified.

**Protocol status: `FROZEN_FOR_SCREENING`.**
**Revision: `POST_FINAL_PRE_INFERENCE_AUDIT`.**
**`model_screen_status: OPENED_AND_SCORED_ONCE`** (Phase C seal).
The original `freeze_manifest.json` still records the pre-inference
`SEALED_UNOPENED` protocol freeze and is not rewritten.
No v2 final confirmation set. Phase A is complete. Amended Phase B is
complete. Phase C first screen is complete: all three candidates **DROP**.
Canonical thresholds remain in `freeze_manifest.phase_b.amended.json`
(e5_small 0.02, e5_base 0.02, qwen3_06b 0.06) and were not retuned.
See [`docs/embeddings/semantic_decision/02_encoder_comparison/PHASE_C.md`](../../../../docs/embeddings/semantic_decision/02_encoder_comparison/PHASE_C.md).
Historical closeout: [`docs/embeddings/semantic_decision/FINAL.md`](../../../../docs/embeddings/semantic_decision/FINAL.md).

`classifier.cosine` uses true cosine (L2 re-normalize, then dot). That is a
Phase B **RUNTIME NUMERICAL CORRECTNESS FIX**. It does not rewrite
`freeze_manifest.json`. The later **DEVELOPMENT-ONLY THRESHOLD POLICY
AMENDMENT** changes selection semantics only; the frozen grid is unchanged.

Redesign record: [`docs/embeddings/semantic_decision/02_encoder_comparison/REDESIGN.md`](../../../../docs/embeddings/semantic_decision/02_encoder_comparison/REDESIGN.md).
Frozen decisions: [`docs/embeddings/semantic_decision/02_encoder_comparison/FROZEN_DECISIONS.md`](../../../../docs/embeddings/semantic_decision/02_encoder_comparison/FROZEN_DECISIONS.md).

The freeze written immediately after redesign is preserved as
`freeze_manifest.pre_final_audit.json` (`SUPERSEDED_BEFORE_INFERENCE`).

Do **not** treat `runs/encode/` as post-redesign evidence. Those E5
encodes are pre-redesign. Qwen’s pre-redesign directory is empty.

## Inference phases

Do **not** encode or score `model_screen` first.

**Phase A** — encode `prototype` + `threshold_dev` only:

```bash
python3 experiments/embeddings/semantic_decision/02_encoder_comparison/run_encode.py --model-key e5_small --phase fit_dev
python3 experiments/embeddings/semantic_decision/02_encoder_comparison/run_encode.py --model-key e5_base --phase fit_dev
python3 experiments/embeddings/semantic_decision/02_encoder_comparison/run_encode.py --model-key qwen3_06b --phase fit_dev
```

Writes `runs/post_redesign/fit_dev/encode/{model_key}/`.

**Phase B** — representation diagnostics and per-model thresholds
(`threshold_dev` only):

```bash
python3 experiments/embeddings/semantic_decision/02_encoder_comparison/run_representation_screen.py --model-key e5_small
python3 experiments/embeddings/semantic_decision/02_encoder_comparison/run_classifier_screen.py --model-key e5_small --stage threshold_dev
```

Writes `runs/post_redesign/fit_dev/representation/` and
`runs/post_redesign/fit_dev/classifier/`.

**Phase C** — first screen is done. Do not overwrite
`runs/post_redesign/model_screen/`. A later run must be marked REPRODUCTION.

First-screen scoring used frozen banks plus
`score_first_screen.py` (no `--force-threshold`). The Phase B
`run_classifier_screen.py --stage model_screen` loader refuses encode
reports whose live `config_hash()` stamp differs from the original
protocol freeze; encode reports were left unmodified as first-encode
evidence.

Do not retune. Do not create a confirmation set. Do not integrate.

## Data contract only (safe now)

```bash
python3 experiments/embeddings/semantic_decision/02_encoder_comparison/validate_data.py
```

Install experiment deps into a local venv if needed:

```bash
.venv/bin/python -m pip install -r experiments/embeddings/semantic_decision/02_encoder_comparison/requirements.txt
```

Do not add these packages to production `requirements.txt`.
