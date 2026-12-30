# embedding-v3 logistic-probe experiment

Development-only. Nothing here is imported by `submission/src/` or
`tools/run_full.sh`. embedding-v1 and embedding-v2 artefacts are not
modified.

**Protocol status: `FROZEN_PRE_FIT` (historical pre-fit freeze file).**
**Revision: `V3_BOUNDED_LOGISTIC_PROBE`.**
**Live confirmation: `OPENED_AND_SCORED_ONCE`.**
**Final status: `REJECT`.**
**Production integration: no.**

The pre-fit `freeze_manifest.json` is unchanged and still records
`SEALED_UNOPENED` as the freeze-time state. The live confirmation record is
`freeze_manifest.confirmation.json`.

Canonical closeout:
[`docs/embeddings/semantic_decision/03_linear_probe/FINAL.md`](../../../../docs/embeddings/semantic_decision/03_linear_probe/FINAL.md).
Historical closeout:
[`docs/embeddings/semantic_decision/FINAL.md`](../../../../docs/embeddings/semantic_decision/FINAL.md).
Canonical decisions (pre-fit freeze):
[`docs/embeddings/semantic_decision/03_linear_probe/FROZEN_DECISIONS.md`](../../../../docs/embeddings/semantic_decision/03_linear_probe/FROZEN_DECISIONS.md).
Protocol/status note:
[`docs/embeddings/semantic_decision/03_linear_probe/EXPERIMENT.md`](../../../../docs/embeddings/semantic_decision/03_linear_probe/EXPERIMENT.md).

Do **not** retune C, thresholds, or heads. Do **not** open another confirmation
set. Any later embedding work must be a separately versioned experiment.

## Safe commands now

```sh
python3 experiments/embeddings/semantic_decision/03_linear_probe/validate_data.py
python3 -m pytest tests/embeddings/semantic_decision/test_linear_probe_data.py tests/embeddings/semantic_decision/test_linear_probe_policy.py tests/embeddings/semantic_decision/test_linear_probe_classifier.py tests/embeddings/semantic_decision/test_linear_probe_folds.py tests/embeddings/semantic_decision/test_linear_probe_representation.py tests/embeddings/semantic_decision/test_linear_probe_development_fit.py tests/embeddings/semantic_decision/test_linear_probe_final_candidate.py tests/embeddings/semantic_decision/test_linear_probe_confirmation.py tests/embeddings/semantic_decision/test_closeout.py
```

`run_encode.py --phase confirmation` remains refused (policy flag is still
false). The authorised one-time runner was `run_confirmation.py`.
