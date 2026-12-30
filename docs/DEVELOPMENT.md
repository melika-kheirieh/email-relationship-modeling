# Development findings

This project was developed and evaluated before its standalone publication.
The historical experiment dates and measured results in the linked records
refer to those evaluations, not to the initial release commit.

## Final production design

The pipeline keeps authoritative ledger scope, conservative identity resolution,
validated threading, authored-text extraction, multilingual heuristic tone,
explicit abstention, and directional profiles. Tone stays downstream of identity
and scope. Exact evidence and deterministic output make decisions inspectable.

The historical calibration sample, which is not redistributed, contained 80 tone
labels and 82 identity pairs. Identity macro-F1 is 0.9101, hard-merge precision 1.0000, mean tone-axis
MAE 0.5775, acts macro-F1 0.9362, and abstention F1 0.9000. These results describe
this bounded sample; they do not establish hidden-set or mailbox-scale accuracy.

## Approaches tested and rejected

- **Remote LLM shadow inference.** On the original 21-case development
  benchmark, the deterministic baseline had tone MAE 0.103448 over 29
  adjudicated axes and acts F1 1.000000 over 12 adjudicated cases. The frozen
  Terra and Sol runs both had MAE 0.206897, with acts F1 0.888889 and 0.842105.
  Sol also failed one prompt-injection invariant. Neither cleared the
  integration gates. A separate prompt-alignment diagnostic reduced Sol MAE
  to 0.137931 without improving acts F1; it reused development cases and did
  not establish generalisation. See [the experiment record](EXPERIMENTS.md).
- **Embedding semantic decisions.** Prototype-margin, encoder comparison and
  linear-probe tracks found representation signal but insufficient trusted
  decision reliability. Their recorded closeouts remain available; no
  confirmation or final evaluation was repeated for publication.
- **Embedding candidate generation and verified hybrids.** Evidence retrieval,
  semantic linking and semantic deduplication failed their development gates.
  The first verified hybrid added no embedding rescues over saturated BM25
  candidate inclusion. A separately preregistered graph/identity variant
  produced identical trusted outcomes across its four systems and zero
  incremental graph/semantic value on development. Its final remains sealed.
  See [the embedding synthesis](embeddings/FINAL.md).
- **External multilingual diagnostics.** A bounded French/Dutch review supported
  narrow request, urgency and recipient-directed complaint guards. At that
  implementation stage, 12 of 402 tone observations changed, identity and
  evidence remained fixed, and public acts macro-F1 moved from 0.9329 to
  0.9362. These historical changes preceded publication and are separate from
  the publication-only provenance updates. See [the diagnostic](EXTERNAL_FR_NL_DIAGNOSTIC.md).

The final design retains the offline rules because the tested alternatives did
not demonstrate enough reliable incremental value to justify their operational
cost and complexity. This is a conclusion about the measured designs and
benchmarks, not a general rejection of LLMs or embeddings.

## Running individual steps

`./tools/run_full.sh` runs everything. The steps can also be run separately:

```sh
python3 tools/validate_inputs.py data/input            # input package
python3 tools/validate_synthetic.py data/input         # only reserved domains
python3 submission/src/pipeline.py \
  --input-dir data/input --output-dir submission/output  # pipeline only
python3 tools/run_submission.py                        # pipeline, report, determinism
python3 tools/validate_submission.py data/input submission/output
python3 tools/check_committed_outputs.py               # committed outputs are current
python3 -m pytest -q
```

`tools/score_public.py`, `tools/analyze_tone_public.py` and
`tools/audit_prediction_evidence.py` need labels, which are not distributed.

`shasum -a 256 -c PACKAGE_MANIFEST.sha256` checks the release files. The manifest
leaves out itself and the machine-dependent `quality_report.json`.

The optional embedding experiments have their own runtime, described in
[PORTABILITY.md](embeddings/PORTABILITY.md).

## Remaining limits

Public examples can encourage template overfitting. Formality and deference
remain weaker axes, and confidence ranks are not calibrated probabilities.
The implementation is an in-memory batch pipeline, not an incremental mailbox
service. Incremental identifiers, real-mail consent and privacy controls,
scale testing and independent held-out evaluation would require separate work.
