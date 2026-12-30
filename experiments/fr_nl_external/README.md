# FR/NL external diagnostic

**Diagnostic only.** These scripts are not used by the submission runtime.
They do not use Email Intelligence Pipeline public/reference labels for tuning, do not write to the
official `data/input/`, and do not commit external datasets. Normal full runs
and normal tests require no network access.

## Purpose

- MASSIVE (`AmazonScience/massive`, CC BY 4.0) supplies parallel English,
  French, and Dutch utterances for semantic/REQUEST consistency checks.
- EuroChef+ (`BenTouss/eurochef-cs`, MIT) supplies synthetic French and Dutch
  support messages for coarse urgency/emotion diagnostics.

External intents and tags are diagnostics, not Email Intelligence Pipeline labels or ground truth.
MASSIVE contains voice-assistant language rather than ordinary email, and
EuroChef+ tags do not map directly to Email Intelligence Pipeline's ordinal rubric.

The recorded French/Dutch results are development evidence with a retained
protocol and partial artifacts; the selected raw rows were not retained for a
fully replayable experiment.

## Prepare

Preparation uses only the Python standard library and the Hugging Face Dataset
Viewer API. The output directory is required and should remain outside the
repository. An optional external cache makes interrupted/rate-limited runs
resumable; requests have a small bounded retry, except permanent 4xx responses.

**Current MASSIVE availability.** Checked on 2026-10-18, the Dataset Viewer no
longer serves `AmazonScience/massive`: the Hub repository contains a
`massive.py` loading script and no data files, `is-valid` reports no viewer
support, `/splits` returns HTTP 500 ("Dataset scripts are no longer
supported"), and `/rows` returns HTTP 404. The preparer records
`"massive": {"status": "UNAVAILABLE"}` in `manifest.json` and still prepares
the EuroChef+ sample; `evaluate.py` reports MASSIVE as unavailable. Replaying
the MASSIVE part needs a different official distribution of the data, which
this standard-library script does not implement. The recorded historical
results below are unaffected.

```sh
python3 experiments/fr_nl_external/prepare.py \
  --output-dir /tmp/email-pipeline-external-fr-nl \
  --cache-dir /tmp/email-pipeline-external-fr-nl-cache
```

The recorded diagnostic used a historical seed not published in this release.
The preparation script now defaults to `email-pipeline-fr-nl-v2`; its samples
are a separate diagnostic and must not be assigned the historical metrics. The recorded experiment found 271
eligible parallel MASSIVE IDs and selected 16 EN/FR/NL triples. It found 838
eligible EuroChef+ French/Dutch rows and selected 40 messages (20 per language).
`manifest.json` records sources, licenses, split/config metadata, eligible and
selected counts, selection IDs/hashes, and the seed. Dataset Viewer does not
provide a convenient immutable revision here, so no revision is fabricated.

## Evaluate

```sh
python3 experiments/fr_nl_external/evaluate.py \
  --repo-root . \
  --data-dir /tmp/email-pipeline-external-fr-nl
```

The report defaults to `DATA_DIR/report.json`; use `--output PATH` to choose
another external location. Evaluation imports current deterministic heuristics
only when this script is run. Neither script is imported by production,
normal pytest, or `tools/run_full.sh`.

See [`docs/EXTERNAL_FR_NL_DIAGNOSTIC.md`](../../docs/EXTERNAL_FR_NL_DIAGNOSTIC.md)
for the recorded findings, production hardening outcome, false-positive review,
and release guard. The historical temporary curl/page-cache workaround
described there is not part of these scripts; it is replaced by the small
standard-library retry and optional cache above.
