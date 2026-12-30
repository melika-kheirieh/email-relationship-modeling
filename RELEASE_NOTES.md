# Email Relationship Modeling: code-first public release

- Offline, deterministic pipeline for email identity, threading, authored text,
  multilingual tone and directional relationship profiles.
- A 25-message demonstration fixture, with committed outputs, runs every stage.
- Validators, output schemas, the scorer and the full test suite.
- Frozen records of the experiments that were tried and rejected.
- Historical metrics, clearly separated from what can be reproduced here.

The original evaluation dataset, its labels and derived outputs are not included.
See [DATASET.md](DATASET.md) and [docs/PUBLICATION.md](docs/PUBLICATION.md).

The sections below record hardening done before this release. Their corpus, label
and Docker statements, and their test counts, describe the private snapshot that
still held the original dataset.

## Functional hardening after publication cleanup

Current-message body selection now excludes complete attachment and nested-message
subtrees, preserving eligible plain-text preference and HTML fallback. Forwarded
attachment signatures and prose cannot supply the outer sender's identity or tone
evidence. Messages with only attachments have no eligible body.

Submission validation requires the selected source part and an exact source-slice
quote, in addition to valid offsets and exclusion of quoted or boilerplate text.
The validator regression fixtures generate complete valid pipeline outputs, so
they also work when the runtime report is absent from the Docker source copy.
The three embedding-program closeout guards and neutral reviewer summary have
been restored from the preserved development record. Current runnable experiment
instructions use the migrated layout; confirmation commands are historical
reference only. No historical result is attributed to revised code or prompts.

Verification on Python 3.11.9: 18 focused regressions pass; the normal full gate
passes with 784 tests passed and nine intentional skips (the opt-in sealed lockbox
and eight checks requiring excluded local experiment runs). All eight semantic
outputs remain byte-identical to the pre-fix standalone snapshot; determinism is
8/8. Docker verification on Python 3.11.15 also passes with 784 tests and nine
intentional skips. No corpus bytes, calibration labels or historical evaluation results changed,
and no sealed final evaluation was rerun.

`PACKAGE_MANIFEST.sha256` is refreshed only for current release integrity. Frozen
experiment records and their historical digests remain unchanged. The preceding
release manifest and output baseline are retained in the external audit directory.
The regenerated quality report changes its current configuration fingerprint and
machine/runtime telemetry; its scientific and public-calibration results remain
unchanged.

## Release-readiness review corrections

- Named text files (`filename=` or legacy `name=`, including `inline`
  disposition) are attachments, not body candidates. Previously such a file
  beside an HTML-only body supplied the sender's tone evidence and signature,
  which could hard-merge two different senders.
- A message without a `From` address is rejected by `validate_inputs.py`
  (`MISSING_FROM_ADDRESS`) and by the pipeline, instead of producing a
  `from_party_id` with no canonical party.
- `validate_submission.py` checks that participation and tone rows carry the
  ledger's `org_id`/`workspace_id`, keeps profile provenance and the symmetry
  check within one workspace, and reports `SCOPE_MISMATCH` /
  `PROFILE_SCOPE_MISMATCH`.
- `.gitattributes` keeps LF bytes under `core.autocrlf=true`, so manifest
  verification, committed-output checks and `tools/run_full.sh` work on such
  checkouts.
- The optional FR/NL preparer records MASSIVE as unavailable, because the
  Dataset Viewer no longer serves that script-based dataset, and still prepares
  EuroChef+.
- `.dockerignore` cache, sidecar, secret-name and temporary-file patterns apply
  at every depth. Docker matches unprefixed patterns only at the context root,
  so nested `__pycache__` files and `.DS_Store` previously entered the image.

All eight semantic outputs remain byte-identical; corpus, labels and
historical results are unchanged. Verification on Python 3.11.14: 794 tests
passed, nine intentional skips, determinism 8/8.
