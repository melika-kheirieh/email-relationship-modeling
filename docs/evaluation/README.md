# Historical evaluation and code provenance

[`historical_quality_report.json`](historical_quality_report.json) is the report
from the original private repository, as it stood at the final private commit
`762c0ce`. One value was changed for publication: the organisation identifier now
reads `org_original`. The SHA-256 of the unedited file is
`25e4d86540afbdb2281d240e0eb7a0aa793a7ce6119f156cf2cf4c1ce7fcc281`.

It was measured on a supplied synthetic dataset of 402 messages, with 80 tone labels
and 82 identity-pair labels. The dataset is not redistributed. "Public" in field
names means the labelled sample supplied for the original evaluation, not
published data.

## Which code produced it

The report records a fingerprint: a hash of every file that can affect the
predictions. The code changed after the report was written, so the published
fingerprint is different.

| Code | Fingerprint | Change |
|---|---|---|
| `63d8f37`, 16 August 2026 | `f7863cd3c2735c54d5b63814b83b951b44b87472557e84a18989c03bdbf3bea3` | Produced the report |
| `762c0ce`, 1 September 2026 | `89a53636213f0dcd41a9f8d721f615b6e4a7c38cc51b8c9aae8d171aea45352c` | Internal refactoring; the report was not regenerated |
| This release | `0823ae888da02d5e0694fd91c0da33304591f728f19f73cbd86da4e8c8671ba7` | Functional hardening, and one reworded comment |

The hardening changes behaviour in two cases:

- Attachments, named text files and forwarded messages can no longer supply the
  sender's text or signature.
- A message without a `From` address is rejected.

Neither case changes a result on the original dataset. Before publication, all
three versions were run on it privately. Each one produced the same bytes for all
eight output files, matching the hashes in the report. The published code also gave
the same value for every metric. That comparison cannot be repeated without the
dataset. `tests/test_historical_results.py` fails if the inference code changes
without this page being updated.

## What can be checked from this repository

| Claim | Checkable here? |
|---|---|
| The pipeline runs and meets its output invariants | Yes, on the demo fixture |
| Outputs are deterministic (8 of 8 files) | Yes |
| Behaviour covered by the test suite | Yes |
| The published code is the version described above | Yes, by fingerprint |
| Experiment records are intact | Yes, by checksum; the runs themselves are historical |
| The historical metric values | No, they need the private dataset |
| Accuracy on real mail | No, it was never measured |
