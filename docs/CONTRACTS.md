# Input, output and scoring contracts

The pipeline was developed against a supplied specification, tone rubric and
metrics document. Those three documents and the evaluation dataset are not
redistributed. This page restates, in this project's own words, what the code
implements. The JSON Schemas in [`schemas/`](../schemas) are the field-level
contract, and `tools/validate_submission.py` enforces the invariants.

Some historical records and source comments still cite `docs/TASK_SPEC.md`,
`docs/TONE_RUBRIC.md` and `docs/TEST_METRICS_AND_CASES.md`. Those are the
undistributed originals. The citations are kept because several of the records
are checksummed.

## Input

- `corpus/<message_id>.eml`: raw messages, with no parsing or threading hints.
- `source_ledger.jsonl`: one row per message. It is the only authority for
  organisation, workspace, provenance and mailbox owner. Scope is never inferred
  from an address, a path or a subject.

## Output

Eight ordered JSONL files:

| File | One row per |
|---|---|
| `party_assignments.jsonl` | `From`/`To`/`Cc` address occurrence |
| `canonical_parties.jsonl` | resolved person, role mailbox or automated sender |
| `possible_same_party.jsonl` | plausible alias that was not merged |
| `message_participants.jsonl` | message, with sender, audience and thread |
| `tone_observations.jsonl` | message, scored or abstained |
| `relationship_tone_profiles.jsonl` | ordered pair of parties in a workspace |
| `relationship_edges.jsonl` | structural relationship with explicit proof |
| `authored_region_report.jsonl` | message, with the spans its sender wrote |

`quality_report.json` holds run diagnostics. It includes timing and machine
details, so it is not compared byte for byte and is not committed for the demo.

## Tone, acts and abstention

Each scored message gets five integer axes from 1 (low) to 5 (high): formality,
warmth, directness, urgency and deference. They describe the wording of the
sender's own text, not their feelings or the facts of the matter.

It can also carry any of seven communicative acts: `REQUEST`, `ESCALATION`,
`APOLOGY`, `APPROVAL`, `COMPLAINT`, `FYI` and `SOCIAL`.

`INSUFFICIENT_EVIDENCE` is a real answer, used for automated mail, for messages
with no authored text and for text too short to judge. It has no tone and no acts.

## Invariants

1. Every address occurrence belongs to exactly one party.
2. No party crosses organisations, and every row carries its ledger scope.
3. Every message has one participation row and one tone row.
4. The sender party holds the message's `From` address.
5. Only a role mailbox can send on behalf of someone else.
6. A possible match names two different parties and cites at least two occurrences.
7. A scored message has all five axes and evidence. An abstention has neither.
8. An evidence quote equals its source slice and avoids quoted text and boilerplate.
9. Predictions vary on every axis (standard deviation at least 0.35).
10. At most half of the two-way pairs may have identical tone in both directions.
11. A scored profile cites at least three scored messages, all from that exact
    ordered pair and workspace.
12. No tone value appears in identity or participation outputs, and tone is never
    used for access decisions.
13. The same input and configuration give the same bytes.

## Scoring

`tools/score_public.py` compares outputs with a labels directory. "Public" in its
name, and in historical records, means the labelled sample supplied to
participants of the original evaluation, as opposed to a withheld one. That
sample is not published here.

| Metric | Meaning | Target |
|---|---|---:|
| Identity pair macro-F1 | Same, possible or different party, averaged over the classes | ≥ 0.80 |
| Hard-merge precision | Share of merged pairs that should be merged | ≥ 0.97 |
| Mean / worst axis MAE | Absolute error per axis; abstaining on a scorable message costs 2.0 | ≤ 0.70 / ≤ 0.90 |
| Off-by-one accuracy | Scores within one step of the label | ≥ 0.80 |
| Acts macro-F1 | Averaged over the seven acts | ≥ 0.70 |
| Abstention F1 | Agreement on which messages cannot be scored | ≥ 0.70 |
| Over-claim rate | Unscorable messages that were scored anyway | ≤ 0.10 |
| Coverage | Scorable messages that were scored | ≥ 0.90 |
