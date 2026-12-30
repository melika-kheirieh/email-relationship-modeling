# Data in this repository

## Demonstration fixture

`data/input/` holds 25 invented messages about a fictional community radio
station, plus `source_ledger.jsonl`. They were written for this repository and
share no messages, people, addresses or identifiers with the original
evaluation dataset.

The fixture exists to run every stage and give the tests real input. It is **not
a benchmark**: it has no labels, it was written with knowledge of the rules,
and no quality claim can be drawn from it.

| Behaviour | In the fixture |
|---|---|
| Identity | One person with two addresses, merged on matching signatures; a similar pair left unresolved |
| Role mailbox | One message signed by a colleague, one unsigned |
| Automated mail | Out-of-office, bounce and no-reply, all abstained on |
| Threading | Replies, a reply to an unknown message, `Re:` and `Antw:` prefixes |
| Direction | One pair writing both ways with different tone |
| Workspaces | The same pair active in two workspaces |
| Languages | English, French and Dutch |
| Encodings | UTF-8, base64, ISO-8859-1 quoted-printable, HTML only |
| Audience | A mailbox owner missing from the headers |
| Structure | "reports to" wording that is audited but does not become an edge |

Known rough edges are left as they are, because the rules were not tuned to the
fixture. For example, the French and Dutch samples are too few to say anything
about those languages.

All addresses use reserved domains, checked by `tools/validate_synthetic.py`.

## Original evaluation dataset (not included)

The recorded metrics come from a supplied synthetic dataset: 402 messages in one
organisation and two workspaces, with 80 tone labels and 82 identity-pair labels.
Its messages, labels and the outputs derived from them are not redistributed.

Anyone authorised to hold that dataset can score this code against it. Keep the
files outside the repository and pass their paths:

```sh
python3 tools/run_submission.py --input-dir <input> --labels-dir <labels> --output-dir <output>
python3 tools/score_public.py --labels-dir <labels> --output-dir <output>
```
