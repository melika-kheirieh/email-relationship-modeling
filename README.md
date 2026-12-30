# Email Relationship Modeling

Turns raw `.eml` files into structured, traceable records: who is writing to whom,
which messages belong together, what each sender actually wrote, and how the tone
differs in each direction of a relationship. It handles English, French and Dutch.

It is an offline Python batch pipeline that uses explicit rules, not a model, at
runtime. LLM and embedding alternatives were built and measured against acceptance
gates. None passed, so none were shipped.

**What to look at**

- **Uncertainty is part of the output.** Unclear aliases stay unmerged, and
  messages without enough evidence are not scored.
- **Every prediction can be traced.** Each scored message quotes the exact source
  characters behind it, and a validator checks the quote.
- **Tone never feeds identity or threading.** Both are decided before tone is
  scored, and the validator rejects identity outputs that contain tone.
- **Runs are repeatable.** The same input gives the same bytes, and the full gate
  checks this.

## Example

This reply is in the [demo fixture](DATASET.md), a set of 25 invented messages:

```text
From: Tomas Wren <tomas.wren@harbourlight.example>
To: Ines Calder <ines.calder@harbourlight.example>

Hi Ines,

I apologise, the playlist slipped through my own muddle. The finished list is on
the station drive. With your permission, could you let me publish it tomorrow?

-----Original Message-----
This is my third reminder about the festival playlist. Send it now.
```

The pipeline scores only what Tomas wrote. The impatient quoted reminder does not
count towards his tone. This is an excerpt from
[`tone_observations.jsonl`](submission/output/tone_observations.jsonl), where each
axis runs from 1 (low) to 5 (high):

```json
{
  "message_id": "msg_7eab94f81d1985a6",
  "verdict": "SCORED",
  "acts": ["APOLOGY", "REQUEST"],
  "tone": {"formality": 2, "warmth": 2, "directness": 3, "urgency": 4, "deference": 5},
  "evidence": [{
    "part_ref": "text/plain", "span_start": 110, "span_end": 169,
    "quote": "With your permission, could you let me publish it tomorrow?"
  }]
}
```

Scored messages are then combined for each direction, with recent ones weighted
more:

| Direction | Scored messages | Directness | Urgency | Deference |
|---|---:|---:|---:|---:|
| Ines → Tomas | 6 | 3.4 | 3.9 | 2.7 |
| Tomas → Ines | 3 | 2.7 | 3.5 | 4.4 |

Ines writes from two addresses. They are merged because her signature matches on
both. A similar "T. Wren" address has no signature, so it is reported as a possible
match and not merged.

The rules also miss things. "You need to finish the festival playlist today" is not
recognised as a request, and
[a test](tests/production/test_demo_expectations.py) records that miss.

## How it works

```mermaid
flowchart LR
    A[Raw .eml + source ledger] --> B[Addresses & scope]
    B --> C[Identity resolution]
    C --> D[Participants & threads]
    C --> U[Possible matches, unmerged]
    D --> E[Authored text]
    E --> F[Tone & acts]
    F --> G[Directional profiles]
```

| Stage | Main decision |
|---|---|
| Scope | Organisation and workspace come only from the source ledger, never from message content |
| Identity | Addresses merge only on strong signature evidence; weaker evidence becomes a possible match |
| Threads | Reply headers are checked against scope, dates and participants before they are trusted |
| Authored text | Quotes, signatures, disclaimers, attachments and forwarded messages are excluded |
| Tone and acts | Five 1–5 axes and seven acts such as `REQUEST` or `APOLOGY`; abstains when evidence is too thin |
| Profiles | A → B and B → A stay separate, and each needs at least three scored messages |

The reasoning is in the [design note](docs/DESIGN_NOTE.md) and the
[decision log](docs/DECISIONS.md).

## Outputs and validation

The pipeline writes eight JSONL files, described in
[the contracts](docs/CONTRACTS.md#output) and checked by a validator.

### Historical evaluation (not reproducible here)

These results come from a supplied synthetic dataset of 402 messages, with 80 tone
labels and 82 identity-pair labels. The dataset is not redistributed, so the
numbers cannot be reproduced from this repository.

| Metric | Target | Historical result |
|---|---:|---:|
| Identity pair 3-class macro-F1 | >= 0.80 | 0.9101 |
| Hard-merge precision | >= 0.97 | 1.0000 |
| Mean per-axis MAE (abstention-penalised) | <= 0.70 | 0.5775 |
| Worst-axis MAE | <= 0.90 | 0.8310 |
| Mean per-axis off-by-one accuracy | >= 0.80 | 0.9099 |
| Acts macro-F1 | >= 0.70 | 0.9362 |
| Abstention F1 | >= 0.70 | 0.9000 |
| Over-claim rate | <= 0.10 | 0.0000 |
| Coverage of scorable messages | >= 0.90 | 0.9718 |

**The rules were tuned on these same labels.** Read the numbers as development
results, not as accuracy on unseen mail. The
[evaluation page](docs/evaluation/README.md) has the full report, the code versions
behind it, and what can be checked here.

## Alternatives tested and not shipped

| Approach | Result | Decision |
|---|---|---|
| Two LLMs for tone and acts | Tone error 0.207 against 0.103 for the rules; one model also failed a prompt-injection check | Not integrated |
| Embeddings with a linear classifier | Macro precision fell from 0.93 in development to 0.40 on held-out confirmation data | Not integrated |
| Embeddings for retrieval, linking and deduplication | Some gains, but each design failed its development gate | Not integrated |
| Embedding and graph retrieval, verified by rules | No gain over BM25 keyword search on the development benchmark | Not integrated |

The LLM benchmark had only 21 cases, and some of its sentences were also used to test
the rules, which favours the rules. These results apply to the designs tested, not to
LLMs or embeddings in general. The full records are in
[LLM experiments](docs/EXPERIMENTS.md) and
[embedding experiments](docs/embeddings/FINAL.md). The embedding work is closed, with
status `CLOSED_NO_INTEGRATION`. The final test sets of the five retrieval-based designs
were never opened, because each failed in development.

## Quick start

Python 3.11 is the tested version. The pipeline itself uses only the standard
library; `pytest` is the one dependency.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./tools/run_full.sh
```

Or with Docker:

```sh
docker build -t email-relationship-modeling .
docker run --rm email-relationship-modeling
```

Both run the full gate: input checks, about 800 tests, a fresh pipeline run, a
determinism check and output validation. Nine tests are skipped on purpose.
[Development notes](docs/DEVELOPMENT.md#running-individual-steps) list the
individual commands.

## Limitations

- **Generalisation is unproven.** Some rules use phrases seen in the evaluation
  data, so they may be overfitted to it. Accuracy on real mail was never measured.
- **Some axes are weaker.** Formality and deference are the least reliable,
  especially in Dutch and in French, which had only six labelled messages.
- **Confidence is a rank, not a probability.** It separated high- and medium-risk
  predictions only weakly.
- **Evidence is not a full explanation.** A quote shows where a score came from, but
  may not account for all five axes.
- **Scale is small.** It runs in memory as a single process, for hundreds of
  messages. Party and thread IDs can change when new mail is added.
- **Relationships are conservative.** It does not infer structural relationships or
  tone trends from weak evidence.

The design note covers [scaling](docs/DESIGN_NOTE.md#8-behaviour-at-10-million-messages)
and [what real mail would require](docs/DESIGN_NOTE.md#9-before-a-real-client-mailbox).

## More documentation

- [Development findings](docs/DEVELOPMENT.md): a short account of what was built, tested and rejected
- [Adversarial tests](docs/ADVERSARIAL_BENCHMARK.md) and the
  [external French/Dutch check](docs/EXTERNAL_FR_NL_DIAGNOSTIC.md)
- [Commit timeline](docs/HISTORY.md), [publication changes](docs/PUBLICATION.md),
  [release notes](RELEASE_NOTES.md) and [notice](NOTICE.md)

The project was developed privately in August and September 2026 and published as a
single commit, because the private history contains the evaluation dataset.
