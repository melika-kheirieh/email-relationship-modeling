# embedding-v3 experiment

Final bounded semantic follow-up after embedding-v1 REJECT and embedding-v2
Phase C DROP.

**One-time confirmation has been opened and scored.**
**Live status: `OPENED_AND_SCORED_ONCE`.**
**Final status: `REJECT`.**
**Do not retune. Do not integrate. Do not open another confirmation set.**

Canonical closeout: [`docs/embedding/v3/FINAL.md`](FINAL.md).
Family synthesis: [`docs/embedding/FINAL.md`](../FINAL.md).
Canonical pre-fit decisions:
[`docs/embedding/v3/FROZEN_DECISIONS.md`](FROZEN_DECISIONS.md).
Live confirmation seal:
[`experiments/embedding/v3/freeze_manifest.confirmation.json`](../../../../experiments/embeddings/semantic_decision/03_linear_probe/freeze_manifest.confirmation.json).

## Question

Was the major bottleneck the frozen embedding representation, or the
prototype-margin decision rule?

Test: frozen Qwen3-Embedding-0.6B vectors + seven independent one-vs-rest
L2 logistic probes. No new embedding model, no fine-tune, no prompt
engineering, no neural/LLM classifier, no hybrid lexical rules.

## Status

| Field | Value |
|---|---|
| Protocol freeze file | `FROZEN_PRE_FIT` / `V3_BOUNDED_LOGISTIC_PROBE` (unchanged historical file) |
| Development OOF | `READY_FOR_CONFIRMATION` |
| Final candidate | `FROZEN_FOR_CONFIRMATION` |
| Live confirmation | `OPENED_AND_SCORED_ONCE` |
| Final status | **REJECT** |
| Production integration | no |

v1 and v2 trees are immutable. The opened v2 `model_screen` remains disclosed
historical development material and is never again a holdout.

## Confirmation result (frozen candidate, C=1.0)

Macro P = 0.4048, macro R = 0.3810, macro F0.5 = 0.3952.
Definite-FP families = 3/25. Genuine useful recoveries = 5 families spanning
APOLOGY, APPROVAL, FYI, SOCIAL. REQUEST = 0/5. CF23 hard no-act control
predicted APPROVAL. CF24 greeting control was empty.

REJECT because CF23 overclaimed and macro precision was below 0.60.

The linear probe improved **OOF development** behaviour. That improvement
did not generalise reliably enough on the sealed confirmation set. OOF
success is not confirmation.

## Safe commands

```sh
python3 experiments/embeddings/semantic_decision/03_linear_probe/validate_data.py
```

Ordinary pytest must not download a model or import torch/sklearn at
module level.

Do not rerun `run_confirmation.py`. First-access evidence is already written
under `experiments/embedding/v3/runs/confirmation/first/`.
