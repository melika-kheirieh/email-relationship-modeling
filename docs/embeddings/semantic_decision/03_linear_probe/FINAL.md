# embedding-v3 — final record

**Status: CLOSED. Decision: REJECT FOR INTEGRATION.**

Confirmation was opened and scored **once**. C, thresholds, and heads were
not changed afterwards. Production communicative-act detection is unchanged.

This file is the canonical v3 closeout. Supporting protocol and seals:

- Pre-fit freeze: [`FROZEN_DECISIONS.md`](FROZEN_DECISIONS.md)
- Protocol/status note: [`EXPERIMENT.md`](EXPERIMENT.md)
- Confirmation seal: [`experiments/embeddings/semantic_decision/03_linear_probe/freeze_manifest.confirmation.json`](../../../../experiments/embeddings/semantic_decision/03_linear_probe/freeze_manifest.confirmation.json)

Family-level synthesis across historical v1–v3: [`docs/embeddings/semantic_decision/FINAL.md`](../FINAL.md).

## A. Question

Was the bottleneck **representation quality** or the **prototype-margin
decision rule**?

v2 had already shown that `Qwen3-Embedding-0.6B` had stronger representation
geometry than E5 on several acts, while a uniform prototype-centroid
cosine-margin classifier still failed held-out behavioural precision. v3
held the Qwen representation **frozen** and replaced only the decision rule
with seven independent logistic probes.

## B. Frozen representation

Unchanged from the audited v2 Qwen encode:

| Field | Frozen value |
|---|---|
| Model | `Qwen/Qwen3-Embedding-0.6B` |
| Revision | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Tokenizer revision | same SHA |
| Instruction | `Represent the communicative acts the sender performs toward the recipient in this professional email.` |
| Format | `Instruct: {instruction}\nQuery:{text}` |
| Padding | left |
| Pooling | last-token |
| Normalization | L2 |
| Device | CPU |
| Dimension | 1024 |

No prompt engineering, fine-tuning, or additional embedding model.

## C. Learned decision rule

Seven independent one-vs-rest L2 logistic heads
(`REQUEST`, `APPROVAL`, `FYI`, `APOLOGY`, `COMPLAINT`, `ESCALATION`, `SOCIAL`).

- `penalty=l2`, `solver=lbfgs`, `class_weight=balanced`, `max_iter=2000`, `random_state=0`
- selected global **C = 1.0**
- frozen per-act probability thresholds: REQUEST 0.55, COMPLAINT 0.55, all others 0.50
- no argmax, no lexical features, no hybrid, no post-confirmation threshold change

## D. Development OOF

Unit: 66 independent English-root families (v2 prototype + threshold_dev +
opened `model_screen`, the last treated as disclosed historical development).

At C=1.0 and the frozen thresholds:

| Metric | Value |
|---|---|
| Macro precision | 0.9286 |
| Macro recall | 0.4649 |
| Macro F0.5 | 0.6945 |
| Definite-FP families | 2 / 66 |
| Genuine useful-recovery families | 17 |
| Useful-recovery acts | all 7 |

READY_FOR_CONFIRMATION under the predeclared development rule.

REQUEST was weak even here: **1/9 TP**, precision 1.0, recall 0.111, a single
recovery family (`PF02`) in a single fold. That is development evidence, not
confirmation.

## E. Sealed confirmation

25 new English-root families, authored and independence-reviewed before any
v3 classifier output. Opened exactly once.

| Metric | Value |
|---|---|
| Macro precision | 0.4048 |
| Macro recall | 0.3810 |
| Macro F1 | 0.3857 |
| Macro F0.5 | 0.3952 |
| Definite-FP families | 3 / 25 |
| Genuine useful-recovery families | 5 |
| Useful-recovery acts | 4 (APOLOGY, APPROVAL, FYI, SOCIAL) |

Per-act summary:

| Act | TP | FP | FN | Precision |
|---|---:|---:|---:|---:|
| REQUEST | 0 | 0 | 5 | 0.00 |
| APPROVAL | 1 | 2 | 1 | 0.33 |
| FYI | 1 | 1 | 1 | 0.50 |
| APOLOGY | 2 | 0 | 1 | 1.00 |
| COMPLAINT | 0 | 0 | 2 | 0.00 |
| ESCALATION | 0 | 0 | 3 | 0.00 |
| SOCIAL | 2 | 0 | 0 | 1.00 |

REQUEST = **0/5**. COMPLAINT = 0 TP. ESCALATION = 0 TP.

Hard controls:

- CF23 (no-act) predicted APPROVAL — hard-control failure
- CF24 (greeting / empty content) predicted [] — pass

Multi-act families CF16 (APOLOGY+REQUEST) and CF17 (COMPLAINT+ESCALATION)
recovered neither expected act.

Live confirmation status: `OPENED_AND_SCORED_ONCE`. Final status: **REJECT**.

## F. Decision

**REJECT FOR INTEGRATION.**

Do not integrate the frozen Qwen + logistic-probe candidate into the
production communicative-act detector. Do not retune C or thresholds. Do not
open another confirmation set.

## G. Interpretation

Representation signal and classifier generalization are different claims.

The frozen Qwen vectors still contained recoverable act signal on this
confirmation set: five families were genuine useful recoveries, and APOLOGY
and SOCIAL were precise when they fired. That is evidence of **semantic
signal in the representation**.

The learned linear boundary did **not** convert that signal into reliable
held-out behaviour. Precision collapsed relative to OOF development, REQUEST
did not replicate, and a hard no-act control overclaimed APPROVAL. That is
evidence about **this decision rule on this small independent set**, not a
claim that the representation “failed to understand email.”

## H. What this experiment does not establish

This REJECT does **not** establish that:

- embeddings are generally useless,
- a supervised or fine-tuned embedding would fail,
- a larger real labelled email corpus would fail,
- an LLM classifier would fail,
- multilingual accuracy was measured (confirmation was English-root only;
  synthetic FR/NL was never independent accuracy evidence).

OOF development success is not held-out confirmation. Qwen geometry is not
production classification quality.

## Hashes

| Seal | SHA-256 |
|---|---|
| Pre-fit config hash | `91e133a6178ad5dcf7be3bb975227bccfb117f471a1240d535166bf54c08a33c` |
| Development-fit seal | `c2252fcf4583929bfb826466f6efce22a34d01d3386623a571998e3d9f0ba0db` |
| Final-candidate seal | `9bd9a63fb378a2cb3c5298c56ab238187d9a6f5f6e924abb10a6adf9394da3cd` |
| Confirmation seal | `c2b43faca26ee924cb2e4d09091fe006f464b773d9b00e5ecf3e473b52ebec2b` |
| Confirmation data | `f316f96c8a7e49b1339e2cdfdbe914562da75e17daaf20ab938ae70f79131457` |
