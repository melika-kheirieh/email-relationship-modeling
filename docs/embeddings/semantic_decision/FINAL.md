# Embedding experiments — final synthesis

**Overall status: CLOSED. No production integration.**

Frozen multilingual embedding representations contained meaningful semantic
act signal, especially with `Qwen3-Embedding-0.6B`. None of the tested
embedding-based decision designs produced sufficiently reliable independent
held-out behaviour to justify integration into the production
communicative-act detector.

This is the canonical historical closeout for the semantic-decision program.

| Track | Question | Canonical closeout | Status |
|---|---|---|---|
| [01 Prototype Margin](01_prototype_margin/EXPERIMENT.md) (historical v1) | Can a frozen multilingual embedding recover acts? | [01_prototype_margin/EXPERIMENT.md](01_prototype_margin/EXPERIMENT.md), [01_prototype_margin/FINAL.md](01_prototype_margin/FINAL.md) | CLOSED — tested candidate **REJECT**; representation **INCONCLUSIVE** |
| [02 Encoder Comparison](02_encoder_comparison/PHASE_C.md) (historical v2) | Does a cleaner encoder comparison change that? | [02_encoder_comparison/PHASE_C.md](02_encoder_comparison/PHASE_C.md) | CLOSED — all three **DROP** |
| [03 Linear Probe](03_linear_probe/FINAL.md) (historical v3) | Was the bottleneck representation or the margin rule? | [03_linear_probe/FINAL.md](03_linear_probe/FINAL.md) | CLOSED — **REJECT** after sealed confirmation |

Machine-readable index: [`experiments/embeddings/semantic_decision/FINAL.json`](../../../experiments/embeddings/semantic_decision/FINAL.json).

Code lives under [`experiments/embeddings/semantic_decision/`](../../../experiments/embeddings/semantic_decision/).
Production inference does not import that namespace.

## Why the experiment exists

A review question asked whether embeddings could improve understanding of
email semantics. Rather than integrating embeddings speculatively, the
project evaluated them as a bounded experiment: frozen multilingual
representations, increasingly rigorous classifier designs, family-level split
discipline, held-out screening, a sealed independent confirmation set, and
explicit abstention/reliability requirements.

Negative results are retained. They are part of the evidence.

## Comparison

Development and held-out rows are labelled separately. They are not the same
evaluation.

| Experiment | Representation | Decision rule | Evaluation | Key result | Decision |
|---|---|---|---|---|---|
| v1 | e5-small | sparse prototype margin, t=0.04 | development + opened final diagnostic | low precision/recall; FYI scale and sparse banks confound representation vs classifier | REJECT tested candidate; representation INCONCLUSIVE |
| v2 e5-small | e5-small | uniform prototype margin, t=0.02 | held-out `model_screen` (21 English roots) | 10 definite-FP families; MS15 hard-control overclaim | DROP |
| v2 e5-base | e5-base | uniform prototype margin, t=0.02 | same `model_screen` | 15 definite-FP families; MS14 and MS15 overclaim | DROP |
| v2 Qwen | Qwen3-Embedding-0.6B | uniform prototype margin, t=0.06 | same `model_screen` | stronger geometry; 9 definite-FP families; MS14 overclaim; REQUEST 0/4 | DROP |
| v3 Qwen | same frozen Qwen | seven OvR L2 logistic heads, C=1.0 | **OOF development** (66 English roots) | macro P=0.9286; 2/66 FP families; 17 useful families | READY_FOR_CONFIRMATION |
| v3 Qwen | same frozen Qwen | same frozen probe | **sealed confirmation** (25 new English roots, once) | macro P=0.4048; REQUEST 0/5; CF23 hard failure | REJECT |

## v1 — first probe

Question: can frozen multilingual embeddings recover semantic acts that the
deterministic layer misses, without breaking precision-first behaviour?

Finding: the tested sparse prototype-margin candidate performed poorly on
the opened final diagnostic (19 independent families, zero genuine useful
recoveries, FYI default, control over-claims).

Important limitation: FYI had no negative prototypes, so its score lived on
a different scale, and prototype banks were sparse. That confounded
representation quality with classifier design.

Decision: tested candidate **REJECT** for integration. Representation-level
result **INCONCLUSIVE**. Production unchanged.

## v2 — controlled encoder comparison

Changes: uniform margin formulation, stronger banks, family-level leakage
controls, an independent `model_screen`, and three frozen encoders
(multilingual-e5-small, multilingual-e5-base, Qwen3-Embedding-0.6B).

Finding: Qwen had much clearer representation geometry on several acts than
either E5 model. Held-out prototype-margin behaviour still had unacceptable
false-positive spread and hard-control failures. REQUEST never fired on any
English-root screen family for any encoder.

Decision: **all three DROP**. No confirmation set. No production integration.

Interpretation: representation quality and decision-rule quality are
different. Stronger Qwen geometry did not become reliable behavioural
precision under prototype similarity.

## v3 — learned linear boundary

Changes: Qwen frozen; seven independent logistic heads; OOF C and threshold
selection; a new sealed confirmation set that is not the v2 screen.

Development OOF looked strong: macro P=0.9286, R=0.4649, F0.5=0.6945,
2/66 definite-FP families, 17 useful families spanning all seven acts.

Confirmation did not: macro P=0.4048, R=0.3810, F0.5=0.3952, 3/25
definite-FP families, REQUEST 0/5, COMPLAINT 0 TP, ESCALATION 0 TP, CF23
hard no-act control predicted APPROVAL.

Decision: **REJECT**. Do not integrate this frozen Qwen + logistic-probe
candidate.

## The most important lesson

**Good embedding-space separation is not sufficient evidence for a
production decision rule.**

Qwen is the concrete example. It showed stronger representation geometry
than E5, including on several acts that later recovered under a linear
probe in development. REQUEST geometry still did not translate into
reliable REQUEST detection: 0/4 on the v2 screen, 1/9 in v3 OOF (one
family, one fold), 0/5 on v3 confirmation.

v3 adds a second form of the same lesson: a learned boundary can look
strong under OOF development and still fail on a truly independent
scenario set. The primary confirmation failure was not merely lower
recall. Precision and boundary reliability did not generalize.

### REQUEST in particular

| Evaluation | REQUEST result |
|---|---|
| v2 Qwen `model_screen` | 0/4 |
| v3 OOF development | 1/9; P=1.0; R=0.111; one family / one fold |
| v3 confirmation | 0/5 |

Two confirmation REQUEST probabilities were 0.521 and 0.530 against the
frozen threshold 0.55. The threshold was **not** lowered. Changing it after
confirmation would invalidate the holdout interpretation.

### Development → confirmation gap

| | v3 OOF development | v3 sealed confirmation |
|---|---:|---:|
| Macro P | 0.9286 | 0.4048 |
| Macro R | 0.4649 | 0.3810 |
| Macro F0.5 | 0.6945 | 0.3952 |
| Definite-FP families | 2/66 | 3/25 |

OOF success is not confirmation.

## Text-only comparator (analysis only)

After the v3 status was frozen at REJECT, the deterministic text-only
`score_acts` function was run on the same authored confirmation bodies.
That comparator:

- was analysis-only,
- was not used to tune embeddings,
- is not necessarily equivalent to the complete production pipeline
  (no headers, identity, or thread context).

On this small confirmation sample it recovered REQUEST materially better
than the frozen probe. That is a scoped observation about these 25
authored texts, not a universal benchmark-superiority claim.

## Product / engineering decision

**KEEP** the current deterministic production communicative-act detector.

**DO NOT INTEGRATE** the v1, v2, or v3 embedding candidates.

**PRESERVE** the embedding experiments as evidence and reproducible
research artefacts. Failed screens, confirmation failures, FP-family
reports, and the OOF/confirmation gap stay in the record.

Future embedding work is justified only if the problem conditions change,
for example a materially larger real labelled email corpus, a newly
defined product need, supervised representation learning, or a different
semantic task where retrieval or similarity is the right primitive.

No v4 is proposed here.

## What the family does not claim

- “Embeddings do not work” is not a supported conclusion.
- Synthetic FR/NL diagnostics are not multilingual accuracy.
- Qwen representation geometry is not production classification quality.
- A small-data linear probe that looks precise in OOF is not validated
  for production.

## Overall conclusion

1. Embedding representations encode useful semantic information.
2. Qwen was materially stronger than E5 in representation diagnostics.
3. Prototype similarity was not a sufficiently reliable classifier.
4. A small-data linear probe substantially improved development behaviour.
5. That improvement did not generalize reliably to the sealed confirmation.
6. Embedding integration is therefore not justified for the current
   production act detector.
