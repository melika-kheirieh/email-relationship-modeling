# Embedding semantic challenger — A4

Canonical Track A report: [`EXPERIMENT.md`](EXPERIMENT.md)
(COMPLETE — REJECT for integration; representation-level conclusion
INCONCLUSIVE). This file is the A4 development diary. The margin is a
ranking score, not a probability.

This document records the prototype-based multi-label semantic challenger built
in Block A4 of `embedding-v1`. It is an experiment-only arm. Predictions stay
under `experiments/embedding/v1/runs/development/`. The production pipeline
and the frozen final diagnostic were not used to fit, threshold, encode or
score.

A4 is allowed to conclude that the challenger is weak. That is the conclusion
supported by development data.

| Field | Value |
|---|---|
| Experiment ID | `embedding-v1` |
| Block | A4 — one multi-label semantic challenger |
| Representation | Frozen A3 `intfloat/multilingual-e5-small` @ `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Method | Prototype family centroids + cosine margin |
| Fit material | A2 prototype role only (41 examples / 14 families) |
| Threshold material | A2 development role only (24 examples / 8 families) |
| Selected shared threshold | `0.04` |
| Score meaning | Ranking margin, **not** a probability |

## 1. Scoring formula

Seven independent decisions. There is no argmax and no mutually exclusive
classifier. The same message may receive several acts, or none.

For each act \(a\):

1. Group prototype examples by `scenario_family_id`.
2. A family is a **positive** reference if the act is in `expected_acts`.
3. A family is a **negative** reference if the act is in `forbidden_acts`.
4. The family centroid is the mean of member embeddings, then L2-normalised.
   Translations therefore count once per family, not three times.
5. \(\mathrm{pos\_sim}(x,a)\) = mean cosine of \(x\) to the positive centroids.
6. \(\mathrm{neg\_sim}(x,a)\) = mean cosine of \(x\) to the negative centroids,
   or missing if the act has no negative family.
7. \(\mathrm{score}(x,a) = \mathrm{pos\_sim} - \mathrm{neg\_sim}\) when both
   sides exist.
8. If negatives are missing, \(\mathrm{score}(x,a) = \mathrm{pos\_sim}\). This
   is a different scale and is **not** repaired with a fitted constant.
9. If positives are missing, the act is ineligible and is never predicted.
10. Predict \(a\) iff the example is supported and
    \(\mathrm{score}(x,a) \ge t\), with one shared threshold \(t\).

Below-threshold empty output is “no semantic act predicted”. It is not the
production `INSUFFICIENT_EVIDENCE` verdict. Development has no genuine
insufficiency rows; that label was not forced onto any example.

## 2. Prototype support

Family counts are the independent evidence. Raw example counts are translations
of those families.

| Act | Positive families | Positive examples | Negative families | Negative examples | Languages (pos / neg families) | Flags |
|---|---:|---:|---:|---:|---|---|
| REQUEST | 3 | 8 | 3 | 9 | en,fr,nl / en,fr,nl | none |
| ESCALATION | 1 | 3 | 3 | 9 | en,fr,nl / en,fr,nl | positive rests on one family |
| APOLOGY | 1 | 3 | 1 | 3 | en,fr,nl / en,fr,nl | both sides rest on one family |
| APPROVAL | 1 | 3 | 1 | 3 | en,fr,nl / en,fr,nl | both sides rest on one family |
| COMPLAINT | 1 | 3 | 1 | 3 | en,fr,nl / en,fr,nl | both sides rest on one family |
| FYI | 1 | 3 | **0** | **0** | en,fr,nl / — | missing negative support |
| SOCIAL | 1 | 3 | 1 | 3 | en,fr,nl / en,fr,nl | both sides rest on one family |

REQUEST is the only act with more than one independent positive family. PF02
has English and Dutch only (no French). FYI has no near-negative prototype, so
its score is raw positive cosine (~0.81–0.90 on development) while every other
act uses a near-zero margin. That scale mismatch is disclosed, not patched with
a per-act knob.

Prototype-bank fingerprint:
`9cdd09f5a24193791a765365a63d77939245fdcba5b05e6e5d713ab48fc3e8d1`.

## 3. Threshold search

The candidate grid was frozen before inspecting development errors and was not
expanded afterwards:

```
(-0.05, -0.02, 0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)
```

Selection rule, also frozen:

1. Prefer candidates with zero definite false positives (forbidden-act fires).
2. Else prefer macro-precision ≥ 0.90.
3. Among remaining candidates, maximise macro-F1, then recall, then minimise
   unscored extra predictions.
4. Break remaining ties toward the higher threshold.

Development contract metrics on the grid:

| Threshold | Macro-P | Macro-R | Macro-F1 | TP | FP | FN | Family FP | Unscored extra |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.05 | 0.7679 | 1.0000 | 0.8398 | 24 | 14 | 0 | 4 | 129 |
| -0.02 | 0.7857 | 0.9524 | 0.8286 | 23 | 12 | 1 | 3 | 107 |
| 0.00 | 0.8316 | 0.7143 | 0.7056 | 17 | 7 | 7 | 3 | 67 |
| 0.02 | 0.3714 | 0.3333 | 0.3214 | 8 | 2 | 16 | 1 | 35 |
| **0.04** | **0.2857** | **0.1905** | **0.2143** | **4** | **0** | **20** | **0** | **22** |
| 0.06 … 0.20 | 0.1429 | 0.1429 | 0.1429 | 3 | 0 | 21 | 0 | 21 |

**Selected: \(t = 0.04\)**, under rule `zero_definite_fp_then_max_macro_f1`.

The high-F1 rows on the left of the table buy recall by firing forbidden
REQUEST, ESCALATION and APPROVAL labels. That is incompatible with the public
baseline’s precision-1.0000 advantage, so they were rejected. The selected row
is contract-defensible (zero forbidden fires) and still a weak challenger:
almost all of its remaining positive mass is FYI overfire that the A2 contract
cannot count as FP because development has no forbidden FYI pairs.

## 4. Development results at \(t = 0.04\)

24 examples, 8 families, all `SCORED`. Metrics use expected/forbidden pairs
only. Unscored extras are reported separately.

| Metric | Semantic challenger | Deterministic `score_acts` on the same `text` |
|---|---:|---:|
| Macro precision | 0.2857 | 0.0000 |
| Macro recall | 0.1905 | 0.0000 |
| Macro F1 | 0.2143 | 0.0000 |
| Total TP / FP / FN | 4 / 0 / 20 | 0 / 0 / 24 |
| Scored multi-label exact match | 0.2917 | 0.1250 |
| Label-set exact match | 0.1250 | 0.1250 |
| Mean predicted labels | 1.0833 | 0.0000 |
| Unscored extras | 22 | 0 |

Per-act, semantic challenger:

| Act | TP | FP | FN | Support | Unscored extra | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| REQUEST | 0 | 0 | 6 | 6 | 0 | 0.0000 | 0.0000 | 0.0000 |
| ESCALATION | 0 | 0 | 3 | 3 | 0 | 0.0000 | 0.0000 | 0.0000 |
| APOLOGY | 0 | 0 | 3 | 3 | 0 | 0.0000 | 0.0000 | 0.0000 |
| APPROVAL | 1 | 0 | 2 | 3 | 0 | 1.0000 | 0.3333 | 0.5000 |
| COMPLAINT | 0 | 0 | 3 | 3 | 1 | 0.0000 | 0.0000 | 0.0000 |
| FYI | 3 | 0 | 0 | 3 | 21 | 1.0000 | 1.0000 | 1.0000 |
| SOCIAL | 0 | 0 | 3 | 3 | 0 | 0.0000 | 0.0000 | 0.0000 |

FYI F1 1.0000 is not evidence of a good FYI detector. The act has no
development negatives, and the model predicted FYI on 24/24 development rows.
The three gold FYI rows are true positives; the other 21 are unscored extras.

Family-level misses: DV01 REQUEST, DV02 APPROVAL (FR/NL), DV03 COMPLAINT, DV04
ESCALATION, DV05 APOLOGY+REQUEST, DV08 SOCIAL.

## 5. Baseline comparison

Adapter: unmodified `submission.src.tone.score_acts` on the A2 `text` field.

Disclosure: these examples are body-only authored snippets. Headers, thread
chase-count and audience are absent, so production escalation cues that depend
on that context cannot fire. Alignment is body-text act scoring, not full
production-message equivalence.

On this development slice the baseline predicted **no acts at all**. That is
expected: A2 deliberately avoided rule-encoded surfaces. It is a development
comparison only. It is **not** a claim that the public-calibration baseline is
weak; that baseline still has acts macro-F1 0.9362 and precision 1.0000 for
every act.

Relative to this slice, the semantic arm recovered English conditional APPROVAL
and the no-marker FYI family, at the cost of labelling almost every other
message FYI.

## 6. Score distributions

Margins for acts with negatives sit in a narrow band around zero. Positive and
negative development examples overlap.

| Act | Gold-positive mean | Gold-negative mean | All-row range |
|---|---:|---:|---|
| REQUEST | 0.0105 | -0.0007 | [-0.020, 0.026] |
| ESCALATION | 0.0092 | -0.0240 | [-0.067, 0.023] |
| APOLOGY | 0.0073 | n/a | [-0.043, 0.013] |
| APPROVAL | 0.0384 | 0.0225 | [-0.041, 0.050] |
| COMPLAINT | **-0.0120** | n/a | [-0.021, 0.048] |
| FYI | 0.8850 | n/a | [0.810, 0.896] |
| SOCIAL | 0.0006 | n/a | [-0.026, 0.024] |

COMPLAINT is inverted: gold complaints scored *lower* than unscored rows. The
embedding is matching topic/service language, not recipient-directed complaint
intent. FYI is a different numeric regime because it has no negative centroid.

## 7. Representative successes and failures

English rows only; translations are in §8.

**Successes at \(t = 0.04\)**

- `dev_dv07_en` — FYI filing-window notice, no explicit information marker.
  Predicted `[FYI]`. This is the one clean semantic win, and it is inseparable
  from global FYI overfire.
- `dev_dv02_en` — conditional APPROVAL recovered, with an extra FYI.

**Strongest regressions**

- Indirect REQUEST (`dev_dv01_en`) predicted `[FYI]`.
- Multi-act APOLOGY+REQUEST (`dev_dv05_en`) predicted `[FYI]`.
- Complaint without escalation (`dev_dv03_en`) predicted `[FYI]` and missed
  COMPLAINT.
- Escalation referral threat (`dev_dv04_en`) predicted `[FYI]`.
- Social personal news (`dev_dv08_en`) predicted `[FYI]` and missed SOCIAL.

**Near-negative behaviour**

- DV07 / DV08: REQUEST did not fire on status language or personal news at
  \(t = 0.04\). That is a genuine near-negative pass for REQUEST.
- DV03: ESCALATION did not fire on an ordinary complaint. Pass.
- DV06: ESCALATION did not fire on a release-from-deadline. Pass for the
  forbidden label. English still predicted COMPLAINT, which is an unscored
  extra (status/release mistaken for complaint).
- At the rejected threshold 0.02, APPROVAL fires on DV08 (personal news
  mistaken for approval). That is why 0.04 was preferred.

The intended failure patterns — sympathy as APOLOGY, mention of a request as
REQUEST, third-party criticism as COMPLAINT — are mostly reserved to the final
diagnostic and were **not** inspected there.

## 8. Multilingual consistency

Descriptive only. French and Dutch rows are unreviewed synthetic translations
and must not be cited as real-world FR/NL accuracy.

6/8 families produced identical predicted label sets across en/fr/nl. The two
disagreements are both English extras that FR/NL did not share:

- DV02: English predicted APPROVAL+FYI; French and Dutch predicted FYI only.
- DV06: English predicted COMPLAINT+FYI; French and Dutch predicted FYI only.

So the only non-FYI recovery (English APPROVAL) is not language-stable even on
synthetic translations.

## 9. Hybrid observations — not implemented

A4 does not implement a hybrid. Development disagreement with the empty
baseline is almost entirely “semantic predicted FYI, baseline predicted
nothing”. That is not a usable routing pattern: the semantic FYI arm fires on
every development row.

There is no development evidence that the semantic arm recovers indirect
REQUEST, apology paraphrases, or complaint/escalation distinctions at a
precision-preserving threshold. A5 should not be started automatically, and
this development record is **not** enough to justify one hybrid policy.

## 10. Reproducibility

| Item | Value |
|---|---|
| Model / revision | `intfloat/multilingual-e5-small` / `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Prefix / pooling / norm | `query: ` / mean / L2 |
| Dim / max length / device | 384 / 512 / CPU |
| Prototype SHA-256 | `e0bed4261124319a59ef3554d3e9a65bf0fe404e3ca12f45485c7db25c4a8c8e` |
| Development SHA-256 | `ab2213fb45ebecd734112d016a356254f9335a8e6cb328d409630116a1d003c4` |
| Prototype-bank fingerprint | `9cdd09f5a24193791a765365a63d77939245fdcba5b05e6e5d713ab48fc3e8d1` |
| `semantic_challenger.py` | `c3f1a1238c6007d928dca974d6a7aec7d788b4d1e4ee0ba6dbf7543271291774` |
| `run_challenger.py` | `bd0e338fde7b2708f465c993f78d6d4e15dae046eddc2dea35d60881e3175b99` |
| `score_challenger.py` | `2fb21d6a4b8082d06274ba9e657b8e418b3f4142be7d88b4ea86dc5d4f2ba8ee` |
| Encoded rows | 65/65 prototype+development, 0 unsupported |
| Confirmation set encoded | no |
| Public calibration used | no |

Current development-only commands (optional model environment):

```sh
python3 experiments/embeddings/semantic_decision/01_prototype_margin/run_challenger.py \
  --output-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/development
python3 experiments/embeddings/semantic_decision/01_prototype_margin/score_challenger.py \
  --run-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/development
```

## 11. What A4 does not do

- No hybrid policy.
- No trained neural head.
- No per-act or per-language thresholds.
- No public-calibration fitting.
- No encoding, inspection, prediction or scoring of the final diagnostic.
- No change to `submission/src/` or `requirements.txt`.
- No write into `submission/output/`.
