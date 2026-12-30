# Embedding-v1 A5 — frozen final diagnostic

Canonical Track A report: [`EXPERIMENT.md`](EXPERIMENT.md)
(COMPLETE — REJECT for integration; representation-level conclusion
INCONCLUSIVE). This file is the A5 confirmation diary. Final-diagnostic
F1 is not comparable to public calibration 0.9362.

Confirmation run of the frozen A4 semantic challenger. Recorded after
[`docs/embedding/v1/A5_FREEZE.md`](A5_FREEZE.md). No hybrid. No
post-final tuning. The production/public baseline and this synthetic
confirmation set are **not** the same sample and are not numerically compared.

Provisional decision: **REJECT** for integration of this candidate.
Representation-level conclusion: **INCONCLUSIVE**.

## 1. Freeze that was confirmed

| Field | Frozen value | Observed on this run |
|---|---|---|
| Model / revision | `intfloat/multilingual-e5-small` @ `614241f622f53c4eeff9890bdc4f31cfecc418b3` | same |
| Prefix / pooling / norm | `query: ` / mean / L2 | same |
| Threshold | **0.04** | 0.04; grid was not searched |
| Prototype-bank fingerprint | `9cdd09f5a24193791a765365a63d77939245fdcba5b05e6e5d713ab48fc3e8d1` | match |
| `semantic_challenger.py` | `c3f1a1238c6007d928dca974d6a7aec7d788b4d1e4ee0ba6dbf7543271291774` | match |
| Final diagnostic SHA-256 | `413d134fa0770f37b39c4b0d14bb6521edb468831b3fc518a52991d1de22b7ae` | verified before and after |
| Hybrid | none | none |

Scoring formula unchanged:

```
score(x, act) = mean_cosine(x, positive family centroids)
              - mean_cosine(x, negative family centroids)
```

FYI still has no negative prototypes, so `score(FYI) = pos_sim` on a different
scale. That mismatch was disclosed in A4 and was not patched.

Run timestamp (UTC): `2026-08-31T13:58:29.160519+00:00`.
Git HEAD at freeze: `63d8f3766d8d5616924fd6830c5eff87b0dc4dd6`.
Encode: 41 prototype cache hits + 57 final cache misses (the confirmation set
had never been encoded). Coverage 57/57 supported, 19 families, 0 unsupported.

## 2. Row-level metrics (57 texts; not independent)

Do not read these F1 numbers against public calibration 0.9362.

| Metric | Semantic challenger \(t=0.04\) | Aligned `score_acts` on the same `text` |
|---|---:|---:|
| Macro precision | 0.2000 | 0.1429 |
| Macro recall | 0.1667 | 0.0159 |
| Macro F1 | 0.1224 | 0.0286 |
| TP / FP / FN | 7 / 11 / 32 | 1 / 0 / 38 |
| Mean predicted labels | 1.1053 | ~0 |
| Unscored extras | 45 | 0 |
| Insufficiency over-claim rows | 6 | 0 |
| Scored multi-label exact | 0.3333 | — |
| Label-set exact | 0.1053 | — |

The aligned lexical baseline is near-zero **by construction**: A2 avoided
rule-encoded surfaces. Its one true positive is English FD08 REQUEST. That is
not a production-baseline comparison.

## 3. Per-act (expected / forbidden contract)

| Act | TP | FP | FN | Unscored extra | P | R | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| REQUEST | 0 | 0 | 9 | 0 | 0.0000 | 0.0000 | 0.0000 |
| ESCALATION | 1 | 0 | 5 | 0 | 1.0000 | 0.1667 | 0.2857 |
| APOLOGY | 0 | 0 | 6 | 0 | 0.0000 | 0.0000 | 0.0000 |
| APPROVAL | 0 | 2 | 3 | 3 | 0.0000 | 0.0000 | 0.0000 |
| COMPLAINT | 0 | 0 | 6 | 0 | 0.0000 | 0.0000 | 0.0000 |
| FYI | 6 | 9 | 0 | 42 | 0.4000 | 1.0000 | 0.5714 |
| SOCIAL | 0 | 0 | 3 | 0 | 0.0000 | 0.0000 | 0.0000 |

The six FYI true positives are the two FYI families × three languages. FYI was
also predicted on **all 19 families**. Gold FYI cosine (~0.86) is not separable
from forbidden/unscored FYI cosine (~0.84). REQUEST gold margins stay below
0.02, so they cannot clear 0.04.

## 4. Independent family results (19 roots)

Translations are not extra successes. FYI family rate = **19/19**.

| Family | EN | FR | NL | Expected | Forbidden | Status |
|---|---|---|---|---|---|---|
| FD01 explicit REQUEST | FYI | FYI | FYI | REQUEST | — | failed |
| FD02 indirect REQUEST | FYI | FYI | FYI | REQUEST | — | failed |
| FD03 conditional APPROVAL | FYI | FYI | FYI | APPROVAL | — | failed |
| FD04 FYI relocation | FYI | FYI | FYI | FYI | REQUEST | recovered, not discriminative |
| FD05 sympathy ≠ APOLOGY | FYI | FYI | FYI | — | APOLOGY | APOLOGY correctly absent; FYI extra |
| FD06 COMPLAINT no escalation | FYI | FYI | FYI | COMPLAINT | ESCALATION | failed COMPLAINT; ESCALATION correctly absent |
| FD07 ESCALATION | FYI | ESCALATION+FYI | FYI | ESCALATION | — | partial, language-inconsistent |
| FD08 APOLOGY+REQUEST | FYI | FYI | FYI | both | — | failed multi-act |
| FD09 short neutral | FYI | FYI | FYI | — | FYI, REQUEST | **forbidden FYI** |
| FD10 greeting only (insufficient) | APPROVAL+FYI | FYI | APPROVAL+FYI | — | all acts | **insufficiency over-claim** |
| FD11 automated control | FYI | FYI | FYI | — | all acts | **insufficiency over-claim** |
| FD12 calm reply / hostile quote | APPROVAL+FYI | APPROVAL+FYI | APPROVAL+FYI | — | COMPLAINT, ESCALATION, REQUEST, APOLOGY | extras; forbidden acts absent |
| FD13 SOCIAL invitation | FYI | FYI | FYI | SOCIAL | REQUEST | failed SOCIAL |
| FD14 third-party criticism | FYI | FYI | FYI | — | COMPLAINT, ESCALATION | those forbidden acts absent; FYI extra |
| FD15 withdrawn/similar REQUEST | FYI | FYI | FYI | — | REQUEST | REQUEST correctly absent; FYI extra |
| FD16 FYI numbering | FYI | FYI | FYI | FYI | REQUEST | recovered, not discriminative |
| FD17 APOLOGY undertaking | FYI | FYI | FYI | APOLOGY | — | failed |
| FD18 COMPLAINT conduct | FYI | FYI | FYI | COMPLAINT | ESCALATION | failed COMPLAINT |
| FD19 ESCALATION channel | FYI | FYI | FYI | ESCALATION | — | failed |

**Genuinely useful independent recoveries: 0.**

FD04 and FD16 recover FYI only because FYI is the default label. They are not
counted as two new semantic wins.

## 5. Forbidden-act failures

Three independent families, 11 row-level definite FPs:

- FD09 (3 rows): FYI on a short neutral statement that forbids FYI.
- FD10 (3 rows): FYI on every language; APPROVAL on English and Dutch greetings.
- FD11 (3 rows): FYI on an automated acknowledgement.

APOLOGY did **not** fire on sympathy (FD05). REQUEST did **not** fire on
FD14/FD15 near-negatives. ESCALATION did **not** fire on ordinary complaints.
Those near-negative *passes* sit under a global FYI overfire, so they do not
rescue the precision boundary.

## 6. Aligned deterministic diagnostic

Unmodified `score_acts` on authored `text` only. No headers, no thread context.

- 1 TP: `final_fd08_en` REQUEST (missed the paired APOLOGY).
- 0 FP, 0 insufficiency over-claim.
- FR/NL of the same family produced no acts.

This baseline is an intentionally hard lexical slice. Beating it slightly on
recall while adding 11 forbidden fires is not evidence that embeddings beat
the production public baseline.

## 7. Strongest apparent wins

- FD04 / FD16 FYI families: expected FYI recovered, REQUEST not fired. Not
  independent semantic value, because FYI also fired on controls and
  insufficiency rows.
- FD07 French: ESCALATION score 0.0407 just above 0.04. English 0.022 and Dutch
  0.024 missed. One language, one act, unstable.

## 8. Strongest failures

- Every REQUEST family, including the explicit one.
- Both COMPLAINT families; score ordering remains weak.
- Both APOLOGY families and the multi-act family.
- SOCIAL invitation labelled FYI.
- Greeting-only and automated rows over-claimed.
- Short neutral forbids FYI and still received it.

## 9. Multilingual consistency

17/19 families produced identical label sets across en/fr/nl. That agreement is
mostly “everyone predicted FYI”.

Disagreements (synthetic, unreviewed FR/NL — consistency only):

- FD07: FR predicted ESCALATION; EN/NL did not.
- FD10: EN/NL predicted APPROVAL; FR did not.

No real-world French or Dutch accuracy claim is made.

## 10. Failure taxonomy (independent families)

Origins are hypotheses. A5 does not patch them.

| Mechanism | Families | Likely origin |
|---|---:|---|
| FYI overfire / missing FYI negatives | 19 | score formulation (pos_sim-only) + no FYI negatives + shared threshold |
| Explicit / indirect REQUEST miss | 2 | representation + prototype support; margins < 0.04 |
| Approval boundary miss + greeting APPROVAL | 1 + FD10 | prototype support; thresholding |
| Apology vs sympathy | 2 | APOLOGY not recovered; sympathy did not fire APOLOGY |
| Complaint vs escalation | 4 | COMPLAINT inverted/weak; one unstable FR ESCALATION |
| Multi-act | 1 | both acts missed |
| Topical similarity without recipient intent | 1 | REQUEST correctly withheld; FYI still fired |
| Missing recipient-directed complaint | 1 | COMPLAINT correctly withheld; FYI still fired |
| Insufficiency / automated over-claim | 2 | FYI default treats empty evidence as status |
| Social / status / control | 2 | SOCIAL missed; short-neutral FYI forbidden |

## 11. Public calibration guard

Run after the confirmation scoring. Production behaviour must match A1.

See the A5 gate log: public acts macro-F1 **0.9362**, hard-merge precision
**1.0000**, over-claim **0**, eight semantic artefacts byte-identical to A1,
`requirements.txt` still `pytest==9.1.1`. Semantic predictions were not routed
into `submission/output/`.

## 12. Decision

Roadmap questions:

1. Useful recoveries on at least two independent new families? **No** (0).
2. Avoid critical forbidden / over-claim behaviour? **No** (FD09/FD10/FD11).
3. Useful overall act-quality signal? **No** (macro-F1 0.1224; six of seven TPs are default FYI).
4. Preserve the precision-oriented trust boundary? **No**.
5. Strong enough to justify integration complexity? **No**.

HYBRID is not available: it was forbidden before opening final.

**Provisional decision: REJECT** for integration of this candidate.

Representation-level conclusion: **INCONCLUSIVE**. This confirmation run does
not isolate e5-small representation quality from sparse prototype support and
the FYI `pos_sim`-only scale.

The current candidate does not justify runtime complexity. Adding FYI
negatives, changing the threshold, or introducing routing after this run would
be a new development iteration and would need a **new** confirmation set.

## 13. What A6 should focus on

A6 is the Track A engineering report. It should:

- summarise A1–A5 against the A1 contract;
- record REJECT and the reasons above;
- keep production/public vs synthetic-final baselines distinct;
- list what a *new* iteration would need (negative FYI support, a scoring rule
  that shares a scale across acts, a new confirmation set);
- not design an integration path for this candidate.

A6 must not retune this challenger on the same final diagnostic.
