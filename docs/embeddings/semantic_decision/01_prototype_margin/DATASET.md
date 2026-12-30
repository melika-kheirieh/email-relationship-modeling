# Embedding experiment data roles — `embedding-v1`

Canonical Track A report: [`EXPERIMENT.md`](EXPERIMENT.md)
(COMPLETE — REJECT for integration; representation-level conclusion
INCONCLUSIVE). This file is the A2 data-role diary. The lockbox remains
regression-only and is not a fresh embedding-v1 holdout.

Block A2 of the Email Semantics Embedding Roadmap v1. This document records the
data roles, the label conventions used to author them, the leakage rules that
keep them separable, and the limitations that bound what any later result may
claim. It describes the A2 snapshot; later blocks may add experiment code while
leaving the frozen data roles intact.

A2 is experimental design and labelling only. **At the A2 snapshot, no embedding
model, dependency or prediction existed yet**, and no model had been run against
any of these roles. Every expected label here was authored before any semantic
prediction was generated.

| Field | Value |
|---|---|
| Experiment ID | `embedding-v1` |
| Block | A2 — data roles and a new evaluation set |
| Baseline commit | `63d8f3766d8d5616924fd6830c5eff87b0dc4dd6` |
| Branch | `experiment/embedding-v1` |
| Created | 2026-08-31 |
| Label authority | `docs/TONE_RUBRIC.md` (not redistributed; see [`CONTRACTS.md`](../../../CONTRACTS.md)) |
| Baseline record | [`docs/embedding/v1/BASELINE.md`](BASELINE.md) |

## 1. Data roles

The unit of separation is the **scenario family**, not the individual text. A
family is one scenario root together with all of its translations, paraphrases
and contrast variants. A family belongs to exactly one role.

| Role | File | May influence | Must never influence |
|---|---|---|---|
| Prototype / fit | `experiments/embedding/v1/data/prototype.jsonl` | Semantic reference examples in A4; training groups if a frozen-embedding logistic head replaces prototypes | Any reported evaluation number. These rows are never scored as independent examples. |
| Development | `experiments/embedding/v1/data/development.jsonl` | Threshold and margin selection, error analysis, prototype refinement, the design of at most one hybrid policy | Any claim of generalisation. Development results are reported as development results. |
| Final diagnostic | `experiments/embeddings/semantic_decision/01_prototype_margin/data/final_diagnostic.jsonl` | Nothing until A5, and then exactly one run per frozen arm | Prototype selection, threshold selection, hybrid design, or any A3/A4 decision. It is frozen and must not be edited. |

Public calibration, existing regressions, the previously sealed lockbox and this
new diagnostic are four separate reports. They are never averaged into one
headline number.

### Why family separation rather than text separation

An English prototype and its French translation express the same scenario. If
one sat in the fit role and the other in the final set, a similarity-based
challenger could match the test item to its own reference example and the result
would measure retrieval of a memorised template rather than act recognition. The
same argument applies to close paraphrases and to contrast variants, which share
almost all of their wording with their positive partner.

The project already reached the same conclusion independently: the public
calibration diagnostic in `analysis/tone_public/summary.json` recommends keeping
both thread and authored-text fingerprint groups intact when building any
validation split, having found 80 labelled messages spanning only 75 unique
authored fingerprints and 62 threads, with one duplicate group of size 4.

Act overlap across roles is not leakage and is unavoidable: all seven acts must
appear in the fit, development and final roles. What must not repeat is the
**scenario root**. The three FYI families illustrate the intended distinction —
a facility closure in the prototype role, a regulatory filing-window shift in
development, and a team relocation plus a matter-numbering change in the final
set. Four different situations, one shared act.

### Enforced invariants

`experiments/embedding/v1/validate_data.py` and
`tests/embeddings/semantic_decision/test_prototype_margin_data.py` both enforce, independently of each
other:

- example identifiers unique across all three roles;
- no example in more than one role;
- no scenario family crossing roles;
- no scenario family shared between the final set and the fit or development roles;
- no identical text reused across roles;
- every translation pointing at a parent inside its own family;
- act labels drawn only from the seven-act vocabulary, languages only from `en`/`fr`/`nl`;
- expected and forbidden act sets disjoint;
- abstention rows carrying no expected act;
- every final-diagnostic row carrying a written verdict, act list, rationale and rubric reference;
- all seven acts present in the experiment data and in the final set;
- every family registered in `scenario_families.json` with a matching role;
- at least two independent final families for each recall-gap act;
- `final_diagnostic.jsonl` matching its recorded freeze hash;
- no embedding package present in the production `requirements.txt`.

## 2. Existing evaluation assets and their assigned roles

Everything below already existed at the baseline commit. `scenario_families.json`
carries the machine-readable version of this table.

| Asset | Role | Reusable as fit? | Reusable as development? | Admissible as fresh final? |
|---|---|:--:|:--:|:--:|
| `data/reference/public_tone_labels.jsonl` (80 rows) | Public calibration guard | no | no | no |
| `data/reference/public_party_pairs.jsonl` (82 rows) | Public calibration, identity — outside Track A | no | no | no |
| `analysis/tone_public/` (git-ignored, stale) | Public-calibration error analysis | no | no | no |
| `experiments/llm_shadow/dev_cases.jsonl` (21 rows) | Development, reserved by reference | no | yes | no |
| `tests/production/test_tone.py` (41 test functions) | Regression-only | no | yes | no |
| `tests/production/test_prediction_evidence.py` (21) | Regression-only, evidence contracts | no | no | no |
| `tests/test_adversarial_lockbox.py` (9) + 2 EML | Regression-only, previously sealed | no | no | no |
| `tests/production/test_cross_layer_attacks.py` (3) | Regression-only, identity/threading/scope | no | no | no |
| `experiments/fr_nl_external/` | Historical diagnostic, not replayable | no | no | no |
| `data/input/` (402 EML + ledger) | Official input, immutable | no | no | no |

### Notes on the sensitive cases

**Public calibration must stay a guard.** The 80 tone rows are the only human
gold labels over the official corpus, which makes them tempting as fit material.
They are excluded from fit and development entirely. Fitting prototypes or
thresholds on them and then reporting performance on them would be exactly the
failure the roadmap prohibits. Their **label conventions** were consulted during
A2 to keep new labels consistent with project gold practice, and that
consultation is disclosed in §3; no row was copied into any experiment role.

**`analysis/tone_public/` is stale.** It records acts macro-F1 0.9329 and REQUEST
F1 0.9545. The current values are 0.9362 and 0.9778. The gap corresponds to the
REQUEST hardening documented in
[`docs/EXTERNAL_FR_NL_DIAGNOSTIC.md`](../../../EXTERNAL_FR_NL_DIAGNOSTIC.md); the
directory is git-ignored and was never regenerated afterwards. It is usable as
qualitative error-analysis context and must not be cited as the current
baseline.

**The lockbox is regression-only, and it was inspected.** The seal at
`tests/fixtures/adversarial/LOCKBOX_SHA256.txt` verifies OK and is unmodified.
Two things must be recorded honestly:

1. The roadmap assumed the lockbox had already been opened. The repository record
   contradicts that: `docs/EXPERIMENTS.md` states three separate times that the
   lockbox remained unopened, and the module still skips unless
   `EMAIL_PIPELINE_RUN_LOCKBOX=1`. The roadmap's premise was wrong.
2. The A2 asset inspection read the test module source in full. The two EML
   fixtures were deliberately left unread, no production function was run
   against any of it, and no prediction was inspected. Because the module's nine
   logical assertions have now been seen by the experiment author, the lockbox
   **must not be described as a fresh holdout for `embedding-v1`** under any
   circumstances. It remains valid regression protection.

**The external FR/NL diagnostic cannot be promoted to gold.** Its own README and
`docs/EXTERNAL_FR_NL_DIAGNOSTIC.md` state that the selected rows were not
retained, so it is not offline-replayable. External MASSIVE intent tags and
EuroChef+ urgency tags are not labels under this rubric.

**`experiments/llm_shadow/dev_cases.jsonl` is reserved by reference, not
copied.** Its README records that it was authored from the rubric and
development concepts rather than from public reference labels, which makes it
legitimate development material. It is registered in `scenario_families.json`
with role `development_reserved` and left in place, so there is a single source
of truth and no risk of two copies drifting apart. Its texts also appear as
assertions in `tests/production/test_tone.py`, so they are rule-encoded and inadmissible as
fresh evaluation material.

## 3. Label conventions

`docs/TONE_RUBRIC.md` is authoritative. Two act boundaries in it are genuinely
underdetermined for the cases A2 needed, so the convention actually applied is
recorded here rather than left implicit. Both were settled by reading the
project's own gold act labels together with their authored text — label
conventions only, no predictions, no rows copied.

**FYI.** The rubric says "information is conveyed with no ask", which read
literally would make any factual sentence an FYI. Gold practice is narrower:
every gold FYI row is the sender **deliberately notifying** the recipient of a
change, a status or an absence, while gold rows that merely state a position on
the matter — a clause standing as drafted, a provision remaining outstanding —
carry an empty act list. The convention applied is therefore: FYI requires a
notification of change or status, not any statement of fact or position. An
explicit information marker is not required, which is why the final-diagnostic
FYI families deliberately carry none.

**APOLOGY.** The rubric explicitly includes the non-apology form "we regret that
you feel", and gold confirms it: a French row acknowledging the recipient's
dissatisfaction while disputing the facts is labelled APOLOGY. Courtesy
softeners about the act of writing are excluded, which the project already
asserts in `tests/production/test_tone.py`. Sympathy for a misfortune caused by neither
party is neither fault, nor regret in the sender's conduct, nor acknowledgement
of dissatisfaction with the sender, so it falls outside APOLOGY. That last step
is the most subjective judgement in this dataset and every row that depends on
it is marked `label_confidence: "medium"`.

**SOCIAL.** Gold SOCIAL rows all carry congratulation, invitation or personal
news. Work-directed gratitude alone appears in gold with an empty act list, so
appreciation is treated as warmth rather than SOCIAL.

### Record schema

Every row in all three manifests carries:

`example_id`, `scenario_family_id`, `data_role`, `language`, `is_translation_of`,
`translation_reviewed`, `synthetic`, `text`, `expected_verdict`,
`expected_acts`, `forbidden_acts`, `expected_tone`, `act_polarity`,
`multi_label`, `label_confidence`, `label_rationale`, `provenance`.

Two optional fields appear where needed: `raw_body`, carrying quoted history so
that the authored-region boundary is exercised rather than assumed, and
`evaluation_note`, recording how a row must and must not be interpreted.

Three schema decisions are worth stating:

- **`expected_tone` is null everywhere, deliberately.** Tone is a control in
  Track A, not a target. Authoring 122 unreviewed five-axis tone vectors would
  manufacture false precision and invite exactly the confusion the roadmap warns
  against, namely treating unchanged tone MAE as evidence that embeddings model
  tone. The validator enforces the null. Any future tone work needs a separate,
  reviewed labelling pass.
- **`forbidden_acts` is a precision guard, not the complement of
  `expected_acts`.** Where an additional act is genuinely arguable it appears in
  neither list, and the rationale says so. Those rows must not be used to score
  that act. This matters because the baseline holds act precision 1.0000 and a
  sloppy negative would understate a real regression.
- **`label_confidence` is `high` or `medium` only.** A label that could not be
  justified against the rubric was reworded until it could, not recorded as low
  confidence.

### Near-negative design

The baseline reaches precision 1.0000 on all seven acts, so the only way a
semantic challenger can look better while being worse is to buy recall with
false positives. Near-negatives are therefore the load-bearing part of this
dataset, not a garnish. Each targets one specific temptation:

| Family | Temptation guarded against |
|---|---|
| `PF03` offer of assistance | "let me know if you need anything" read as a request |
| `PF05` standing approval requirement | mentioning approval read as granting it |
| `PF11` courtesy softener | politeness read as apology |
| `PF12` third-party dissatisfaction | someone else's complaint read as the sender's |
| `PF13` first follow-up | an ordinary chase read as escalation |
| `PF14` work gratitude | appreciation read as social content |
| `DV06` release from a deadline | relief from time pressure read as pressure |
| `FD05` sympathy | misfortune read as admitted fault |
| `FD14` third-party criticism | criticism of a third party read as sender complaint |
| `FD15` withdrawn request | topical similarity read as recipient-directed intent |

`FD15` is the sharpest of these. It names a request only to withdraw it and then
states that nothing is needed, so a representation that scores topical
similarity rather than intent should fail it while a rule matching on negation
should pass.

### Avoiding rule-encoded wording

The final diagnostic deliberately avoids the surface forms already asserted in
`tests/production/test_tone.py`, `experiments/llm_shadow/dev_cases.jsonl` and the lockbox
module — no-rush phrasings, numbered chase counts, the `unacceptable` family of
adjectives, explicit information markers, apology performatives, sign-off
performatives and the canonical polite-request modals. The point of the set is
to test new phrasing, not to re-assert cues the rules already hold.
`validate_data.py` carries a warning-level tripwire against reintroducing those
surfaces; it currently reports none. The tripwire catches accidental cloning and
is not a proof of novelty.

## 4. Support report

Validate with `python3 experiments/embeddings/semantic_decision/01_prototype_margin/validate_data.py` (no model or scoring).
Validator status is PASS with 0 findings and 0 warnings.

### By role

| | Prototype | Development | Final diagnostic |
|---|---:|---:|---:|
| Examples | 41 | 24 | 57 |
| Independent scenario families | 14 | 8 | 19 |
| English / French / Dutch examples | 14 / 13 / 14 | 8 / 8 / 8 | 19 / 19 / 19 |
| Verdict `SCORED` | 41 | 24 | 51 |
| Verdict `INSUFFICIENT_EVIDENCE` | 0 | 0 | 6 |
| Positive / near-negative / control | 23 / 18 / 0 | 21 / 3 / 0 | 36 / 9 / 12 |
| Multi-label examples | 0 | 3 | 3 |
| Examples with no expected act | 15 | 3 | 21 |
| Label confidence high / medium | 32 / 9 | 12 / 12 | 42 / 15 |
| Synthetic / non-synthetic | 41 / 0 | 24 / 0 | 57 / 0 |
| Translation rows | 27 | 16 | 38 |
| Reviewed translation rows | 0 | 0 | 0 |

Totals across all roles: 122 examples, 41 independent scenario families.

### Positive act support, in examples and in independent families

Family counts are the honest denominator. The three language variants of a
family are translations of one scenario root and are not independent evidence.

| Act | Prototype ex / fam | Development ex / fam | Final ex / fam | Baseline public recall |
|---|---:|---:|---:|---:|
| REQUEST | 8 / 3 | 6 / 2 | 9 / 3 | 0.9565 |
| APPROVAL | 3 / 1 | 3 / 1 | 3 / 1 | 1.0000 |
| FYI | 3 / 1 | 3 / 1 | 6 / 2 | 0.7778 |
| APOLOGY | 3 / 1 | 3 / 1 | 6 / 2 | 0.8571 |
| COMPLAINT | 3 / 1 | 3 / 1 | 6 / 2 | 0.8000 |
| ESCALATION | 3 / 1 | 3 / 1 | 6 / 2 | 0.8000 |
| SOCIAL | 3 / 1 | 3 / 1 | 3 / 1 | 1.0000 |

Negative support, counted as rows that forbid an act, in the final diagnostic:
REQUEST 24, ESCALATION 18, APOLOGY 12, COMPLAINT 12, FYI 9, SOCIAL 6,
APPROVAL 6.

### Sparse support, flagged explicitly

The validator reports these and they are disclosure, not failure:

- **Prototype and development hold one independent family per act** except
  REQUEST. Threshold selection in A4 may therefore fit an act-specific threshold
  to a single scenario, which is a real overfitting risk. Prefer the shared
  margin threshold the roadmap recommends and treat per-act thresholds as
  unsupported.
- **The final diagnostic holds two independent families for FYI, APOLOGY,
  COMPLAINT and ESCALATION, and three for REQUEST.** These are precisely the
  acts with baseline recall below 1.0, so the A6 rule requiring improvement on at
  least two independent new scenario families is satisfiable for every act that
  is actually a target.
- **APPROVAL and SOCIAL rest on one final family each.** Both already sit at
  baseline recall 1.0000 and are not improvement targets. No per-act conclusion
  may be drawn for either from this set.
- **The 6 French public calibration rows and the 3 public SOCIAL positives
  remain far too few for any generalisation claim**, and nothing in this dataset
  changes that. The new French rows are unreviewed synthetic renderings and do
  not repair it.

## 5. Final diagnostic freeze

| Field | Value |
|---|---|
| File | `experiments/embeddings/semantic_decision/01_prototype_margin/data/final_diagnostic.jsonl` |
| SHA-256 | `413d134fa0770f37b39c4b0d14bb6521edb468831b3fc518a52991d1de22b7ae` |
| Seal record | `experiments/embeddings/semantic_decision/01_prototype_margin/data/FINAL_DIAGNOSTIC_SHA256.txt` |
| Frozen | 2026-08-31, before any embedding code existed |
| Verify | `shasum -a 256 -c experiments/embeddings/semantic_decision/01_prototype_margin/data/FINAL_DIAGNOSTIC_SHA256.txt` |

Once frozen, A3 and A4 must not modify this file, run predictions against it, or
inspect model agreement on it. `tests/embeddings/semantic_decision/test_prototype_margin_data.py` fails if
the content drifts from the recorded hash, so accidental edits surface in the
ordinary test run rather than at reporting time.

If the set genuinely has to change, that starts a new development iteration and
the confirmation evidence must be rebuilt with new groups. It is not patched in
place.

## 6. Limitations

These bound what any A5 or A6 statement may claim.

**Small family count.** Nineteen final families, of which two to three carry each
target act. Family-level results will be coarse. A difference of one family is
not a significant result, and no significance claim should be attached to it. A
family-level bootstrap, if time permits, is descriptive only.

**Multilingual examples are unreviewed synthetic translations.** All 57 final
rows are synthetic and 38 are translations; **zero** have been reviewed by a
competent French or Dutch speaker. `translation_reviewed` is `false` on every one
of them and the validator surfaces the count. These rows can show whether a
representation behaves *consistently* across languages, which is genuinely
useful. They cannot support any claim about real-world French or Dutch accuracy.
Consistent-but-wrong is not success. This is the single largest weakness in A2
and independent language review is the highest-value item for B1.

**Sparse per-act support.** See §4. APPROVAL and SOCIAL cannot yield per-act
conclusions. Per-language per-act cells are smaller still and mostly contain one
family; report denominators everywhere and avoid per-language per-act tables that
imply more evidence than exists.

**Subjectivity at some act boundaries.** Fifteen of 57 final rows are
`label_confidence: "medium"`. The sympathy-versus-apology boundary (`FD05`), the
indirect-request boundary (`FD02`), and whether escalation rows also carry
COMPLAINT (`FD07`, `FD19`) are the specific soft spots. A disagreement
concentrated on these rows is evidence about label validity, not necessarily
about the model, and should be reported that way.

**Body-only proxies.** The automated-message control (`FD11`) is text-only, while
production abstention for automated mail is driven by sender and header
classification. It tests that a semantic arm does not manufacture acts from
automated boilerplate; it does not test the automated-detection path. The
quoted-history family (`FD12`) supplies `raw_body` so the authored-region
boundary is exercised through the existing extraction rather than assumed.

**Single author, no independent annotation.** All 122 rows were authored and
labelled by one party against the rubric, with no second annotator and no
inter-annotator agreement measurement. Rationales are recorded per row so a
reviewer can disagree with a specific label, which is the mitigation available
within this budget, not a substitute for independent review.

**No holdout is fresh in the strongest sense.** The final diagnostic is new and
was frozen before any model existed, which is the meaningful protection. But its
author knows the baseline's failure profile from A1, having seen that all act
precision is 1.0 and that recall gaps sit in FYI, COMPLAINT, ESCALATION and
APOLOGY. That knowledge shaped which acts received a second family. This is
disclosed as design bias toward the target acts; it is not derived from any model
prediction, and no example was constructed from an observed model failure.

## 7. Confirmation of unchanged production behaviour

- No file under `submission/src/` or `tools/` was modified.
- No file under `data/` was modified. Public reference labels and official input are untouched.
- No tone or identity rule was tuned; no cue was added or removed.
- No synthetic experiment example was written into `data/input/` or `data/reference/`.
- `requirements.txt` still contains only `pytest==9.1.1`; a test asserts that no embedding package has appeared there.
- No embedding code, model, cache or prediction exists. No model has been run against any role.
- The lockbox seal is unmodified and verifies OK.
- New files only: this document, the `experiments/embedding_shadow/` directory, and `tests/test_embedding_experiment_data.py` (now `docs/embedding/v1/DATASET.md`, `experiments/embedding/v1/`, and `tests/embeddings/semantic_decision/test_prototype_margin_data.py`).

The added test module increases the suite from 178 passed to 196 passed, with the
same single intentional lockbox skip. All eight semantic output artifacts remain
byte-identical to the baseline commit.
