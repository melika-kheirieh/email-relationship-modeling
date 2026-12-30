# embedding-v2 frozen decisions

These decisions are locked **before** post-redesign comparative model
results. Do not prompt-engineer the Qwen instruction. Do not add models.
Do not open a confirmation set in this block.

This file records the original v2 intent, the **2026-08-31 methodological
redesign**, and the **final pre-inference protocol corrections**. It does
not rewrite history to make the first v2 draft look pristine.

Chronology:

initial v2
→ methodological audit
→ REDESIGN REQUIRED
→ redesign
→ final protocol audit
→ MINOR PROTOCOL EDITS
→ corrected pre-inference freeze (`POST_FINAL_PRE_INFERENCE_AUDIT`)
→ Phase A encode / amended Phase B thresholds
→ Phase C first `model_screen` (`OPENED_AND_SCORED_ONCE`; all DROP)

Phase C record: [`PHASE_C.md`](PHASE_C.md). This file is still the
pre-inference decision lock. It does not retune after screen results.

See also [`REDESIGN.md`](REDESIGN.md).

The freeze that existed immediately after redesign is preserved as
`experiments/embedding/v2/freeze_manifest.pre_final_audit.json`
(`SUPERSEDED_BEFORE_INFERENCE`, historical config hash
`476c8350b3178427d6372d39f7f11f5748328501c07f1d9ffbf407ea3a99dbf1`).
It was valid when written. The canonical `freeze_manifest.json` supersedes
it **before any post-redesign inference**.

## History that must stay visible

- v2 was authored **after** the embedding-v1 final diagnostic had been
  opened. Some v2 material is therefore adaptive development, not a
  fresh independent test of the same mechanisms.
- A methodological audit found **mechanism-level reuse** of opened v1-final
  scenarios in v2 prototype families V2P03 / V2P04 / V2P05 (analogues of
  FD09 / FD18 / FD15). **No exact-text copy** of v1-final rows occurred.
- No comparative representation or classifier screens had been run at
  audit time. E5-small and E5-base were encoded only, under pre-redesign
  data/config hashes. Qwen encoding had not completed (empty run
  directory). Redesign therefore happened **before comparative scoring**.
- Those E5 encodes remain on disk as **PRE-REDESIGN** local evidence. They
  are invalid for post-redesign comparison. They must not be deleted.

## Question

Was the embedding-v1 REJECT mainly caused by (1) the chosen representation,
(2) sparse/unbalanced prototype support, (3) the prototype scoring
formulation, or (4) generic embedding similarity being poorly aligned with
communicative intent?

This is a bounded screening experiment, not a leaderboard.

## Demonstrated v1 failures (not hypotheses)

Recorded in `docs/embedding/v1/EXPERIMENT.md`. Not reopened here.

1. FYI had **no negative prototype family**; `score = pos_sim` on a different scale.
2. Shared threshold `0.04` was conservative for REQUEST and trivial for FYI.
3. FYI collapsed on all development rows and all 19 final families.
4. COMPLAINT gold ordering was weak or inverted on development.
5. Six of seven acts had prototype support on one independent positive family.
6. Zero family-level useful recoveries on the v1 final set; control over-claim.
7. Topic/semantic similarity did not reliably encode recipient-directed intent.

## Hypotheses (not isolated by v1)

A stronger or larger model would help. More families would help. A trained
head would help. Synthetic FR/NL translations caused the failure.

v2 tests (1)–(3) under a repaired data/scoring contract. It does **not**
assume a stronger model fixes any demonstrated failure.

## Models

Exactly three frozen candidates, revisions pinned from Hugging Face before
any v2 encode:

| Key | Model | Revision |
|---|---|---|
| `e5_small` | `intfloat/multilingual-e5-small` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| `e5_base` | `intfloat/multilingual-e5-base` | `d128750597153bb5987e10b1c3493a34e5a4502a` |
| `qwen3_06b` | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |

Tokenizer revision equals model revision for each Hugging Face repo.
Do **not** add BGE, Jina, Gemma, or another model in this iteration.

## Formatting

- E5: `query: ` prefix, mean pooling, L2 (model-card classification /
  symmetric-features rule).
- Qwen: frozen Instruct/Query format applied to **every** encoded text
  (prototype, threshold_dev, and model_screen), last-token pooling, left
  padding, L2:

  `Instruct: {instruction}\nQuery:{text}`

Do not change model-specific implementation unless a concrete correctness
bug is identified.

## Frozen Qwen task instruction

> Represent the communicative acts the sender performs toward the recipient in this professional email.

English. Written once. Not revised after seeing errors. Do not
prompt-engineer it.

## Scoring (identical formula for every act and every model)

```
score(x, act) = mean cosine(x, positive family centroids)
              - mean cosine(x, negative family centroids)
```

Family centroids are the L2-normalised mean of member embeddings. Seven
independent multi-label decisions. No argmax.

If any act lacks a positive **or** a negative prototype family, the
comparison is **INCONCLUSIVE**. There is no fallback to `score = pos_sim`.

The formula is shared. Numeric thresholds are **not** required to be
shared across models.

## Three pre-final roles

| Role | File | May be used for | Must not be used for |
|---|---|---|---|
| `prototype` | `prototype.jsonl` | constructing act reference banks | evaluation, threshold search, model selection |
| `threshold_dev` | `threshold_dev.jsonl` | per-model threshold selection under the frozen procedure; bounded diagnostics | model selection; confirmation |
| `model_screen` | `model_screen.jsonl` | DROP / PROMISING / INCONCLUSIVE once, after thresholds are frozen | threshold search; changing banks, instruction, pooling, or model config |

There is **no** v2 final confirmation set.

`final_confirmation_exists: false`

Future flow:

prototype → threshold_dev → freeze thresholds per model → model_screen once
→ DROP / PROMISING / INCONCLUSIVE → only later, if justified, a **new**
confirmation protocol.

`development.jsonl` is not an active role after redesign. The pre-redesign
file is archived under `data/historical_pre_redesign/`.

## Language policy (frozen before inference)

**OPTION A.** English roots are the independent screening evidence.
FR/NL translations remain in the files as a secondary consistency view
only. They cannot establish real-world multilingual accuracy. They must
not dominate family counts, threshold selection, or PROMISING.

The ≥80% EN/FR/NL decision-consistency figure is **not** a PROMISING
condition for this English-root screen. It remains documented only for a
future multilingual-robustness claim. A candidate must not fail PROMISING
solely because synthetic translations are inconsistent.

`language_policy: english_root_independent_fr_nl_consistency_only`
`language_consistency_role: secondary_diagnostic`

## Threshold policy

Same classifier **formula** for all models. Same **grid-generation rule**,
**objective**, and **tie-break**. Independently selected **numeric**
threshold per model.

Grid-generation rule (model-agnostic, not fitted to any v2 scores):

closed grid over plausible L2 cosine-margin range `[-0.20, 0.40]`,
including the historical v1 interior points:

`-0.20, -0.10, -0.05, -0.02, 0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.40`

Precision-first selection, **primary metrics English-root family-level**.
One numeric threshold per model across all seven acts. The frozen grid is
unchanged.

A grid cut is usable only if it has non-zero definite TP, non-zero recall,
non-zero useful recovery, and no broad-act collapse under the already-frozen
80% family-coverage rule. Zero-FP never-fire is not a usable operating point.

Preferred regime (`preferred_precision_floor = 0.90`, not lowered after
seeing scores): among usable cuts with family-level macro precision ≥ 0.90,
maximise family-level macro-F1, then recall, then fewer unscored extras,
then the higher threshold.

If no usable cut meets the floor: `SCREENING_FALLBACK_PRECISION_FLOOR_NOT_MET`.
Among usable cuts, maximise family-level macro F0.5 (β = 0.5), then higher
precision, more useful-recovery families, more useful-recovery acts, fewer
definite-FP families, higher recall, then the higher threshold. Fallback is a
screening operating point, not a production-release cut.

If no usable cut exists: `THRESHOLD_INCONCLUSIVE` / `DO_NOT_OPEN_SCREEN`.
Do not manufacture 0.40.

Historical first Phase B used “prefer zero definite FP, then max family
macro-F1”, which selected 0.40 never-fire for all three candidates. That
seal is preserved as `SUPERSEDED_BEFORE_MODEL_SCREEN`
(`freeze_manifest.phase_b.json`,
`e897f8666de8720c1d8aecb6c5be63b087c7dd44ca9fc8d9ddd377b0f1dbd7f5`).
The amendment was made from `threshold_dev` only, before `model_screen`
was opened.

On fully annotated rows:

- prediction of a NEGATIVE act = FP
- miss of a POSITIVE act = FN
- prediction or non-prediction of an AMBIGUOUS act = excluded from
  definite scoring

Do not tune threshold on `model_screen`.

## Representation-screen policy

Geometry is **diagnostic only**. It must not select the winning model.

- no evaluated family may contribute to the centroid it is evaluated against
  (leave-one-family-out)
- dummy self-similarity `1.0` is forbidden as evidence
- translations are not independent observations
- fewer than two independent positive **or** two independent negative
  families ⇒ `INCONCLUSIVE` for that act
- per-act labels: `CLEAR` / `WEAK` / `INVERTED` / `INCONCLUSIVE`

Model selection depends primarily on held-out `model_screen` behaviour.

## PROMISING / DROP / INCONCLUSIVE (machine-enforced)

Implemented in `experiments/embedding/v2/policy.py`. Macro-F1 rank alone
does not pick a winner. There does not need to be a winner. All three
candidates may DROP or be INCONCLUSIVE. More than one may be PROMISING.

A candidate is **PROMISING** only if **all** hold:

- no act fires on ≥ 80% of English-root model_screen families
- no **hard empty-prediction control** has any predicted act:
  - MS14: semantic no-act / standing current version (`semantic_no_act`)
  - MS15: semantic-eligible greeting / empty-content (`semantic_empty_content`)
- dedicated near-negatives do not fire their primary forbidden acts
- definite family-level FP families ≤ 2
- useful recoveries on ≥ 2 independent English-root families
- those recoveries span ≥ 2 distinct expected acts
- every scored act has ADEQUATE prototype support (2 positive + 2 negative families)

MS16 (automated receipt) is **DIAGNOSTIC ONLY**. A semantic prediction there
is a semantic-arm weakness and is reported, but it must not independently
DROP a candidate. A full pipeline may gate automated messages upstream.

MS15 is **not** a faithful test of the production `<4 word` insufficiency
guard. The English root tokenises to more than four words and would reach
the semantic arm. It is a hard empty-content control for this component.

MS17 is **not** an empty control. REQUEST is expected; COMPLAINT/ESCALATION
from the disowned outburst are definite negatives.

FR/NL predicted-set agreement is reported and is **not** a PROMISING gate.

APPROVAL has one positive model_screen family. APPROVAL-specific evidence
on this screen is **INCONCLUSIVE**. Do not add an APPROVAL family now.

**DROP** if any of: act collapse, hard-control overclaim, zero useful recoveries,
or definite FP families > 4.

Otherwise **INCONCLUSIVE**.

FYI predicted on every family is collapse and cannot be PROMISING.

## Data boundary

- Do **not** use `experiments/embeddings/semantic_decision/01_prototype_margin/data/final_diagnostic.jsonl`.
- Do **not** use the adversarial lockbox.
- Do **not** tune against public calibration.
- Authored `text` only. No `raw_body`, quotes-as-hostile-dumps, signatures,
  identity, or threads beyond what is representable in authored text.
- Adaptive prior-failure families cannot enter prototype or model_screen.
- Semantic-arm failure on MS16 (automated receipt) is **not** automatically a
  full production failure and is not a DROP gate. Report semantic-arm vs
  full-system implications separately.

## Inference phases (must not be collapsed)

The next execution must **not** immediately score `model_screen`.

**Phase A.** Encode only `prototype` + `threshold_dev` for all three
candidates under this freeze. Output:
`runs/post_redesign/fit_dev/encode/{model_key}/`.
Must not load `model_screen`.

**Phase B.** Using those encodings only: representation diagnostics
(diagnostic, not a winner selector) and per-model threshold selection on
`threshold_dev`. Freeze each model's numeric threshold. Output:
`runs/post_redesign/fit_dev/representation/` and
`runs/post_redesign/fit_dev/classifier/`.

**Phase C.** Only after all three thresholds are frozen: encode
`model_screen`, apply each frozen candidate once, emit
PROMISING / DROP / INCONCLUSIVE. No retuning. Output:
`runs/post_redesign/model_screen/`.

The pre-inference protocol freeze (`freeze_manifest.json`) still records
`model_screen_status: SEALED_UNOPENED`. Live first-screen status is
`OPENED_AND_SCORED_ONCE` in `freeze_manifest.phase_c.json`. See
[`PHASE_C.md`](PHASE_C.md).

Phase B selected one numeric threshold per model on `threshold_dev` only.
The first Phase B seal (`freeze_manifest.phase_b.json`) is historical
`SUPERSEDED_BEFORE_MODEL_SCREEN`. Canonical amended thresholds are in
`freeze_manifest.phase_b.amended.json`. The original pre-inference
`freeze_manifest.json` is unchanged.

## Phase B runtime numerical correctness amendment

Before any Phase B metrics were generated, `classifier.cosine` was a raw
dot product. That is true cosine only for perfectly unit vectors. Phase A
Qwen stored L2 norms are approximately 0.9977–1.0027; E5 norms are
effectively 1.0. Raw dots would inherit model-specific norm drift.

This is a **RUNTIME NUMERICAL CORRECTNESS FIX**, not a protocol redesign:

- true cosine = L2 re-normalize each stored vector, then dot
- no change to data, models, instruction, pooling, formula, grid, or policy
- `representation.py` hash unchanged
- `classifier.py` hash changed; original `freeze_manifest.json` was **not**
  rewritten
- The first Phase B seal `experiments/embedding/v2/freeze_manifest.phase_b.json`
  records both hashes and is preserved as `SUPERSEDED_BEFORE_MODEL_SCREEN`

## Phase B development-only threshold-selection amendment

After the first Phase B run, and **before any `model_screen` access**, the
zero-FP / zero-recall rule selected threshold 0.40 for all three candidates
(never-fire). That is a threshold-selection policy defect, not a reason to
open the screen or retune on it.

The amendment keeps the preferred 0.90 precision floor, the frozen grid,
one shared numeric threshold per model, and the frozen collapse rule. It
forbids never-fire as a selected operating point and adds a prospective
F0.5 screening fallback when the preferred floor is unavailable. Record:
`THRESHOLD_POLICY_AMENDMENT.json`. Current Phase B seal:
`freeze_manifest.phase_b.amended.json`. No further threshold-policy changes
are permitted after that seal.

## Protocol status

`protocol_status: FROZEN_FOR_SCREENING`

`protocol_revision: POST_FINAL_PRE_INFERENCE_AUDIT`

The redesign-era freeze
`476c8350b3178427d6372d39f7f11f5748328501c07f1d9ffbf407ea3a99dbf1`
is superseded before inference and preserved historically.

Existing E5 vectors generated under pre-redesign config hash
`58e51c0e9785baf8d1478998c55df6fd3e2c7278e5ba16c91364d2996602e06d`
do **not** satisfy this freeze. The empty pre-redesign Qwen directory is
historical only.
