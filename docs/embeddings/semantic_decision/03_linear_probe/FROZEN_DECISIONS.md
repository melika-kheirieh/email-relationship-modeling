# embedding-v3 frozen decisions

These decisions are locked **before** any v3 logistic fit, OOF score, C
choice, threshold choice, or confirmation encode.

v1 is **CLOSED**. v2 is **CLOSED after Phase C** (all three candidates
**DROP**). This file does not rewrite those records.

Canonical code: [`experiments/embedding/v3/`](../../../../experiments/embeddings/semantic_decision/03_linear_probe).
Protocol file: [`EXPERIMENT.md`](EXPERIMENT.md).

## Question

Was the major bottleneck the frozen embedding representation, or the
prototype-margin decision rule?

v2 showed that `Qwen3-Embedding-0.6B` had stronger representation geometry
than E5 on several acts, but the frozen prototype-centroid cosine-margin
classifier still failed held-out behavioural precision. All three v2
candidates were DROP. REQUEST was 0/4 on the v2 `model_screen` for every
candidate. Qwen had useful semantic signal and 9/21 definite-FP families.

v3 tests **one** narrower follow-up:

frozen Qwen embeddings + seven independent one-vs-rest L2 logistic probes.

This is the last bounded embedding follow-up.

## What v3 does not do

- add another embedding model
- fine-tune or prompt-engineer Qwen
- add a neural or LLM classifier
- test multiple classifier families
- create hybrid lexical rules
- change the task definition
- evaluate C or thresholds in-sample
- open confirmation before `READY_FOR_CONFIRMATION`
- treat the opened v2 `model_screen` as a holdout

## Representation (immutable)

Exactly the audited v2 Qwen representation:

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

Do not alter the representation based on v3 results.

Historical v2 Qwen vectors for the English-root development pool are reused
only if revision, tokenizer, instruction/format, pooling, normalization, and
formatted-text hash match. They are **HISTORICAL DEVELOPMENT REPRESENTATIONS**,
not fresh evaluation evidence. Confirmation is **not** encoded in this freeze.

## Classifier

Exactly one family: seven independent one-vs-rest L2 logistic-regression
heads, one per act:

`REQUEST`, `APPROVAL`, `FYI`, `APOLOGY`, `COMPLAINT`, `ESCALATION`, `SOCIAL`

No argmax. A row may receive zero, one, or multiple acts.

Inputs are frozen normalized Qwen vectors. No handcrafted lexical features,
rule concatenations, headers, or identity features.

scikit-learn `LogisticRegression`:

- `penalty = l2`
- `solver = lbfgs`
- `class_weight = balanced` (not tuned)
- `max_iter = 2000`
- `random_state = 0`
- embeddings are **not** re-standardized

Pin: `scikit-learn==1.6.1` in the experiment-local requirements file.

## C grid and selection

Exactly `{0.1, 1.0, 10.0}`. One globally selected C for all seven heads.

Primary: macro F0.5 across the seven act heads.

Tie-break, in order:

1. higher macro precision
2. fewer definite-FP families
3. more acts with non-zero useful recovery
4. higher macro recall
5. stronger regularization (smaller C)

Do not change this after scores exist.

## Thresholds

One threshold **per act**, selected from OOF predictions only.

Preferred: precision ≥ 0.90, non-zero TP, non-zero recall.

If no usable threshold meets 0.90: maximize act-level F0.5 among
non-degenerate thresholds and record `PRECISION_FLOOR_NOT_MET`.

Never-fire / zero-recall points cannot win. If no non-degenerate threshold
exists: `THRESHOLD_INCONCLUSIVE`. Do not manufacture a threshold.

Probability grid (frozen, model-agnostic):

`0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95`

## Development pool

English roots only from reviewed v2 data:

- v2 prototype (26)
- v2 threshold_dev (19)
- opened v2 model_screen (21), disclosed historical **development** only

Total: **66** independent English-root families.

FR/NL translations are not additional independent training examples.
v1 final, lockbox, and public calibration are excluded.

Labels keep the v2 complete act-state (`POSITIVE` / `NEGATIVE` /
`AMBIGUOUS`). For each head: POSITIVE→1, NEGATIVE→0, AMBIGUOUS excluded.
Do not convert AMBIGUOUS to negative. Do not relabel from v2 failures.

## CV

4-fold stratified family/root-level CV. Family is the unit. Seed `0`.
Fold assignment is persisted **before** fit.

Stratum = the single POSITIVE act if the family has exactly one positive
act, otherwise `OTHER`. Four folds is the maximum prospectively supported
split because APPROVAL has four single-act positive families.

No random resampling until a favourable split appears.

## READY_FOR_CONFIRMATION

Defined before fit. Success is **not** “better than v2 macro-F1”.

On OOF development predictions at the selected global C and the seven
per-act OOF thresholds, **all** of:

- useful recoveries on ≥ 3 distinct families spanning ≥ 3 distinct acts
- ≥ 1 genuine REQUEST recovery
- no act fires on ≥ 80% of English-root development families
- OOF predictions on MS14 and MS15 are empty
- definite-FP families ≤ 13 and fraction ≤ 0.20
- ≥ 3 acts with precision ≥ 0.50 among heads that fire
- ≥ 3 acts with both TP and TN > 0
- REQUEST threshold is not `THRESHOLD_INCONCLUSIVE`
- no never-fire threshold was selected

Otherwise `STOP_V3`. Do not force continuation.

## Confirmation

25 new English-root families, authored and independence-reviewed **before**
any v3 classifier output. Status: `SEALED_UNOPENED`.

No exact copy from v1/v2. No `LEAKED` or `QUESTIONABLE` family remains.
AMBIGUOUS is unused on this confirmation set (exceptional-only policy).

Independence classifications are in [`INDEPENDENCE.md`](INDEPENDENCE.md).

FR/NL translations are not included. English root is the independent unit.

## Comparators (interpretation only)

A. v2 Qwen prototype-margin historical development behaviour  
B. deterministic text-only `score_acts` where authored text allows it

Neither may tune v3.

## Status at this freeze

| Field | Value |
|---|---|
| `protocol_status` | `FROZEN_PRE_FIT` |
| `development_status` | `READY_FOR_OOF` |
| `confirmation_status` | `SEALED_UNOPENED` |
| `final_confirmation_exists` | `true` |
| `development_fit_authorised` | `false` |
| `confirmation_encode_authorised` | `false` |

Do not fit. Do not encode confirmation. Do not open confirmation.
