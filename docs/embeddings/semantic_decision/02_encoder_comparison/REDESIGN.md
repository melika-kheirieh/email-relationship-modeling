# embedding-v2 redesign record

Date: 2026-08-31.

This is a design/data-contract repair. **No post-redesign model inference
was run as part of the redesign.**

## Why redesign was required

The audit verdict on the partial v2 experiment was **REDESIGN REQUIRED**.

Material issues:

1. Opened v1-final mechanisms entered some v2 prototype families
   (V2P03 ≈ FD09, V2P04 ≈ FD18, V2P05 ≈ FD15). No exact-text leakage.
2. Several development families were authored around known v1 failures.
   Acceptable as adaptive development; not independent evidence.
3. One development role was used for representation diagnostics,
   threshold selection, and model selection.
4. FYI could overfire without counting as a definite FP on many rows
   because many acts were left unspecified.
5. ESCALATION / APOLOGY / SOCIAL had only one independent positive
   prototype family.
6. PROMISING / DROP existed mainly as prose.
7. Existing E5 encode reports referred to the old pre-redesign config hash.

## What was preserved

- Pre-redesign `prototype.jsonl` and `development.jsonl` were copied to
  `experiments/embedding/v2/data/historical_pre_redesign/`.
- Local E5-small / E5-base encodes under `runs/encode/` remain as
  PRE-REDESIGN evidence. They were not deleted and were not regenerated.
- The empty `runs/encode/qwen3_06b/` directory remains an incomplete
  pre-redesign attempt.
- v1 data, v1 decision, and production artefacts were not modified.

## Role reclassification

| Old role | New role |
|---|---|
| `prototype` | `prototype` (cleaned) |
| `development` | `threshold_dev` (not model-screen evidence) |
| *(none)* | `model_screen` (new, authored before inference) |
| *(none)* | final confirmation — still does not exist |

Moved from prototype to threshold_dev, not deleted:

- `V2P03_fyi_neg_position_statement`
- `V2P04_complaint_conduct_delay`
- `V2P05_request_withdrawn`

Marked `adaptive_from_prior_failure: true` with a mechanism note.
Original text and labels preserved; remaining acts completed only after
an explicit redesign rubric review.

All DV01–DV08 and V2D01–V2D08 families are `threshold_dev`.

## Newly authored prototype families

V2P07–V2P15. Generic communicative-act semantics. Not clones of v1-final,
public examples, lockbox fixtures, or existing development roots.

## Newly authored model_screen families

MS01–MS21. Labels authored before any post-redesign prediction. Complete
7-act state on every row.

## Unresolved weaknesses

- Mechanism-level independence versus opened v1-final scenarios cannot be
  fully machine-validated; it was reviewed manually.
- FR/NL remain unreviewed synthetic translations.
- Complete act-state on legacy threshold_dev rows was filled by redesign
  review of remaining unspecified acts, without changing historical
  expected/forbidden membership. Residual ambiguity is recorded on a
  small number of families (PF09 COMPLAINT, PF11 FYI, PF13 FYI, V2P05 FYI,
  DV04 COMPLAINT).
- There is still no confirmation set. PROMISING would justify designing
  one later; it would not itself be confirmation.

## Final pre-inference audit (same day, after redesign)

A second audit of the redesigned freeze, still **before any post-redesign
inference**, returned **MINOR PROTOCOL EDITS REQUIRED BEFORE INFERENCE**.

It did **not** require another redesign. Structure (roles, scoring, near-negs,
collapse rule, no forced winner) stayed. Prospective corrections applied:

1. Six completed negatives recoded `NEGATIVE → AMBIGUOUS` only (no new
   POSITIVE gold): V2P10 FYI, V2P11 COMPLAINT, PF07 FYI, V2P07 FYI,
   PF12 FYI, MS18 FYI. MS18 REQUEST remains a hard near-negative.
2. MS16 removed from the hard empty-prediction DROP/PROMISING gate
   (diagnostic only). MS14 and MS15 remain hard empty-prediction
   controls. MS15 is classified as semantic empty-content, not as a
   production `<4 word` insufficiency proxy.
3. Synthetic FR/NL decision consistency is no longer a PROMISING
   condition. It remains a secondary diagnostic / future multilingual
   claim only.
4. Encode/score runners now enforce Phase A (`prototype`+`threshold_dev`)
   before Phase C (`model_screen`).

The redesign freeze is kept as
`experiments/embedding/v2/freeze_manifest.pre_final_audit.json`
(`SUPERSEDED_BEFORE_INFERENCE`). The canonical freeze after these edits
is `POST_FINAL_PRE_INFERENCE_AUDIT`.

Still unresolved: APPROVAL has one positive model_screen family
(INCONCLUSIVE at act level); FR/NL remain unreviewed; no confirmation
set exists.
