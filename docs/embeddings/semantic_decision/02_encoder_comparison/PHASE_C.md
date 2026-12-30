# embedding-v2 Phase C — first model_screen

First and only held-out screen. Thresholds, banks, labels, models, and
selection policy were not changed after predictions existed.

**Status: CLOSED / all DROP.** Family synthesis:
[`docs/embedding/FINAL.md`](../FINAL.md).

Seal: `experiments/embedding/v2/freeze_manifest.phase_c.json`  
SHA-256: `5a0dc35fb7a70843c351e8fd3cdcc6f8186a47fb22bb749e400eea5a96361aba`

`model_screen_status: OPENED_AND_SCORED_ONCE`  
`final_confirmation_exists: false`  
`thresholds_changed_after_screen: false`

## Status

| Candidate | Frozen t | Status |
|---|---|---|
| e5_small | 0.02 | **DROP** |
| e5_base | 0.02 | **DROP** |
| qwen3_06b | 0.06 | **DROP** |

No PROMISING candidate. No confirmation set. No production integration.

Does this justify any embedding-based semantic integration experiment? **NO.**

## Why DROP (frozen policy, independently)

- e5_small: MS15 hard-control overclaim; 10 definite-FP families (>4).
- e5_base: MS14 and MS15 hard-control overclaim; 15 definite-FP families.
- qwen3_06b: MS14 hard-control overclaim; 9 definite-FP families.

Useful recoveries existed (6 / 4 / 5 English-root families) and spanned ≥2
acts. That does not override DROP.

REQUEST never fired on any English-root screen family for any model.

## Reproduction

A later encode/score of `model_screen` must be marked **REPRODUCTION**, not
first-screen access. Do not overwrite
`runs/post_redesign/model_screen/`.
