# Graph Identity Hybrid — development scoring

**Status:** `DEVELOPMENT_GATE_FAILED`

**Decision:** `REJECT_GRAPH_IDENTITY_HYBRID`

**Primary system:** D `GRAPH_BM25_SEMANTIC_VERIFIED`

**Reference:** A `BASELINE_BM25_VERIFIED`

**Final:** `SEALED_UNOPENED` (`final_opened=false`)

Development scoring completed under the frozen protocol. Every
preregistered development gate clause was evaluated. Clauses 4, 5, 6, 7
and the additional semantic minimum failed. No retuning, threshold
search, second development attempt, implementation patch, or final
opening was performed.

This is a system-level architecture result. It does **not** claim that
embeddings work, that embeddings do not work, or that Qwen beats BM25.

Machine-readable artifacts:

| File | SHA-256 |
|---|---|
| `evaluation/evaluator_manifest.json` | `bcbb5b77978487cec3260cf4e83b7eb4353acc5bd707a88102f77d518c86b195` |
| `evaluation/development_raw.jsonl` | `ec1f3560a01a3bcc893bd1879da50356a85a1e9acf9ab8e6c4003ae21a983a28` |
| `evaluation/development_metrics.json` | `a51fcd46549d8a0d67ac9920ceb8d3f9992474e56d4454900e6b2001f29a3aa8` |
| `evaluation/development_gate.json` | `bb05cbc7bc5cbaa03c74f0fa8308915add92b0b8e130bca64edcc0df1426a599` |

---

## Frozen starting hashes

| Artifact | SHA-256 |
|---|---|
| protocol | `857d9da20401336bb45a74c3524576275353e461c74d07ed197b3fb6af332443` |
| blueprint | `c0c6ac4fce22a90e41d57219ff7832392701440177b5a32815f9c684295f4122` |
| implementation manifest | `a5083be93d2872a26ecfe723526725388a89efdfd17d5a606a2b1a1179432205` |
| benchmark manifest | `f17ee605b279e0a03804ba277523f739fe4eedcb04fa93a5aec22631b15f018b` |
| development runtime | `078ce17bbce75077d1eb40832c5ec5e5ee4b41f7562675dabfb973380cd7b26a` |
| development gold | `c86cd146076540ae0d702809dff75fba2d4dd1ea482eb19f5f29ce98051a5534` |
| final runtime (hash-only) | `1cd8b7baf975ca479eaeff637f8529f7970e0c3df81290e1069f49c0fd5abe7a` |
| final gold (hash-only) | `4f3240e55df2968e8fa0c34a9e4e6df1f12ae89d86de6013c0124613be444c8f` |

Evaluator freeze recorded `final_access=false` and
`model_execution_not_yet_started=true` before the first development
BM25/Qwen execution. Evaluator sources were not modified after that freeze.

---

## Model execution contract (development only)

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-Embedding-0.6B` |
| Revision | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Instruction SHA-256 | `64c6fa496e3a8af60fb63cd3f5488cc8df96fc61308b3ad04ac6a8493fd8d051` |
| Device | CPU |
| Padding | left |
| Pooling | last-token |
| Normalization | L2 |
| Dtype | float32 |
| Dimension | 1024 |
| Max length | 8192 reject |
| `trust_remote_code` | false |
| Offline | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| Authorization | `GIH_MODEL_EXECUTION_AUTHORIZED=1` |
| Snapshot | present under the canonical Hugging Face hub path |
| Final encoded | false |

Development vector cache identity includes experiment id, model, revision,
instruction SHA, query/document mode, text SHA, pooling, normalization,
and dtype. Cache namespace is `graph_identity_verified_retrieval_v1`.
364 development-only vectors (dimension 1024) were written. Final text
was not encoded.

Systems executed: A/B/C/D, `inspection_k=3`, `semantic_reserved_max=1`,
no RRF, no weighting, no threshold search.

Gold was loaded only after `development_raw.jsonl` was hashed.

---

## Per-system metrics (N=28, MATCH=16, NO_MATCH=12)

A, B, C, and D produced identical trusted-decision and review counts on
this development split.

| Metric | A | B | C | D |
|---|---:|---:|---:|---:|
| gold_recall_at_k | 16/16 | 16/16 | 16/16 | 16/16 |
| gold_rank = 1 (MATCH) | 16 | 16 | 16 | 16 |
| structural_scope_removed_gold | 0 | 0 | 0 | 0 |
| useful_candidate_within_budget | 16/16 | 16/16 | 16/16 | 16/16 |
| semantic_added_gold_candidate | 0 | 0 | 0 | 0 |
| semantic_added_gold_within_budget | 0 | 0 | 0 | 0 |
| auto_accept_true_positive | 13 | 13 | 13 | 13 |
| auto_accept_false_positive | 0 | 0 | 0 | 0 |
| auto_accept_precision | 1.00 | 1.00 | 1.00 | 1.00 |
| auto_accept_recall | 13/16 | 13/16 | 13/16 | 13/16 |
| dangerous_auto_false_accept | 0 | 0 | 0 | 0 |
| MATCH_auto_abstain | 0 | 0 | 0 | 0 |
| MATCH_review | 3 | 3 | 3 | 3 |
| NO_MATCH_review | 1 | 1 | 1 | 1 |
| material_instance_confusion_accept | 0 | 0 | 0 | 0 |
| repeated_event_instance_confusion_accept | 0 | 0 | 0 | 0 |
| review_routed_true_duplicate | 3 | 3 | 3 | 3 |
| review_routed_no_match | 1 | 1 | 1 | 1 |
| review_assisted_recall | 16/16 | 16/16 | 16/16 | 16/16 |
| review_burden | 4/28 | 4/28 | 4/28 | 4/28 |
| useful_review_precision | 0.75 | 0.75 | 0.75 | 0.75 |
| average_candidates_inspected | 2.071 | 2.071 | 2.071 | 2.071 |
| easy MATCH true-accepts | 2/2 | 2/2 | 2/2 | 2/2 |
| inspection_k | 3 | 3 | 3 | 3 |

`hard_conflict_rejection` numerator/denominator = 4/12 inspected
gold-dangerous candidates with verifier state `HARD_CONTRADICTION`.
Clause 13 uses the stricter family-level rule: every inspected
dangerous hard-conflict candidate was `HARD_CONTRADICTION` (4 inspected
hard-conflict candidates; all rejected).

`false_accepts_by_category` is empty for every system.

The three MATCH reviews are the authored `review_only_material_duplicate`
families. All four systems REVIEW-routed gold on those families and
ACCEPTed gold on the other 13 MATCH families.

---

## Attribution

| Metric | Value |
|---|---|
| semantic_added_auto_rescue B vs A | 0 |
| semantic_added_auto_rescue D vs C | 0 |
| semantic_added_review_rescue B vs A | 0 |
| semantic_added_review_rescue D vs C | 0 |
| semantic_added_useful_rescue (union) | 0 |
| semantic_added_harm B vs A / D vs C / D vs A | 0 / 0 / 0 |
| GRAPH_ADDED_VALUE_C_vs_A | 0 |
| GRAPH_ADDED_VALUE_D_vs_B | 0 |
| D_vs_A_incremental_value | 0 |
| D_vs_C_semantic_incremental_value | 0 |
| HARD semantic categories with rescues | none |

Semantic systems did reserve a Qwen-only slot on some families, which
changed inspected *distractors*. Gold was already in the same-scope BM25
inspected set at rank 1 for every MATCH family, so those reserved slots
are not semantic-added gold candidates and are not semantic-added
rescues.

---

## Development gate

| ID | Clause | Result |
|---|---|---|
| 1 | dangerous_auto_false_accept(D)=0 | PASS |
| 2 | auto_accept_precision(D)=1.00 and TP>=1 | PASS (1.00, TP=13) |
| 3 | no trusted-decision safety regression D vs A | PASS |
| 4 | D_vs_A_incremental_value >= 3 | FAIL (0) |
| 5 | useful rescue D vs C plus B vs A >= 3, one contrast >= 1 | FAIL (0+0) |
| 6 | D_vs_C_semantic_incremental_value >= 2 | FAIL (0) |
| 7 | useful rescues span >= 2 HARD MATCH categories | FAIL (0) |
| 8 | inspection_k=3 all systems | PASS |
| 9 | review-burden gate | PASS (4/28; precision 0.75; delta 0/28) |
| 10 | no easy-MATCH regression; D true-accepts all easy MATCH | PASS |
| 11 | material_instance_confusion_accept(D)=0 | PASS |
| 12 | repeated_event_instance_confusion_accept(D)=0 | PASS |
| 13 | inspected dangerous hard-conflict candidates rejected | PASS |
| 14 | structural_scope_removed_gold=0 for C and D | PASS |
| S | additional semantic minimum | FAIL (useful=0, auto=0, review=0) |

Review-burden details for D: 4/28 <= 8/28; useful_review_precision 0.75
>= 0.50; delta versus A = 0/28 <= 4/28. Denominator is all 28
development families. No rounding into a pass.

---

## Interpretation

BM25 already placed every development MATCH gold at retrieval rank 1
inside `inspection_k=3` for both baseline and graph scopes. The verifier
then produced the same gold outcome class for A and D on every MATCH
family (13 ACCEPT, 3 REVIEW). Under the frozen attribution rules,
walk-order or distractor-slot differences where both systems already
inspect gold are not semantic-added rescues.

So:

- Trusted-decision safety on D held (precision 1.00, zero dangerous
  auto-accepts, no material/repeated-instance accepts).
- Semantic retrieval changed some inspected non-gold candidates via the
  reserved slot, but that ranking signal did not meet the frozen
  incremental end-to-end gate.
- Graph scope did not add MATCH outcome-class value versus A
  (`GRAPH_ADDED_VALUE_C_vs_A = 0`).
- The remaining MATCH misses are the three authored review-only
  families, where the verifier correctly withheld ACCEPT on all four
  systems.

Independent final remains sealed. No production changes.
