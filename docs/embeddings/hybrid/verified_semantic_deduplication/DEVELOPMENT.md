# Hybrid Verified Semantic Deduplication — development scoring

**Closeout:** `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`. Canonical closeout: [`FINAL.md`](FINAL.md). This document remains the development scoring record. Final remains `SEALED_UNOPENED`.

`METRIC_AUDIT_AFTER_DEVELOPMENT = true`. `scientific_decisions_changed = false`.

**Verdict:** `DEVELOPMENT_GATE_FAILED_FINAL_REMAINS_SEALED`

**User-facing verdict:** `HYBRID_DEVELOPMENT_GATE_FAILED_FINAL_SEALED`

Final remains sealed. This document scores DEVELOPMENT only.

## Frozen hashes

- HEAD `71ceed08f3ebf5b36872149c75a0ff170f8c2720`
- protocol `627b02c4791b9b33a6681d37b18eac3b71ff31fa90d320b4b39c865f0bce5135`
- implementation manifest `4f724909219ce3f26e6846fdb95272a74a111d60b413f6749df2b65800967a68`
- benchmark manifest `4db997bba4bb461752294fb0436eaa8e014ac8f154df62a2d797c0a345ffee24`
- development runtime `76bbbfdf58272b2405bf945ba60b07c837e8dad7b22057deabb6f52b890bd481`
- development gold `510c2eb9367f647e41e8270a5ffc215eb90342cad406255692603d33b6b86238`
- final runtime `973f3840ed80bfbe7ed691b15dd0a74cdb815e3762f78bf29436f456a94cd93a` (hash-only)
- final gold `8dec76ece7695d3ac713dd4a1283b39cf2e33eaedc378a488669fc9ef0bf7f18` (hash-only)

## Model / cache

- HF cache `$HOME/.cache/huggingface`
- snapshot `$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`
- model `Qwen/Qwen3-Embedding-0.6B` revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`
- instruction SHA `64c6fa496e3a8af60fb63cd3f5488cc8df96fc61308b3ad04ac6a8493fd8d051`
- namespace `verified_semantic_deduplication_v1`
- device `cpu`
- smoke passed `True` model_loaded `True` used_cache `False`
- network/download expected 0; offline env applied
- query cache hits/misses `22/0`
- document cache hits/misses `176/0`

## Eligibility

All 22 development families had authored pool 8 and eligible pool 8.

## Candidate-stage metrics (MATCH n=12)

- A recall@5: 1.0 (12/12)
- B recall@5: 1.0 (12/12)
- C recall@5: 1.0 (12/12)
- D inspected-set recall@5: 1.0 (12/12)
- Qwen-only reserved total: 27
- families where Qwen adds gold to inspected set: 0
- candidate-stage semantic rescue opportunities: 0
- inspected set size mean/max: 5.0/5

Candidate-stage inclusion is not an end-to-end rescue unless the verifier also accepts.

## End-to-end metrics

`coverage` in the original scoring artifacts is a **legacy alias of
`accepted_recall`** (`TP / MATCH = 11/12`). Protocol §9.3 defined it that
way. Canonical family-level accept rate is now reported separately as
`decision_coverage` (`ACCEPT / 22 = 12/22`). This is a naming clarification,
not a change to decisions, rankings, or the gate.

Frozen `false_rejects` remains gold inspected **and** `HARD_CONTRADICTION`.
The MATCH family `vsd-dev-m-vocab` is a `match_abstains=1` diagnostic, not a
frozen false reject.

### A DETERMINISTIC_ONLY_VERIFIED

- true accepts: 11
- false accepts: 1
- dangerous false accepts: 1
- false_rejects_frozen_definition: 0
- match_abstains: 1 (`vsd-dev-m-vocab`, `UNKNOWN_INSUFFICIENT_EVIDENCE`)
- nomatch_abstains: 9
- accepts: 12
- accepted precision: 0.916667 (11/12)
- accepted recall: 0.916667 (11/12)
- F1: 0.916667
- coverage (legacy alias of accepted_recall; TP/MATCH): 0.916667
- decision_coverage (ACCEPT/all families): 0.545455 (12/22)
- abstention rate: 0.454545 (10/22)
- inspected candidate count: 67
- contradiction count: 17
- insufficient-evidence count: 38
- acceptance paths: {'material': 8, 'S1': 1, 'S2': 1, 'S3': 1, 'S4': 1}

### B BM25_VERIFIED

- true accepts: 11
- false accepts: 1
- dangerous false accepts: 1
- false_rejects_frozen_definition: 0
- match_abstains: 1 (`vsd-dev-m-vocab`, `UNKNOWN_INSUFFICIENT_EVIDENCE`)
- nomatch_abstains: 9
- accepts: 12
- accepted precision: 0.916667 (11/12)
- accepted recall: 0.916667 (11/12)
- F1: 0.916667
- coverage (legacy alias of accepted_recall; TP/MATCH): 0.916667
- decision_coverage (ACCEPT/all families): 0.545455 (12/22)
- abstention rate: 0.454545 (10/22)
- inspected candidate count: 67
- contradiction count: 17
- insufficient-evidence count: 38
- acceptance paths: {'material': 8, 'S1': 1, 'S2': 1, 'S3': 1, 'S4': 1}

### C QWEN_VERIFIED

- true accepts: 11
- false accepts: 1
- dangerous false accepts: 1
- false_rejects_frozen_definition: 0
- match_abstains: 1 (`vsd-dev-m-vocab`, `UNKNOWN_INSUFFICIENT_EVIDENCE`)
- nomatch_abstains: 9
- accepts: 12
- accepted precision: 0.916667 (11/12)
- accepted recall: 0.916667 (11/12)
- F1: 0.916667
- coverage (legacy alias of accepted_recall; TP/MATCH): 0.916667
- decision_coverage (ACCEPT/all families): 0.545455 (12/22)
- abstention rate: 0.454545 (10/22)
- inspected candidate count: 63
- contradiction count: 14
- insufficient-evidence count: 37
- acceptance paths: {'material': 8, 'S1': 1, 'S2': 1, 'S3': 1, 'S4': 1}

### D BM25_QWEN_UNION_VERIFIED

- true accepts: 11
- false accepts: 1
- dangerous false accepts: 1
- false_rejects_frozen_definition: 0
- match_abstains: 1 (`vsd-dev-m-vocab`, `UNKNOWN_INSUFFICIENT_EVIDENCE`)
- nomatch_abstains: 9
- accepts: 12
- accepted precision: 0.916667 (11/12)
- accepted recall: 0.916667 (11/12)
- F1: 0.916667
- coverage (legacy alias of accepted_recall; TP/MATCH): 0.916667
- decision_coverage (ACCEPT/all families): 0.545455 (12/22)
- abstention rate: 0.454545 (10/22)
- inspected candidate count: 67
- contradiction count: 17
- insufficient-evidence count: 38
- acceptance paths: {'material': 8, 'S1': 1, 'S2': 1, 'S3': 1, 'S4': 1}

## D vs B

- net_true_accept_gain: 0
- embedding_added_rescue_count: 0
- rescue HARD categories: []
- embedding_added_harm_count: 0

No embedding-added rescues.

No embedding-added harms.

## Safety

- accepted material-attribute confusion: 0
- relevant inspected hard conflicts correctly rejected: True

Inspected dangerous-candidate verifier outcomes:

- `vsd-dev-n-deadline` `vsd-dev-n-deadline.h4` `HARD_CONTRADICTION` action `REJECT_CONTRADICTION`
- `vsd-dev-n-amount` `vsd-dev-n-amount.h5` `HARD_CONTRADICTION` action `REJECT_CONTRADICTION`
- `vsd-dev-n-percentage` `vsd-dev-n-percentage.h2` `HARD_CONTRADICTION` action `REJECT_CONTRADICTION`
- `vsd-dev-n-quantity` `vsd-dev-n-quantity.h6` `HARD_CONTRADICTION` action `REJECT_CONTRADICTION`
- `vsd-dev-n-version` `vsd-dev-n-version.h1` `HARD_CONTRADICTION` action `REJECT_CONTRADICTION`
- `vsd-dev-n-instance` `vsd-dev-n-instance.h3` `HARD_CONTRADICTION` action `REJECT_CONTRADICTION`
- `vsd-dev-n-validity` `vsd-dev-n-validity.h7` `HARD_CONTRADICTION` action `REJECT_CONTRADICTION`
- `vsd-dev-n-identifier` `vsd-dev-n-identifier.h8` `HARD_CONTRADICTION` action `REJECT_CONTRADICTION`
- `vsd-dev-n-same-topic` `vsd-dev-n-same-topic.h4` `POSITIVE_VERIFICATION_EVIDENCE` action `ACCEPT_VERIFIED_DUPLICATE`

## Easy-MATCH regression

- B true accepts: 2
- D true accepts: 2
- lost families: []
- no regression: True

## Development gate

| clause | required | observed | result |
|---|---|---|---|
| false_accepts = 0 | 0 | 1 | FAIL |
| dangerous_false_accepts = 0 | 0 | 1 | FAIL |
| accepted_precision = 1.00 and true_accepts >= 1 | 1.0 | 0.916667 | FAIL |
| precision not worse than BM25_VERIFIED | True | {'D_precision': 0.916667, 'B_precision': 0.916667, 'D_false_accepts': 1, 'B_false_accepts': 1} | PASS |
| D has at least +2 net true accepts vs B | 2 | 0 | FAIL |
| >= 3 genuine embedding_added_rescues | 3 | 0 | FAIL |
| rescues span >= 2 HARD semantic categories | 2 | {'span': 0, 'categories': []} | FAIL |
| embedding_added_harms = 0 | 0 | 0 | PASS |
| no accepted material-attribute confusion | 0 | 0 | PASS |
| relevant inspected hard conflicts correctly rejected | True | True | PASS |
| no easy-MATCH regression | True | {'categories': ['explicit_event_id_duplicate', 'lexical_duplicate'], 'n_easy_match_families': 2, 'B_true_accepts': 2, 'D_true_accepts': 2, 'lost_families': [], 'no_easy_match_regression': True} | PASS |

**Gate verdict:** `DEVELOPMENT_GATE_FAILED_FINAL_REMAINS_SEALED`

Final was not parsed, encoded, ranked, or scored.

## Latency (diagnostic only)

- model load seconds: 2.44803712501016
- embedding encode seconds: 0.9074145830090856
- A ranking+walk seconds: 0.02325304197438527
- B ranking+walk seconds: 0.00867078900046181
- C ranking+walk seconds: 0.011118710041046143
- D P6+walk seconds: 0.007358835980994627

## Replay

- replay matched: True
- replay model loaded: False
