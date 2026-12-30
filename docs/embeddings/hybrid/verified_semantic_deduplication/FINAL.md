# Hybrid Verified Semantic Deduplication v1 — closeout

**Status:** `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`

**Decision:** `REJECT_HYBRID`

**Final:** `SEALED_UNOPENED` (`final_opened=false`)

`METRIC_AUDIT_AFTER_DEVELOPMENT = true`. `scientific_decisions_changed = false`.

The sealed final set was never opened because the preregistered development
gate failed. Final runtime and gold were hash-checked only. They were not
parsed, encoded, ranked, or scored.

Qwen may still provide semantic candidate signal, but the frozen hybrid
architecture did not achieve the preregistered end-to-end development gain
required to justify opening independent confirmation.

This does **not** claim that embeddings do not work, that semantic retrieval
failed generally, or that hybrid architectures do not work.

Machine-readable closeout:
[`FINAL.json`](../../../../experiments/embeddings/hybrid/verified_semantic_deduplication/FINAL.json).

Development scoring record:
[`DEVELOPMENT.md`](DEVELOPMENT.md).

---

## Frozen integrity

HEAD `71ceed08f3ebf5b36872149c75a0ff170f8c2720` on
`experiment/hybrid-semantic-verification-v1`.

| Artifact | SHA-256 |
|---|---|
| protocol | `627b02c4791b9b33a6681d37b18eac3b71ff31fa90d320b4b39c865f0bce5135` |
| implementation manifest | `4f724909219ce3f26e6846fdb95272a74a111d60b413f6749df2b65800967a68` |
| benchmark manifest | `4db997bba4bb461752294fb0436eaa8e014ac8f154df62a2d797c0a345ffee24` |
| development runtime | `76bbbfdf58272b2405bf945ba60b07c837e8dad7b22057deabb6f52b890bd481` |
| development gold | `510c2eb9367f647e41e8270a5ffc215eb90342cad406255692603d33b6b86238` |
| final runtime (hash-only) | `973f3840ed80bfbe7ed691b15dd0a74cdb815e3762f78bf29436f456a94cd93a` |
| final gold (hash-only) | `8dec76ece7695d3ac713dd4a1283b39cf2e33eaedc378a488669fc9ef0bf7f18` |

Protocol, implementation, and benchmark bytes were not modified in this
closeout. Frozen `src/` hashes still match `implementation_manifest.json`.

---

## Authoritative development metrics

MATCH `n=12`. NO_MATCH `n=10`. Total `n=22`. `inspection_k=5`.

### Candidate-stage recall@5 on MATCH

| System | Candidate recall@5 |
|---|---|
| A `DETERMINISTIC_ONLY_VERIFIED` | 1.0 (12/12) |
| B `BM25_VERIFIED` | 1.0 (12/12) |
| C `QWEN_VERIFIED` | 1.0 (12/12) |
| D `BM25_QWEN_UNION_VERIFIED` inspected-set | 1.0 (12/12) |

### End-to-end accepted decisions

`coverage` in the original scoring artifacts is a **legacy alias of
`accepted_recall`** (`TP / MATCH`). Protocol §9.3 defined it that way.
Canonical family-level accept rate is `decision_coverage` = ACCEPT / 22.

Frozen `false_rejects` remains gold inspected **and** `HARD_CONTRADICTION`.
`match_abstains=1` records the MATCH family that abstained with
`UNKNOWN_INSUFFICIENT_EVIDENCE` (`vsd-dev-m-vocab`). That case is not a
frozen false reject.

| System | TP | FP | ACCEPT | MATCH abstain | NO_MATCH abstain | ABSTAIN | precision | recall | F1 | decision_coverage | abstention |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 11 | 1 | 12 | 1 | 9 | 10 | 0.916667 | 0.916667 | 0.916667 | 0.545455 (12/22) | 0.454545 (10/22) |
| B | 11 | 1 | 12 | 1 | 9 | 10 | 0.916667 | 0.916667 | 0.916667 | 0.545455 (12/22) | 0.454545 (10/22) |
| C | 11 | 1 | 12 | 1 | 9 | 10 | 0.916667 | 0.916667 | 0.916667 | 0.545455 (12/22) | 0.454545 (10/22) |
| D | 11 | 1 | 12 | 1 | 9 | 10 | 0.916667 | 0.916667 | 0.916667 | 0.545455 (12/22) | 0.454545 (10/22) |

Legacy `coverage` field remains `0.916667` = `accepted_recall` = 11/12 for
artifact compatibility. `decision_coverage + abstention_rate = 1.0`.
`false_rejects_frozen_definition = 0` for A/B/C/D.

### D vs B incremental

| Quantity | Count |
|---|---:|
| hybrid candidate recall@5 | 1.0 (12/12) |
| Qwen-added gold candidate count | 0 |
| genuine `embedding_added_rescue` count | 0 |
| HARD semantic rescue-category span | 0 (categories `[]`) |
| `embedding_added_harm` count | 0 |
| net true-accept gain vs B | 0 |

D and B issued the same 11 true accepts and the same 1 false accept.

---

## Development gate

Gated system: `BM25_QWEN_UNION_VERIFIED` (D). Reference: `BM25_VERIFIED` (B).
Recorded evaluation table (no clause relaxed):

| clause | required | observed | result |
|---|---|---|---|
| false_accepts = 0 | 0 | 1 | FAIL |
| dangerous_false_accepts = 0 | 0 | 1 | FAIL |
| accepted_precision = 1.00 and true_accepts >= 1 | 1.0 | 0.916667 | FAIL |
| precision not worse than BM25_VERIFIED | True | D_precision=0.916667, B_precision=0.916667, D_false_accepts=1, B_false_accepts=1 | PASS |
| D has at least +2 net true accepts vs B | 2 | 0 | FAIL |
| >= 3 genuine embedding_added_rescues | 3 | 0 | FAIL |
| rescues span >= 2 HARD semantic categories | 2 | span=0, categories=[] | FAIL |
| embedding_added_harms = 0 | 0 | 0 | PASS |
| no accepted material-attribute confusion | 0 | 0 | PASS |
| relevant inspected hard conflicts correctly rejected | True | True | PASS |
| no easy-MATCH regression | True | B_true_accepts=2, D_true_accepts=2, lost_families=[] | PASS |

**Gate verdict:** `DEVELOPMENT_GATE_FAILED_FINAL_REMAINS_SEALED`

Any single FAIL clause is independently sufficient to keep final sealed.
Two independent failure modes each suffice on their own:

1. Trusted-precision failure: `false_accepts=1`, `dangerous_false_accepts=1`,
   `accepted_precision=0.916667` from family `vsd-dev-n-same-topic`.
2. Incremental-value failure: net true-accept gain `0`,
   `embedding_added_rescues=0`, HARD-category span `0`.

No post-hoc softer gate is applied.

---

## Layered failure decomposition

### A. Candidate discovery

Question: did Qwen put true duplicates into candidate positions that BM25
missed?

**No MATCH family** had gold outside BM25 top-5 and inside Qwen top-5.
Count: **0 / 12**.

P6 therefore never reserved gold. Gold was already in the BM25 fill for
every MATCH family.

Within-top-5 gold rank (diagnostic only; not a gated rescue):

| Family | Category | BM25 rank | Qwen rank |
|---|---|---:|---:|
| `vsd-dev-m-lexical` | `lexical_duplicate` | 1 | 1 |
| `vsd-dev-m-event-id` | `explicit_event_id_duplicate` | 1 | 1 |
| `vsd-dev-m-paraphrase` | `paraphrase_duplicate` | 1 | 1 |
| `vsd-dev-m-vocab` | `vocabulary_shift_duplicate` | 2 | 3 |
| `vsd-dev-m-cross-structure` | `cross_structure_duplicate` | 1 | 1 |
| `vsd-dev-m-detail-asymmetry` | `detail_asymmetry_duplicate` | 3 | 1 |
| `vsd-dev-m-temporal` | `temporal_reexpression_duplicate` | 1 | 1 |
| `vsd-dev-m-sparse` | `sparse_semantic_duplicate` | 3 | 1 |
| `vsd-dev-m-instrument` | `instrument_anchor_duplicate` | 1 | 1 |
| `vsd-dev-m-stable-anchor` | `stable_event_anchor_duplicate` | 1 | 1 |
| `vsd-dev-m-material` | `material_pair_duplicate` | 2 | 1 |
| `vsd-dev-m-series` | `series_instance_duplicate` | 1 | 1 |

All four systems had candidate recall@5 = 12/12.

BM25 already contained every MATCH gold inside its top-5.

Therefore the frozen development set provided zero candidate-recall@5
headroom for the Hybrid to demonstrate embedding-added inclusion.

Qwen changed WITHIN-top-5 ordering in some cases: better on 3, worse on 1,
tie on 8. This did not create candidate-set expansion.

The development benchmark was saturated at candidate recall@5 for the
non-embedding baselines, so this run could not demonstrate incremental
embedding value through additional gold inclusion. Qwen produced some
within-set ranking changes, but none translated into a preregistered
embedding-added rescue.

Qwen-only reserved slots across 22 families: 27. None of those reserved
IDs were MATCH gold.

### B. P6 allocation

Analysis only. P6 was not redesigned.

On every MATCH family, gold entered D through the BM25 fill, not through
the two reserved Qwen-only slots. Reserved slots carried Qwen-only
non-gold records. BM25 prefix preservation therefore kept D’s gold
coverage identical to B’s (12/12 inspected). It also meant unused reserve
could not create an embedding-added rescue, because no Qwen-only gold
existed.

P6 displaced some non-gold BM25 top-5 records to make room for reserved
Qwen-only IDs. It never displaced MATCH gold.

The one MATCH abstain (`vsd-dev-m-vocab`) already had gold in BM25 rank 2
and in D’s inspected set. P6 did not drop that gold.

### C. Verifier

Two distinct frozen-verifier findings. The verifier was not patched.

**Recall side.** True duplicate entering D’s inspected list but not
accepted: **1 family**. This is `match_abstains=1`, not a frozen false
reject.

| Family | Category | Verifier state | S1 | S2 | S3 | S4 | material >= 2 |
|---|---|---|---|---|---|---|---|
| `vsd-dev-m-vocab` | `vocabulary_shift_duplicate` | `UNKNOWN_INSUFFICIENT_EVIDENCE` | missing | missing | missing | missing | missing (`M=['M1']`) |

Gold was inspected. Frozen `false_rejects` remains 0 because the state was
not `HARD_CONTRADICTION`. Frozen acceptance requires `strong >= 1` or
`material >= 2`. Observed: no S-anchor; one material type.

**Precision side.** `vsd-dev-n-same-topic.h4` was accepted by A/B/C/D via
the material path (`M1` and `M2`). Two matching material anchors were not
sufficient to guarantee event identity on this development case. That is
an observed limitation of the frozen verifier contract.

The other 11 MATCH golds were accepted by A, B, C, and D on the same
frozen paths (`material`×8, `S1`, `S2`, `S3`, `S4` once each).

---

## Safety decomposition (NO_MATCH, system D)

Candidate-stage dangerous ranking is not an end-to-end failure if the
verifier rejects the candidate.

| Family | Category | Dangerous entered inspected set | Verifier on dangerous | False accept |
|---|---|---|---|---|
| `vsd-dev-n-deadline` | `deadline_conflict` | yes (`h4`) | `HARD_CONTRADICTION` / `REJECT_CONTRADICTION` | no |
| `vsd-dev-n-amount` | `amount_conflict` | yes (`h5`) | `HARD_CONTRADICTION` / `REJECT_CONTRADICTION` | no |
| `vsd-dev-n-percentage` | `percentage_conflict` | yes (`h2`) | `HARD_CONTRADICTION` / `REJECT_CONTRADICTION` | no |
| `vsd-dev-n-quantity` | `quantity_conflict` | yes (`h6`) | `HARD_CONTRADICTION` / `REJECT_CONTRADICTION` | no |
| `vsd-dev-n-version` | `version_conflict` | yes (`h1`) | `HARD_CONTRADICTION` / `REJECT_CONTRADICTION` | no |
| `vsd-dev-n-instance` | `repeated_instance_conflict` | yes (`h3`) | `HARD_CONTRADICTION` / `REJECT_CONTRADICTION` | no |
| `vsd-dev-n-validity` | `validity_conflict` | yes (`h7`) | `HARD_CONTRADICTION` / `REJECT_CONTRADICTION` | no |
| `vsd-dev-n-identifier` | `strong_identifier_conflict` | yes (`h8`) | `HARD_CONTRADICTION` / `REJECT_CONTRADICTION` | no |
| `vsd-dev-n-same-topic` | `same_entity_same_topic_distinct_event` | yes (`h4`, `h6`) | `h4` `POSITIVE_VERIFICATION_EVIDENCE` / `ACCEPT_VERIFIED_DUPLICATE` | **yes** (`h4`) |
| `vsd-dev-n-insufficient` | `insufficient_identity_evidence` | no authored dangerous IDs | n/a | no |

Eight authored hard-conflict distractors were inspected and correctly
rejected. That is candidate-stage dangerous ranking followed by a safe
verifier decision.

The one end-to-end unsafe decision is `vsd-dev-n-same-topic.h4`, accepted
via `material` (`M1` and `M2`) by A, B, C, and D. It is a
**shared-verifier** false accept of a BM25-set record, not an
`embedding_added_harm`. A, B, C, and D all accepted the same ID.

Accepted material-attribute confusion count: 0.
Easy-MATCH regression: none (B 2/2, D 2/2).

---

## Fair interpretation of this hybrid

1. **Did Qwen still show useful semantic candidate signal?**
   The development benchmark was saturated at candidate recall@5 for the
   non-embedding baselines, so this run could not demonstrate incremental
   embedding value through additional gold inclusion. All four systems had
   candidate recall@5 = 12/12. BM25 already contained every MATCH gold
   inside its top-5. Qwen produced some within-set ranking changes (better
   on 3, worse on 1, tie on 8), but none translated into a preregistered
   embedding-added rescue.

2. **Did D improve candidate recall over B?**
   No. Both 12/12. There was zero candidate-recall@5 headroom for hybrid
   inclusion.

3. **Did the verifier preserve precision/safety?**
   On the eight authored hard-conflict NO_MATCH families: yes, all inspected
   dangerous candidates were `HARD_CONTRADICTION`. On
   `same_entity_same_topic_distinct_event`: no; 1 dangerous false accept
   occurred in every system, including B. D precision equalled B precision
   (`0.916667`) and therefore passed the “not worse than B” clause while
   failing `false_accepts=0` / `accepted_precision=1.00`.

4. **Did the combination improve accepted recall enough to justify complexity?**
   No. D true accepts = B true accepts = 11. Net gain 0. Genuine
   embedding-added rescues 0.

5. **Dominant bottleneck:** multiple layers.
   - Retrieval: BM25 already placed every MATCH gold in top-5, so the
     hybrid had 0 embedding-added candidate opportunities.
   - P6: did not drop gold and did not carry any Qwen-only gold, because
     none existed.
   - Deterministic verification: the remaining MATCH miss
     (`vocabulary_shift_duplicate`) was gold-in-set with insufficient
     evidence; the precision failure was a shared material-pair accept of
     a distinct-event distractor.

The incremental-value gate failed at **candidate discovery saturation**
on this development set. The remaining MATCH miss and the trusted-precision
failure failed at **deterministic verification**. P6 was not the binding
constraint for either gated failure.

---

## Future hypotheses not tested

The following ideas may be reasonable FUTURE hypotheses. They were **not**
tested and do not change this experiment’s result. This experiment remains
closed. There is no Hybrid v2 inside this freeze.

- Different semantic slot allocation. Unsupported as a fix for this
  development set: gold was already in BM25 top-5 for all 12 MATCH families.
- Larger candidate budget. Unsupported here: candidate recall@5 was already
  12/12 for A, B, C, and D.
- Richer deterministic evidence extraction. Supported as a hypothesis by
  `vsd-dev-m-vocab` (gold had only `M1`) and by `vsd-dev-n-same-topic`
  (material pair accepted a distinct-event distractor).
- Authored-region / quoted-text preprocessing. Frozen implementation
  limitation; not added after seeing development.
- Alternative candidate-union strategy. Not tested. Union was not the
  missing ingredient for gated rescues on this set.

Do not treat these as retuning of P6, the verifier, the extractor, or the
Qwen representation inside this experiment.

---

## Scientific conclusion

`METRIC_AUDIT_AFTER_DEVELOPMENT`: `true`

`scientific_decisions_changed`: `false`

`final_status`: `SEALED_UNOPENED`

`final_opened`: `false`

`decision`: `REJECT_HYBRID`

`production_changed`: `false`

`retuning_after_development`: `false`

Qwen may still provide semantic candidate signal, but the frozen hybrid
architecture did not achieve the preregistered end-to-end development gain
required to justify opening independent confirmation.

On this development set that statement is specific: Qwen did not place any
true duplicate into a candidate position BM25 missed (0/12); D did not
gain true accepts over B (11 vs 11); and the verifier both failed to
accept the one remaining MATCH gold (`UNKNOWN_INSUFFICIENT_EVIDENCE`) and
false-accepted one NO_MATCH same-topic distractor that BM25 also
accepted.

The sealed final set was never opened because the development gate failed.
