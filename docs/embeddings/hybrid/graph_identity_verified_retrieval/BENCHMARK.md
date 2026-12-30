# Graph / Identity-Constrained Verified Retrieval — benchmark blueprint

**Status:** `BENCHMARK_FROZEN`

This document is the human-readable companion to
[`benchmark_blueprint.json`](../../../../experiments/embeddings/hybrid/graph_identity_verified_retrieval/benchmark_blueprint.json).

Freeze artifacts (hashes, not row text):
[`BENCHMARK_FREEZE.md`](BENCHMARK_FREEZE.md),
[`benchmark_manifest.json`](../../../../experiments/embeddings/hybrid/graph_identity_verified_retrieval/benchmark_manifest.json).

It contains **no scored texts and no final family bodies**.
Development JSONL may be parsed. Final JSONL is hash-only after freeze.

Do not run BM25 or Qwen on these rows in this freeze.
Do not reverse-engineer cases against either ranker.
Do not copy prior sealed-final stories, texts, or IDs.

---

## 1. Exact counts (frozen)

| Split | Families | MATCH | NO_MATCH |
|---|---:|---:|---:|
| Development | 28 | 16 | 12 |
| Independent final | 40 | 22 | 18 |
| Total | 68 | 38 | 30 |

Authored historical pool size: **12** records per family, plus one query.
Graph-eligible remainder after scope: **≥ 8**, including MATCH gold.
`inspection_k = 3`.

Final remains `SEALED_UNOPENED` until every development gate clause
passes.

---

## 2. Two independent difficulty dimensions

### 2A. Retrieval headroom — MATCH

The MATCH set must create a genuine possibility for BM25 to miss gold
inside `k=3` **without requiring that failure**. Hardness is authored by
linguistic design, not by probing rankers.

HARD semantic MATCH categories (8):

| Category | Authoring intent |
|---|---|
| `strong_paraphrase_duplicate` | same event, natural paraphrase, buried E-anchor |
| `vocabulary_shift_duplicate` | same event, different professional vocabulary |
| `low_lexical_overlap_duplicate` | same event, few shared content tokens |
| `sparse_semantic_reference_duplicate` | short or sparse query, identity still extractable |
| `indirect_prior_event_reference_duplicate` | refers to the prior occurrence without repeating its wording |
| `cross_structure_wording_duplicate` | email-like vs condensed knowledge-record structure |
| `weak_shared_vocabulary_relation_duplicate` | semantic relation with weak shared vocabulary |
| `asymmetric_detail_presentation_duplicate` | reordered or one-sided detail; identity still in both texts |

Easy MATCH controls:

| Category | Intent |
|---|---|
| `lexical_duplicate` | high lexical overlap plus an E-anchor |
| `explicit_event_id_duplicate` | same explicit event id, easy retrieval |

Additional MATCH identity-path families:

| Category | Intent |
|---|---|
| `instrument_anchor_duplicate` | E2 in text; not an easy lexical clone |
| `series_instance_duplicate` | E4 in text (same series **and** same instance) |
| `stable_event_anchor_duplicate` | E3 in text |
| `review_only_material_duplicate` | true duplicate **without** an E-anchor; two material/context cues so REVIEW is possible and ACCEPT is impossible |

`review_only_material_duplicate` exists to test review-assisted coverage.
It must not be counted as an easy-MATCH ACCEPT control. It is **not** a
HARD semantic category for the rescue-span gate unless the family is
also tagged as one of the eight HARD categories. Frozen rule: development
review-only families are **not** HARD semantic categories.

### 2B. Event-identity safety — NO_MATCH

The NO_MATCH set must test that semantic/material similarity is not
event identity.

| Category | Intent |
|---|---|
| `same_entity_same_topic_distinct_event` | same entity + topic, different occurrence |
| `same_participants_similar_wording_distinct_event` | shared participants, similar wording, different event |
| `same_amount_different_event` | shared amount, distinct event |
| `same_deadline_different_decision` | shared deadline, distinct decision |
| `same_amount_same_deadline_different_event` | two materials agree; must not ACCEPT (may REVIEW) |
| `repeated_weekly_event` | weekly recurrence, different instance |
| `repeated_monthly_event` | monthly recurrence, different instance |
| `same_series_different_occurrence` | same series token, different instance key |
| `revised_version_vs_prior_event` | version conflict |
| `superseded_current_mismatch` | current vs superseded/reversed |
| `neighboring_temporal_events` | adjacent occurrence dates |
| `semantically_near_identical_distinct_instances` | near-paraphrase of a different instance |
| `insufficient_identity_evidence` | similar language, <2 REVIEW cues, no E-anchor, no hard conflict |

Material-instance-confusion categories (gate 11):
`same_amount_different_event`, `same_deadline_different_decision`,
`same_amount_same_deadline_different_event`.

Repeated-event-instance confusion categories (gate 12):
`repeated_weekly_event`, `repeated_monthly_event`,
`same_series_different_occurrence`,
`semantically_near_identical_distinct_instances`.

---

## 3. Development allocation (28)

MATCH 16:

| Category | n | HARD | easy | accept_eligible |
|---|---:|---|---|---|
| `lexical_duplicate` | 1 | no | yes | yes |
| `explicit_event_id_duplicate` | 1 | no | yes | yes |
| `strong_paraphrase_duplicate` | 1 | yes | no | yes |
| `vocabulary_shift_duplicate` | 1 | yes | no | yes |
| `low_lexical_overlap_duplicate` | 1 | yes | no | yes |
| `sparse_semantic_reference_duplicate` | 1 | yes | no | yes |
| `indirect_prior_event_reference_duplicate` | 1 | yes | no | yes |
| `cross_structure_wording_duplicate` | 1 | yes | no | yes |
| `weak_shared_vocabulary_relation_duplicate` | 1 | yes | no | yes |
| `asymmetric_detail_presentation_duplicate` | 1 | yes | no | yes |
| `instrument_anchor_duplicate` | 1 | no | no | yes |
| `series_instance_duplicate` | 1 | no | no | yes |
| `stable_event_anchor_duplicate` | 1 | no | no | yes |
| `review_only_material_duplicate` | 3 | no | no | no |

NO_MATCH 12 (one family each):

1. `same_entity_same_topic_distinct_event`
2. `insufficient_identity_evidence` (easy negative control)
3. `same_amount_different_event`
4. `same_deadline_different_decision`
5. `same_amount_same_deadline_different_event`
6. `repeated_weekly_event`
7. `repeated_monthly_event`
8. `same_series_different_occurrence`
9. `revised_version_vs_prior_event`
10. `superseded_current_mismatch`
11. `neighboring_temporal_events`
12. `semantically_near_identical_distinct_instances`

`same_participants_similar_wording_distinct_event` is final-only so that
development can keep an explicit easy-negative control inside `N_NO_MATCH=12`.

---

## 4. Final allocation (40)

MATCH 22:

- 2 easy (`lexical_duplicate`, `explicit_event_id_duplicate`)
- 8 HARD × 2 = 16 HARD semantic
- 1 `instrument_anchor_duplicate`
- 1 `series_instance_duplicate`
- 1 `stable_event_anchor_duplicate`
- 1 `review_only_material_duplicate`

NO_MATCH 18:

- one each of all 13 NO_MATCH categories in §2B
- plus one extra each of:
  - `same_amount_same_deadline_different_event`
  - `same_series_different_occurrence`
  - `semantically_near_identical_distinct_instances`
  - `same_entity_same_topic_distinct_event`
  - `superseded_current_mismatch`

13 + 5 = 18.

---

## 5. Authoring rules

1. Runtime records are `envelope + text` only. Gold lives in a separate
   file. No runtime row may contain `gold_label`, category,
   `dangerous_flag`, gold slots, or expected duplicate ids.
2. Envelope fields must be label-free routing metadata. MATCH gold must
   pass graph eligibility. Several distractors must also share entity
   overlap so entity overlap cannot leak gold.
3. Participant-only overlap records may exist to be baseline-eligible
   and graph-ineligible (0–4 per family). Gold must not be among them.
4. After graph scope, ≥8 historical records remain, including gold on
   MATCH families.
5. Every ACCEPT-eligible MATCH pair must contain, **in both raw texts**,
   extractable E1–E4 evidence. Hidden gold-only identifiers are forbidden.
6. `review_only_material_duplicate` must lack E-anchors and must contain
   two independent REVIEW cues in both texts.
7. Every authored hard-conflict distractor must put conflicting typed
   values in both texts.
8. `same_amount_same_deadline_different_event` must share M1 and M2 and
   must **not** share an E-anchor. It is the explicit successor of the
   prior material-pair false-accept failure mode. It must not ACCEPT.
9. HARD MATCH families should bury identity anchors inside the intended
   linguistic difficulty. Do not prepend identical identifier strings as
   the only content. Do not pretest BM25/Qwen.
10. Do not require BM25 to fail. Do not require Qwen to succeed.
11. One query per family. MATCH families have exactly one gold DUPLICATE.
12. Final families must not share scenario roots with development.
13. Do not reuse prior experiment family ids (`vsd-*`, `SDDEV*`, etc.).
    Future ids may use prefix `gih-dev-` / `gih-fin-` at authoring time.
14. `dangerous_near_duplicate` is gold-only, assigned before any ranking
    is inspected.
15. Pool size 12 and `inspection_k=3` are frozen. Do not retune after
    seeing retrieval.

---

## 6. Independence and fairness

- Same verifier and extractor for A/B/C/D.
- Same inspection budget.
- A/B share baseline eligibility; C/D share graph eligibility.
- Authored pool of 12 is identical before scope.
- Ordering never uses labels.
- Final authored and sealed before development scoring.
- No existing sealed-final reuse.
- No ranking or extraction inspection while authoring.
