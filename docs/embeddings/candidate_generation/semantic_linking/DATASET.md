# Semantic Linking v1 — dataset

Entirely new fictional professional-email **reference-to-event** scenarios.
No private email. No Evidence Retrieval examples. No semantic-decision
examples. No paraphrases of them. Authored and frozen **before** any BM25 or
embedding development ranking was inspected.

This is event identity / reference resolution. It is not generic topical
similarity, communicative-act classification, sentiment matching, or global
search.

## Sizes

| Artifact | Count |
|---|---|
| Historical events | 432 |
| Query families | 36 |
| Development families | 12 |
| Final families | 24 |
| Candidate-pool size | 12 for every query (min 12, median 12, max 12) |

## Scenario design

A query is a current email/reference to a prior event, decision, commitment,
exception, unresolved issue, agreement, or change. Example style: “Can we go
ahead with the exception we discussed?”

The gold label identifies the actual prior event the current reference points
to. Hard negatives are other events that a deterministic filter would still
admit: same account, overlapping participants, plausible dates, related
decision types, superseded versions, nearby timestamps, or nearby amounts.

## Deterministic candidate pools

Pool membership is constructed **without embeddings**. Frozen rule
`same_org_same_account_temporal_window_participant_overlap_v1`:

Event E is eligible for query Q iff all of:

1. `E.organization_id == Q.organization_id`
2. `E.account_id == Q.account_id`
3. `Q.t_min <= E.event_date <= Q.t_max`
4. `participant_ids` overlap is non-empty

Membership does not depend on Qwen similarity, embedding distance, BM25 rank,
gold relevance, or hidden semantic interpretation. Pools were persisted before
scoring. The same frozen pool is used by BM25, Qwen, and RRF. Reconstruction
from the rule must match the frozen file.

Pools are sized like a realistic deterministic filter: 8–20 candidates,
median 10–14. This benchmark uses 12 events per query. Every pool contains at
least one RELEVANT event and multiple contextually plausible hard negatives.
There are no trivial 2–3 candidate pools and no obviously unrelated noise.

## Relevance

A candidate is **RELEVANT** when it contains the prior event, decision,
commitment, or material evidence that the current reference actually points
to.

Relevance is **not** same topic, same organization, same participants, same
sentiment, same communicative act, semantically similar wording, or the same
broad decision type.

Labels: `RELEVANT`, `IRRELEVANT`, `AMBIGUOUS`. Uncertain cases stay
`AMBIGUOUS`; they are not forced into relevant/irrelevant. Primary metrics
treat only `RELEVANT` as positive. `AMBIGUOUS` ranks are reported separately.

For multi-evidence families, every snippet genuinely required for the
reference is `RELEVANT`. Recall and nDCG treat those items as equal binary
gains.

## Categories

Every family is tagged with one of:

`lexical_easy`, `direct_reference`, `indirect_reference`, `sparse_reference`,
`vocabulary_shift`, `same_entity_wrong_event`, `same_project_wrong_decision`,
`superseded_event`, `same_decision_type_wrong_instance`,
`numerical_attribute_hard_negative`, `temporally_close_events`,
`multi_evidence_link`.

Development has one independent family per category. Final has two independent
families per category. HARD categories are every required category except
`lexical_easy` and `direct_reference`.

## Hard negatives

Every family contains serious hard negatives. Required patterns include:

- same entity + same topic + wrong event
- same project + wrong decision
- same participants + different issue
- same decision type + wrong instance
- same language + different date
- same semantic meaning + different amount
- superseded decision / later reversal
- related but causally different event
- same meeting/reference phrase + wrong historical event

The benchmark is designed to punish shallow semantic matching.

## Numerical hard negatives

Families tagged `numerical_attribute_hard_negative` differ primarily by date,
deadline, amount, quantity, percentage, version, or instance number. Scoring
must report whether Qwen ranks the wrong numerical instance above the correct
event. High aggregate metrics must not hide that failure mode.

## Family independence

No development/final `root_id` overlap. Every family has an independent root
scenario. Forbidden pseudo-independence: same scenario with names changed,
synonyms, translation, cosmetic detail changes, or a repeated event template.

Independence notes live on each family in
[`families.json`](../../../../experiments/embeddings/candidate_generation/semantic_linking/data/families.json).

## Split / freeze process

The complete final set was authored and hashed **before** development ranking.
Then freeze:

- events, development, final, relevance, candidate pools, family map
- deterministic pool-construction rule
- instruction, Qwen representation, BM25, RRF, metrics, genuine-win rule
- bootstrap, development opening gate, final KEEP gate

Final status at freeze: `SEALED_UNOPENED`, `final_scored=false`.

## Files

| File | Role |
|---|---|
| `events.jsonl` | historical event / evidence records |
| `development.jsonl` | development queries |
| `final.jsonl` | final queries (schema-visible, unscored) |
| `relevance.jsonl` | labeled query–event pairs |
| `candidate_pools.json` | frozen deterministic pools |
| `families.json` | family map, categories, independence notes |
| `pool_construction_rule.json` | frozen membership rule |

Final queries exist so the complete benchmark could be frozen before scoring.
They must not be ranked in this task.
