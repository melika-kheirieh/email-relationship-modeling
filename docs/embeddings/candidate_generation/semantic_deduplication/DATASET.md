# Semantic Deduplication v1 dataset

All 36 families, labels, pools, and dangerous-near-duplicate flags were
authored before any development ranking was inspected. Final remains
`SEALED_UNOPENED`.

## Duplicate / distinct / ambiguous

`DUPLICATE`: both records describe the SAME underlying event, decision,
commitment, or fact, even if wording, format, compression, or perspective
differs.

`DISTINCT`: the records describe materially different events/facts. This
includes same entity / different event, same topic / different decision,
same decision type / different instance, different date, amount, percentage,
or version, superseded versus later replacement, reversal versus original,
and a repeated event occurring twice.

`AMBIGUOUS`: available evidence is insufficient to establish same-event
identity. Ambiguous cases are not forced into DUPLICATE or DISTINCT and are
not treated as relevant.

## MATCH / NO-MATCH

A MATCH family has at least one DUPLICATE in the frozen pool.

A NO-MATCH control family has zero DUPLICATE records. All candidates are
DISTINCT or AMBIGUOUS. Dedup candidate systems must not be evaluated only
on cases where a duplicate is guaranteed to exist.

## Scale and categories

Exactly 36 independent scenario families.

| Split | Families | MATCH | NO-MATCH |
|---|---|---|---|
| Development | 12 | 9 | 3 |
| Final | 24 | 18 | 6 |

One development family per category. Two independent final families per
category. No development/final root overlap.

Categories:

1. `lexical_duplicate` — MATCH, substantial lexical overlap
2. `paraphrase_duplicate` — MATCH, natural rewording
3. `vocabulary_shift_duplicate` — MATCH, different terminology
4. `sparse_duplicate` — MATCH, short incoming record
5. `cross_structure_duplicate` — MATCH, email-like vs knowledge summary
6. `detail_asymmetry_duplicate` — MATCH, extra non-identity detail
7. `temporal_reexpression_duplicate` — MATCH, equivalent dates only
8. `same_entity_same_topic_distinct_event` — hard MATCH
9. `same_decision_type_wrong_instance` — hard MATCH
10. `same_entity_no_duplicate` — NO-MATCH control
11. `numerical_near_duplicate_no_match` — NO-MATCH control
12. `superseded_or_reversal_no_match` — NO-MATCH control

HARD MATCH categories for the genuine-win breadth clause:

`vocabulary_shift_duplicate`, `sparse_duplicate`,
`cross_structure_duplicate`, `detail_asymmetry_duplicate`,
`temporal_reexpression_duplicate`,
`same_entity_same_topic_distinct_event`,
`same_decision_type_wrong_instance`.

## Deterministic pools

Every family has 8–16 candidates (this freeze: 11 each; median 11).

Membership uses explicit metadata only, never embeddings, BM25, gold
labels, category, or hidden semantic interpretation:

same `organization_id` AND same `account_id` AND non-empty overlap of the
union of `entity_ids` and `participant_ids` AND `event_date` inside the
query window `[t_min, t_max]` AND the incoming record itself is excluded.

BM25, Qwen, and RRF use the exact same frozen pool.

## Dangerous near duplicates

`dangerous_near_duplicate` is authored on DISTINCT candidates before
scoring. It never affects ranking or pool membership. It exists for
failure analysis of unsafe-merge pressure.

## Numerical / version safety

Families involving amount, percentage, quantity, version, date/deadline,
instance number, or superseded/reversal status are flagged for explicit
confusion reporting. High aggregate retrieval quality must not hide these
failures.

## Independence

Scenario roots and texts are new. They are not reused or paraphrased from
semantic-decision, Evidence Retrieval, Semantic Linking, lockbox, v3
confirmation, or public calibration datasets. General failure patterns may
inform design; specific stories must not.

## Freeze process

Author records, queries, labels, pools, families, and the pool rule. Then
freeze instruction, representation, BM25, RRF, metrics, genuine-win rule,
bootstrap, and both gates. Compute SHA-256 for every canonical frozen
artifact. Only then may DEVELOPMENT be scored. Final stays sealed.
