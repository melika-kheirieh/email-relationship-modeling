# Evidence Retrieval v1 — dataset

Entirely new fictional professional-email scenarios. No private email. No
sealed semantic-decision examples. No paraphrases of them. Authored **before**
any BM25 or embedding development metrics were inspected.

## Sizes

| Artifact | Count |
|---|---|
| Shared corpus | 125 |
| Query families | 28 |
| Development families | 10 |
| Final families | 18 |

One shared corpus. Not tiny per-query corpora.

## Relevance

A corpus item is **RELEVANT** when it contains evidence or context about the
same underlying issue, decision, event, commitment, unresolved matter, or
relationship context that would help interpret the current email.

Relevance is **not** same act, same sentiment, same sender/recipient, same
vocabulary, or same broad topic.

Labels: `RELEVANT`, `IRRELEVANT`, `AMBIGUOUS`. Uncertain evidence is not forced
into a binary label. Primary metrics use only `RELEVANT` as positive.
`AMBIGUOUS` ranks are reported separately. Multi-relevance families label every
genuinely useful item `RELEVANT`.

## Categories

Every family is tagged with one of:

`lexical_easy`, `paraphrase`, `vocabulary_shift`, `indirect_reference`,
`same_entity_wrong_event`, `same_topic_wrong_decision`,
`same_act_wrong_subject`, `semantically_close_hard_negative`,
`multi_relevance`, `sparse_context`.

Development covers all ten categories (one family each). Final repeats hard
categories independently.

## Hard negatives

Mandatory in every family. Patterns include: same project / different
milestone; same participant / different issue; same approval language /
different decision; same pricing terms / different contract; same deadline
language / different deliverable; same complaint vocabulary / different
incident; same meeting reference / wrong event.

Topic matching is not sufficient.

## Family independence

No development/final `root_id` overlap. No family is a renamed, synonym-swapped,
translated, or templated duplicate of another. Prospective audit:
[`families.json`](../../../../experiments/embeddings/candidate_generation/evidence_retrieval/data/families.json)
`audit` object.

## Files

| File | Role |
|---|---|
| `corpus.jsonl` | shared prior-email evidence snippets |
| `development.jsonl` | development queries |
| `final.jsonl` | final queries (schema-visible, unscored) |
| `relevance.jsonl` | labeled pairs including hard negatives and AMBIGUOUS |
| `families.json` | family map, categories, independence audit |

Final queries exist so the complete benchmark could be frozen before scoring.
They must not be ranked in this task.
