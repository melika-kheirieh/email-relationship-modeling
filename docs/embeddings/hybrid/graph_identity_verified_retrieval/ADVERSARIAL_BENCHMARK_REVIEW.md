# Graph Identity Hybrid — adversarial benchmark review

**Status:** `BENCHMARK_REVIEWED_PRE_FREEZE`

This review inspects authored development families and structural final
counts. It does **not** run BM25, Qwen, the frozen verifier, or systems
A/B/C/D. It does not import frozen `src` to tune wording.

Final family **text** is not quoted here. After freeze, final JSONL is
hash-only.

## 1. What was checked

- Exact split counts (development 28 = 16 MATCH + 12 NO_MATCH; final 40
  = 22 MATCH + 18 NO_MATCH) and blueprint category allocations.
- Runtime schema: envelope + text only; no gold keys.
- Candidate ids `{family_id}-c01`…`c12` in record_id order; incoming
  `{family_id}-q`.
- MATCH gold and NO_MATCH primary dangerous positions match the
  predetermined P22 §15 schedule (not a `c01` convention).
- Dangerous membership: one close distractor per NO_MATCH family from
  authored safety meaning; no extras added to shape the histogram.
- Graph remainder ≥ 8; gold never graph-ineligible; ≥ 6 entity-overlap
  distractors; exactly two scheduled graph-ineligible slots.
- ACCEPT MATCH: E-anchor surface cues in both incoming and gold texts.
- `review_only_material_duplicate`: no E-anchor surface cues; two
  independent REVIEW cue types (M1+M2, M3+M5, or THREAD+REFS).
- Hard-conflict NO_MATCH: conflicting typed values in both texts
  (X3/X4/X5/X10 as allocated).
- `same_amount_same_deadline_different_event`: shared amount and
  deadline, no E-anchor.
- Forbidden implementation-fixture identifiers absent.
- Development vs final: disjoint organizations, 2025 vs 2024 dates,
  disjoint `scenario_root` strings; final is not a rename/date-shift of
  development.

## 2. Findings

No frozen-contract violation was found that would require stopping or
changing protocol, blueprint, or implementation.

Residual risks (already frozen, not patched):

- Extractor treats `RecordEnvelope.text` as current body; quoted history
  inside text would still extract. Authored rows do not plant forwarded
  blocks.
- Deadline cue `by` remains a word cue. Authored deadlines use `due`.
- Histogram of dangerous slots is a diagnostic. Development primaries
  visit each of `c01`–`c12` once because each NO_MATCH family has exactly
  one dangerous member and the primary schedule is balanced. Membership
  was not adjusted to obtain that shape.

## 3. Permitted pre-freeze fixes applied

None. No scientific rewriting after this review.

## 4. Execution guards

`MODEL_EXECUTED=false`. `QWEN_EXECUTED=false`.
`BM25_EXECUTED_ON_NEW_BENCHMARK=false`. Systems A/B/C/D not executed.
Development and final not scored.
