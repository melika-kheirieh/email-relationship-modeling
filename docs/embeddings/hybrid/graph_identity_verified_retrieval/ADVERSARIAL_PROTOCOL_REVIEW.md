# Adversarial protocol review — Graph Identity Hybrid v1

**Status:** completed before PROTOCOL FREEZE. All listed fixes are
incorporated in the frozen protocol. Do not reopen as retuning after
scoring.

Reviewers of this document should treat findings as design challenges,
not as license to change frozen numbers later.

---

## Challenge 1 — Does graph scope remove all semantic retrieval headroom?

**Risk:** requiring entity overlap + namespace/series compatibility could
leave 3–4 trivial candidates, so BM25 and Qwen always inspect the same
set at `k=3`.

**Fix:** authored pool remains 12. Graph may remove at most 4
baseline-only distractors. Graph-eligible remainder ≥ 8, including MATCH
gold. Graph does **not** require same thread, same instance, or current
validity. HARD MATCH families stay in-pool with buried E-anchors.
`graph_scope_candidate_reduction` is reported and is not “better if
smaller.”

## Challenge 2 — Does graph scope leak gold-like information?

**Risk:** entity overlap or series fields used only on gold.

**Fix:** envelope fields are label-free. Authoring requires multiple
distractors to share entity overlap. Gold must pass graph eligibility,
but so must ≥7 other records. Constraints do not use gold labels, BM25,
or Qwen. `structural_scope_removed_gold` is gated at 0, which is a
validity check, not a leak.

## Challenge 3 — Can REVIEW become a dumping ground?

**Risk:** every non-ACCEPT candidate goes to REVIEW; review-assisted
recall becomes a spam metric.

**Fix:** REVIEW requires two independent grounded cues from a frozen
list. Cosine/BM25/Jaccard/topic/entity overlap/UNKNOWN are not cues.
Hard contradictions cannot REVIEW. Burden gate: `review_burden(D) ≤ 8/28`,
`useful_review_precision ≥ 0.50`, delta vs A `≤ 4/28`. `+1` REVIEW cannot
pass (`D_vs_A_incremental_value ≥ 3` plus semantic-added minima).

## Challenge 4 — Is contradiction-first verification materially different?

**Risk:** cosmetic rename of Hybrid v1 (`strong ≥ 1 OR material ≥ 2`).

**Fix:** ordered V1 → V2 → V3. Material path **deleted**. Material never
ACCEPT. REVIEW is a new disposition. `series_unresolved` cannot ACCEPT
via series. Walk continues after REVIEW-worthy candidates to hunt ACCEPT.
This is not Hybrid v1 with a new label.

## Challenge 5 — Can material agreement still authorize distinct events?

**Risk:** same amount + same deadline auto-accept, as in prior
`vsd-dev-n-same-topic`.

**Fix:** M1+M2 can REVIEW, never ACCEPT. Dedicated development category
`same_amount_same_deadline_different_event`. Gate:
`material_instance_confusion_accept = 0`.

## Challenge 6 — Is k=3 fair across A/B/C/D?

**Risk:** hybrid inspects more than BM25, or reserved slots steal BM25
coverage unfairly.

**Fix:** all systems `inspection_k = 3`. Hybrid uses 2 BM25 + 1 reserved
semantic-only when a Qwen-only candidate exists; otherwise BM25 top-3.
No system inspects more than A. Challenge to raise k rejected: previous
`k=5` saturated inclusion.

## Challenge 7 — Is the pool large enough relative to k?

**Risk:** pool 8 with k=3 still too easy.

**Fix:** pool **12**, inspect 25% versus previous 62.5%. Graph remainder
≥ 8 still leaves ranking pressure at k=3. Pool size frozen; no post-hoc
enlargement.

## Challenge 8 — Can D vs A measure full architecture value?

**Yes, as a composite.** D vs A mixes graph scope, semantic candidates,
and shared new verifier. Attribution requires secondary contrasts
(§9–12). D vs A is the primary **system** contrast, not a pure semantic
contrast.

## Challenge 9 — Can B vs A attribute semantic contribution?

**Yes.** Same baseline scope, same verifier, same k. Difference is the
reserved semantic slot / hybrid inspected set. Semantic-added definitions
require gold inspectability due to semantic generation/ranking, not
walk-order-only verifier effects.

## Challenge 10 — Can C vs A attribute structural contribution?

**Yes, with a documented confound.** C vs A changes eligibility and Role B
tie-breaks, not the ranker family (both BM25) or verifier. Tie-breaks
only apply after equal retrieval scores, so they are weak. Primary C vs A
effect is pool membership. `GRAPH_ADDED_VALUE_C_vs_A` is defined on
outcome class, not on smaller pools.

## Challenge 11 — Can D vs C isolate semantic contribution inside graph scope?

**Yes.** Same graph pool, same Role B keys, same verifier, same k.
Difference is hybrid semantic reserved slot. Gate requires
`D_vs_C_semantic_incremental_value ≥ 2`.

## Challenge 12 — Could D look better while all gain is graph scope?

**Yes, without a gate.** **Fix:** if every D-vs-A gain is also a C-vs-A
gain and D vs C semantic incremental value is 0, semantic value must not
be claimed. Development clause 6 requires D vs C ≥ 2 useful semantic
rescues.

## Challenge 13 — Could semantic gain actually be verifier-only?

**Risk:** both inspect gold; only D ACCEPTs because walk order differs.

**Fix:** semantic-added auto rescue requires gold became inspectable
because of semantic candidate generation/ranking. If both inspect gold,
it is **not** a semantic-added auto rescue. Verifier is identical across
systems.

## Challenge 14 — Can cases be authored without pretesting retrieval?

**Fix:** explicit prohibition. Linguistic HARD categories define intended
difficulty. Do not run BM25/Qwen while authoring. Do not require BM25
failure. Gold slot indexes in the pool are not ranks.

## Challenge 15 — Are metric denominators explicit?

**Fix:** every named metric in protocol §12 states numerator and
denominator. `review_burden` denominator is all families in the split.
`auto_accept_precision` denominator is all automatic accepts.
`gold_recall_at_k` denominator is `N_MATCH`. Unqualified “coverage” is
forbidden.

## Challenge 16 — Can the development gate pass with a trivial effect?

**Fix:** `D_vs_A_incremental_value ≥ 3`; semantic-added useful rescues
≥ 3 spanning ≥ 2 HARD categories; D vs C ≥ 2; review path requires ≥ 2
review rescues if there is no auto rescue. `+1` REVIEW cannot pass.

## Challenge 17 — Can REVIEW spam create artificial review-assisted recall?

**Fix:** two-cue rule + burden cap 8/28 + precision 0.50 + delta vs A
≤ 4/28. Review-assisted recall is reported but is not a standalone pass
clause.

## Challenge 18 — Does the verifier require real event-identity evidence?

**Fix:** ACCEPT is E1–E4 only. Two matching attributes never ACCEPT.
Envelope series/namespace never ACCEPT. Entity overlap is scope only.

## Challenge 19 — Could UNKNOWN behave like agreement?

**Fix:** UNKNOWN is not contradiction, not ACCEPT support, not a REVIEW
cue. Ambiguous extraction → UNKNOWN.

## Challenge 20 — Could same series but unknown instance be auto-accepted?

**Fix:** E4 requires known equal instance keys. Shared series with
unknown instance is `series_unresolved` and is not an E-anchor. It may
REVIEW only with a second cue. E1–E3 still accept if a true identity
anchor exists; series presence does not cancel a typed event id.

## Challenge 21 — Could repeated occurrences remain unresolved?

**Fix:** known same series + different instance = V1/X3 reject. Dedicated
NO_MATCH categories for weekly, monthly, series-instance, and
near-identical distinct instances. Gate:
`repeated_event_instance_confusion_accept = 0`.

## Challenge 22 — Could superseded and current both be accepted as duplicates?

**Fix:** extracted `current` vs `superseded`/`reversed` is V1/X10.
Superseded records stay **in** the pool (not eligibility-excluded) so the
verifier is tested. Match of validity_state is not identity.

---

## Additional challenges raised during review

### A. Reserved semantic slot = 1 is thin

Accepted limitation of `k=3`. The experiment tests the top Qwen-only
candidate. Raising reserved_max to 2 would leave only 1 BM25 slot and
confound BM25 coverage. Not changed.

### B. RRF

Rejected. Attribution would mix ranks. Reserved slot is label-free and
budget-fair.

### C. Envelope series double-counting

Envelope series is eligibility/tie-break only. S4/E4 is extracted
series+instance. Envelope series cannot ACCEPT.

### D. `review_only_material_duplicate` could inflate review-assisted recall

Limited to 3 development MATCH families. They are not HARD semantic
categories. Semantic-added review rescue still requires the comparison
system not to review-route gold, so these only count if semantic ranking
is what surfaced them.

### E. k=3 challenge (instruction default)

Kept. Previous k=5 / pool 8 saturated MATCH inclusion. Documented.

---

## Disposition

No unresolved scientific ambiguity remains that would block freeze.
Protocol JSON, PROTOCOL.md, and the blueprint must match these fixes.
