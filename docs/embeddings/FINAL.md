# Embedding Evaluation

Program status: `CLOSED_NO_INTEGRATION`

## Reviewer summary

### Why this evaluation was run

Following technical-review feedback about semantic understanding, embeddings
were evaluated in a controlled post-review program. The question was not
whether embeddings work in general, but whether a bounded embedding role could
meet reliability or incremental-value requirements without weakening the
pipeline's evidence-gated decision boundaries.

### What was tested and what decided the outcome

| Stage | What was tested | Decisive result | Decision |
|---|---|---|---|
| Semantic decision | Prototype margin, encoder comparison, and a linear probe | Semantic signal existed, but independent decision reliability did not hold. The linear probe's macro precision fell from 0.9286 on development OOF to 0.4048 on sealed confirmation; `REQUEST` was 0/5 on confirmation. | Do not integrate embedding-based trusted semantic decisions. |
| Candidate generation | Evidence retrieval, semantic linking, and semantic deduplication | Some aggregate or case-level semantic gains appeared, but the preregistered development gates were not passed. Their finals remained unopened. | Do not integrate the tested candidate-generation designs. |
| Verified hybrid | Verified semantic deduplication and graph identity verified retrieval | Deterministic verification could preserve useful safety/review behavior, but no incremental system value was established. In the later graph-identity development benchmark, BM25 already ranked every MATCH gold at rank 1, so graph/semantic incremental value was zero. | Keep the existing deterministic production path; do not integrate the tested graph/embedding hybrids. |

### Why production did not change

- Production remains deterministic, offline, and evidence-gated.
- Embeddings and graph retrieval are not imported by production and are not
  production dependencies.
- The tested designs did not establish enough independent reliability or
  incremental value to justify integration.
- This conclusion is about the **tested designs**, not embeddings in general.

The sections below preserve the full experimental record and optional evidence
trail. They are not required reading for the program-level decision.

## Architectural question

Where should embeddings sit in an evidence-first email knowledge pipeline?

This file is the program-level synthesis. It does not replace historical
experiment closeouts.

## Sequence

1. Semantic-decision experiments established representation-level signal but
   insufficient trusted decision reliability.
2. Candidate-generation experiments tested Evidence Retrieval, Semantic
   Linking, and Semantic Deduplication. All failed their development gates
   with finals unopened.
3. The system-level question was then revised: embeddings should be tested
   in their candidate-generation role inside a deterministic verified
   architecture.
4. Verified Semantic Deduplication v1 tested embeddings as bounded candidate
   generation under deterministic verification. Development failed. Final
   remained sealed.
5. That first Hybrid run exposed two important limitations on its own
   development benchmark: BM25 top-5 candidate inclusion was saturated, and
   the shared material-evidence verifier allowed a dangerous false accept.
6. A new independent Graph Identity Verified Retrieval v1 experiment was
   then preregistered rather than retuning the old experiment. It changed
   the scientific setup in advance: `inspection_k=3`, graph/identity
   eligibility, a semantic reserved-slot discovery policy, a
   contradiction-first verifier, material agreement not authorizing ACCEPT,
   and an independent sealed final.
7. On that new development benchmark, BM25 already ranked every MATCH gold
   at rank 1. Systems A/B/C/D had identical trusted outcome counts. Safety
   and review-burden clauses passed. Incremental graph/semantic value was
   zero.
8. The preregistered incremental-value gate therefore failed. Decision:
   `REJECT_GRAPH_IDENTITY_HYBRID`. Independent final remained
   `SEALED_UNOPENED`.
9. The embedding evaluation program is closed: no production integration is
   justified, and no further embedding experiment is currently planned.

That sequence is scientific iteration, not a contradiction of the earlier
closeouts.

## Semantic Decision

Embedding representation contributes directly to a trusted semantic label.

Historical evidence: the tested historical v1/v2/v3 designs were not reliable
enough for integration.

| Track | Historical version | Result |
|---|---|---|
| [01 Prototype Margin](semantic_decision/01_prototype_margin/EXPERIMENT.md) | v1 | **REJECT** tested candidate; representation **INCONCLUSIVE** |
| [02 Encoder Comparison](semantic_decision/02_encoder_comparison/PHASE_C.md) | v2 | all three **DROP** |
| [03 Linear Probe](semantic_decision/03_linear_probe/FINAL.md) | v3 | **REJECT** after sealed confirmation |

Canonical historical closeout:
[`semantic_decision/FINAL.md`](semantic_decision/FINAL.md),
[`experiments/embeddings/semantic_decision/FINAL.json`](../../experiments/embeddings/semantic_decision/FINAL.json).

Conclusion: the tested semantic-decision designs should not be integrated.

Representation-level semantic signal existed, especially with
`Qwen3-Embedding-0.6B`, but held-out decision reliability was insufficient.

A generic claim that “embeddings do not work” is not established.

## Candidate Generation

Embedding proposes semantically relevant candidates. Evidence / identity /
temporal / deterministic validation retains authority.

Evidence Retrieval showed aggregate Qwen signal relative to BM25 but
insufficient genuine semantic-win breadth. Semantic Linking showed
meaningful aggregate signal and two genuine development wins, but failed
its preregistered development gate. Semantic Deduplication showed
meaningful aggregate MATCH signal over BM25, including MRR and pairwise
preference, but failed Recall floors, genuine-win breadth, and NO-MATCH
safety. All three finals remain unopened. This does not disprove the
candidate-generation hypothesis.

| Track | Status |
|---|---|
| [Evidence Retrieval](candidate_generation/evidence_retrieval/FINAL.md) | CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED |
| [Semantic Linking](candidate_generation/semantic_linking/FINAL.md) | CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED |
| [Semantic Deduplication](candidate_generation/semantic_deduplication/FINAL.md) | CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED |

See [`candidate_generation/README.md`](candidate_generation/README.md).

## Hybrid Verification

Could semantic candidate generation add incremental end-to-end duplicate
recall / coverage when deterministic evidence verification retains trusted
decision authority?

Hybrid is an architecture validation, not a third embedding representation
role. Embedding / BM25 ranking proposed inspected candidates only. A frozen
deterministic verifier issued ACCEPT / REJECT / ABSTAIN / REVIEW.

Two independent Hybrid experiments were executed. They are not a controlled
cross-experiment comparison.

### Verified Semantic Deduplication v1

On development, BM25 candidate recall@5 was already saturated at 12/12.
Qwen changed within-top-5 ordering in some cases, but added zero gold
candidates that BM25 missed. Hybrid produced zero embedding-added rescues
and no true-accept gain of D over B. All four systems shared one dangerous
false accept via the material `M1+M2` path. One MATCH gold was inspected
and then abstained under `UNKNOWN_INSUFFICIENT_EVIDENCE`. The development
gate failed. Final remained `SEALED_UNOPENED`. Decision: `REJECT_HYBRID`.

The development benchmark had no top-5 inclusion headroom over BM25, so this
run could not demonstrate incremental embedding value through additional
candidate inclusion.

Canonical closeout:
[`hybrid/verified_semantic_deduplication/FINAL.md`](hybrid/verified_semantic_deduplication/FINAL.md),
[`experiments/embeddings/hybrid/verified_semantic_deduplication/FINAL.json`](../../experiments/embeddings/hybrid/verified_semantic_deduplication/FINAL.json).

### Graph Identity Verified Retrieval v1

A later independent experiment, preregistered rather than a retune of
Verified Semantic Deduplication v1. Frozen setup differences included
`inspection_k=3`, graph/identity-constrained eligibility, a semantic
reserved-slot policy, and a contradiction-first verifier in which material
agreement could not authorize ACCEPT.

**Safety / review on development (N=28, MATCH=16, NO_MATCH=12), system D:**

- auto-accept false positives = 0
- dangerous auto false accepts = 0
- auto-accept true positives = 13/16 MATCH
- remaining 3 MATCH correctly routed to REVIEW
- review-assisted recall = 16/16
- review burden = 4/28
- useful review precision = 0.75

Those relevant safety and review-burden clauses passed.

**Incremental-value outcome: FAIL**

- semantic_added_useful_rescue = 0
- GRAPH_ADDED_VALUE_C_vs_A = 0 and GRAPH_ADDED_VALUE_D_vs_B = 0
- D_vs_A_incremental_value = 0
- D_vs_C_semantic_incremental_value = 0

Primary reason: BM25 already ranked every development MATCH gold at rank 1
inside `inspection_k=3` for both baseline and graph scopes. A/B/C/D had
identical trusted outcome counts. Semantic reserved slots changed some
inspected distractors, but gold was already inspectable without them, so
frozen attribution recorded no incremental graph/semantic end-to-end value.

The new preregistered contradiction-first design avoided dangerous trusted
false accepts on its development benchmark, while the incremental-value gate
still failed. That is a separate-benchmark observation, not a controlled
claim that the new verifier is superior to the earlier Hybrid verifier.

Decision: `REJECT_GRAPH_IDENTITY_HYBRID`. Independent final remained
`SEALED_UNOPENED`.

On this frozen development benchmark and architecture, BM25 already
saturated the relevant MATCH retrieval position, so the graph/semantic
candidate-generation additions produced no preregistered incremental
end-to-end value. The contradiction-first verifier produced strong safety
behavior on this development benchmark, but that alone did not justify
graph/embedding integration because incremental system value was zero.

Canonical closeout:
[`hybrid/graph_identity_verified_retrieval/FINAL.md`](hybrid/graph_identity_verified_retrieval/FINAL.md),
[`experiments/embeddings/hybrid/graph_identity_verified_retrieval/FINAL.json`](../../experiments/embeddings/hybrid/graph_identity_verified_retrieval/FINAL.json).

## Synthesis

Five findings, from tested designs:

1. **Representation signal.** Frozen multilingual embeddings, especially
   Qwen, demonstrated meaningful semantic structure / signal in multiple
   experiments.
2. **Trusted semantic decision.** Tested embedding-based decision designs
   were not reliable enough for trusted production decisions.
3. **Candidate generation.** Retrieval / linking / dedup experiments showed
   some aggregate or case-level semantic improvements but insufficient
   breadth, reliability, or safety to pass their preregistered development
   gates.
4. **Verified Semantic Deduplication v1.** The first bounded Hybrid
   experiment used embeddings only for candidate generation while
   deterministic verification retained authority. It did not establish
   incremental value on development and also exposed a verifier safety
   failure on that benchmark. Final remained unopened.
5. **Graph Identity Verified Retrieval v1.** The later independent Hybrid
   experiment used a new frozen setup. The preregistered contradiction-first
   design avoided dangerous trusted false accepts on its development
   benchmark, but still established zero incremental graph/semantic value
   because BM25 already saturated the development MATCH retrieval problem.
   Final remained unopened.

Frozen embeddings showed meaningful semantic signal in several experiments,
but none of the tested decision, candidate-generation, or verified-hybrid
designs established sufficient incremental end-to-end value and reliability
to justify production integration.

This conclusion is about **tested designs**, not embeddings in general.

Program status: `CLOSED_NO_INTEGRATION`. No further embedding experiment is
currently planned.

## Current Architecture Recommendation

Trusted communicative-act decisions: deterministic / evidence-gated.

**KEEP** the current deterministic production path.

**DO NOT INTEGRATE** historical 01/02/03 semantic-decision candidates.

**DO NOT INTEGRATE** Evidence Retrieval v1. Final remains `SEALED_UNOPENED`.

**DO NOT INTEGRATE** Semantic Linking v1. Final remains `SEALED_UNOPENED`.

**DO NOT INTEGRATE** Semantic Deduplication v1. Final remains `SEALED_UNOPENED`.

**DO NOT INTEGRATE** Hybrid Verified Semantic Deduplication v1. Final remains
`SEALED_UNOPENED`.

**DO NOT INTEGRATE** Graph Identity Verified Retrieval v1. Development gate
failed on incremental-value clauses. Independent final remains
`SEALED_UNOPENED`.

No production code changed. No further embedding experiment is currently
planned.

Runtime/portability (not a scientific sub-experiment):
[`PORTABILITY.md`](PORTABILITY.md).
