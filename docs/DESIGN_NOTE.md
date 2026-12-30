# Design Note

This note was written for the original evaluation. "The supplied corpus", "the
challenge" and "public labels" refer to that specification and dataset, which are
not redistributed; see [`CONTRACTS.md`](CONTRACTS.md) and
[`DATASET.md`](../DATASET.md).

## 1. Same-party boundary

I model identity from concrete address occurrences first, then resolve those occurrences into canonical parties.

A hard `SAME_PARTY` merge is deliberately precision-first. The current resolver requires the same organisation, two `PERSON` surfaces in the same email domain, one stable current-message signature identity on each surface, and exact agreement between those normalised signature identities. Display-name similarity alone is never enough for a hard merge.

`ROLE_MAILBOX` is a distinct party rather than a person alias. If a current-message signature identifies one existing human unambiguously, the message keeps the mailbox as `from_party_id` and records the human separately as `on_behalf_of_party_id`.

Automated senders such as no-reply addresses, bounces and out-of-office messages remain distinct non-human parties and are not treated as people.

When evidence suggests an alias but does not justify a hard merge, I preserve it as `POSSIBLE_SAME_PARTY` rather than forcing a decision.

## 2. Evidence hierarchy

I trust evidence according to the claim it is being used to support.

For scope and provenance, `source_ledger.jsonl` is authoritative. Message paths, domains, subjects and reconstructed threads never create or override organisation or workspace scope.

For identity, exact email occurrences and stable signatures from the current authored message are strong evidence. Compatible display names and address/name structure are soft evidence. Body prose is not used as a general identity signal, and quoted or forwarded signatures are rejected because they refer to an earlier author.

For threading, `In-Reply-To` and `References` are evidence rather than truth. Candidate links must also satisfy scope, chronology and participant-continuity checks; otherwise the system falls back conservatively to subject/participant evidence.

For tone, only authored text is evidence. Quoted history, signatures and boilerplate are excluded from scoring evidence.

## 3. Authored-text boundary

MIME selection is deterministic: the first non-attachment `text/plain` part is preferred; if no plain-text part exists, the first `text/html` part is decoded and stripped. Attachment and nested-message subtrees are pruned, and a named part (`filename=` or legacy `name=`) is treated as an attachment even when its disposition is `inline` or absent. For divergent `multipart/alternative`, the plain-text part is used as required by the challenge specification.

Authored-region detection treats the supplied conservative detector as a mandatory floor and adds limited exclusions for clear quote markers, signatures, mobile sign-offs and disclaimers. Evidence offsets always point back to the selected source part, and evidence quotes are exact substrings.

When the boundary is genuinely ambiguous, the implementation prefers to exclude uncertain regions rather than attribute quoted/boilerplate text to the current author. If no defensible authored evidence remains, the tone result is `INSUFFICIENT_EVIDENCE`.

## 4. Tone calibration and drift

The five axes are treated as ordinal rubric judgements rather than latent continuous sentiment dimensions. I calibrated the deterministic rules against the supplied tone rubric and the public labelled sample, using per-axis MAE, off-by-one accuracy, predicted distributions and error inspection. The public labels are used as a calibration benchmark, not as a set of phrases to memorise.

To limit overfitting, changes were made for general error classes—such as multilingual token-boundary errors, negation, social questions or third-party criticism—rather than individual public examples.

For a real client, I would monitor prediction distributions, abstention rates and a small repeatedly adjudicated client-specific sample. Drift would be indicated by sustained distribution shifts or degradation on that stable adjudicated set, and would trigger review/recalibration rather than silent adaptation.

## 5. Abstention

Abstention is semantic, not a generic low-confidence escape hatch.

The pipeline returns `INSUFFICIENT_EVIDENCE` for automated/bounce/out-of-office traffic, when no valid authored evidence span remains, or when authored content is so short and neutral that assigning all five axes would be speculative.

For abstained messages, `tone` is `null`, `acts` is empty, and no tone evidence is emitted.

Ordinary adjacent-value uncertainty is still scored. This distinction matters because the challenge separately penalises dodging scorable messages and over-claiming on unscorable ones.

## 6. Directional profiles, recency and stability

Profiles are keyed by organisation, workspace and ordered party pair. `A -> B` and `B -> A` are independent records.

Only `SCORED` message observations for the exact ordered dyad enter the aggregate, and a scored profile requires at least three scored observations. Provenance contains exactly those message IDs.

Profile aggregation uses bounded timestamp-based recency weighting: when all scored observations have valid timestamps and the dyad spans more than one instant, the oldest observation receives weight `0.5`, the newest `1.0`, and intermediate observations are interpolated linearly using real elapsed time. This makes recent communication more influential without allowing the latest email to dominate the relationship history. If timestamps are missing or the time span is zero, aggregation falls back to uniform weights.

Tone axes and communicative-act prevalence use the recency weights. Stability is reported separately as the unweighted population standard deviation per axis, because it is intended to describe historical variability rather than only recent variability.

Development-only temporal diagnostics may report numeric early/late deltas when
there is enough timestamped longitudinal support. These deltas are descriptive,
not semantic trend labels: the supplied corpus does not establish a validated
effect threshold or enough evidence to distinguish persistent change from
ordinary variation. Production `trend` therefore remains unset rather than
converting weak temporal noise into a narrative claim.

## 7. Enforcing the tone/fact/permission boundary

```mermaid
flowchart TB
    H[Message/header occurrences] --> I[Identity resolution]
    I --> A[CanonicalParty A]
    I --> B[CanonicalParty B]
    H --> P[Participant resolution]
    A --> P
    B --> P
    P --> M[Message interaction / ordered dyad context]
    M --> T[Authored-region evidence]
    T --> O[ToneObservation]
    A --> D[Ordered dyad + org/workspace scope]
    B --> D
    O -->|SCORED tone/acts only| R
    D --> R[DirectionalProfile A -> B]
    A --> E[RelationshipEdge]
    B --> E
    X[Explicit structural predicate + provenance] --> E
```

Canonical identity may accumulate evidence across workspaces within an
organisation, while messages, interaction threads, observations and profiles
remain workspace-scoped. Tone observations depend only on current authored
content and cannot create identity merges, thread links or structural edges.
A relationship edge requires an explicit predicate, two unambiguously resolved
canonical endpoints and source-message provenance; titles, signatures,
frequency, threading, workspace co-membership and tone are not sufficient edge
evidence.

The boundary is structural, not only documented.

Identity resolution, scope propagation, participant resolution, thread reconstruction and audience completeness are computed before tone inference. None of those stages accepts tone values as inputs.

The output validator also rejects tone-bearing keys anywhere in identity/participation outputs, and `quality_report.json` explicitly records that tone was not used in access decisions. Regression tests intentionally inject a tone value into the identity layer and assert that validation fails.

Relationship tone therefore remains a downstream styling/personalisation signal and never becomes identity evidence, factual evidence or permission policy.

## 8. Behaviour at 10 million messages

The current implementation is appropriate for a 402-message take-home corpus, not a 10-million-message production mailbox.

The first limits would be full-corpus in-memory parsing/state, repeated MIME decoding, global identity candidate comparison, full recomputation, and single-process aggregation. I would not solve those limits by adding infrastructure before measuring them.

At larger scale I would:

- partition ingestion and state by tenant/org and workspace;
- stream or batch MIME parsing instead of retaining the entire corpus;
- replace broad identity-pair comparison with bounded candidate generation;
- persist canonical identity and thread state incrementally;
- make profile aggregation incremental and idempotent;
- checkpoint processing and make retries safe;
- parallelise only after profiling whether the dominant bottleneck is CPU, I/O, memory or algorithmic candidate growth.

The same invariants—scope isolation, deterministic IDs, provenance and tone separation—would remain unchanged.

## 9. Before a real client mailbox

The synthetic challenge corpus avoids the hardest production concerns. Before processing real mail I would add explicit privacy, security and governance controls:

- tenant isolation enforced in storage and retrieval, not only in application code;
- encryption in transit and at rest;
- least-privilege access and auditable operator/service access;
- consent and purpose limitation for communication-derived personalisation;
- retention, deletion and correction workflows;
- minimised logging of message content and PII;
- review/rollback paths for high-impact identity merges;
- drift monitoring and periodic client-specific adjudication;
- adversarial handling for spoofed senders, crafted signatures, malicious quoted content and attachment/MIME abuse;
- resource limits and sandboxing for hostile or pathological messages.

I would also validate whether relationship-tone personalisation is appropriate for each client and use case rather than assuming that all available communication history should be persisted or surfaced.

## 10. Identifier stability and evidence limits

Party and thread identifiers are deterministic for a fixed batch, but are not
append-stable. A newly discovered alias can change a `party_id` because the ID
incorporates the address set; a newly added message with a lexically smaller
representative can change a `thread_id`. A production incremental knowledge
graph should use stable surrogate identifiers, separate membership facts,
explicit merge redirects, and lineage/supersession records.

The tone rules contain corpus-relevant multiword cues, but public evaluation
does not establish out-of-sample generalisation. This is a template-overfitting
risk, not proof of leakage. Formality and deference, particularly in Dutch and
the small French subgroup, remain the weakest axes; further rule tuning should
wait for genuinely held-out evaluation or the final lockbox procedure.

A selected evidence span demonstrates source alignment and may support one or
more cues, but it is not necessarily a complete causal explanation of all five
tone axes. Confidence is a deterministic ordinal ranking heuristic, not a
calibrated probability of correctness. The public diagnostic shows weak
separation between high- and medium-risk groups, so confidence is not presented
as calibrated reliability.

`PACKAGE_MANIFEST.sha256` lists the files of this public release.
`tools/check_committed_outputs.py` compares the committed demo outputs with a
fresh run.

## Additional engineering decision: LLM shadow evaluation

The frozen Terra/Sol comparison did not justify runtime integration. A later
separately scoped, one-revision prompt/rubric-alignment diagnostic improved Sol tone
calibration and removed the observed injection failure on the same development
benchmark, but acts performance did not improve, revised Sol still trailed the
deterministic runtime, and the result does not establish out-of-sample
generalization. Production therefore remains deterministic. The detailed
protocol and metrics are recorded in [`docs/EXPERIMENTS.md`](EXPERIMENTS.md).
