# Architecture and Implementation Decisions

**Project:** Email Relationship Modeling  
**Updated through:** Delivery hardening, LLM alignment diagnostics, and documentation audit

**Last updated:** 2026-08-16

This file records decisions that materially affect correctness, uncertainty, provenance, scope, reproducibility, and operational behaviour. It is not a development changelog.

The contracts are summarised in [`CONTRACTS.md`](CONTRACTS.md) and defined by
`schemas/`. "The challenge", "public labels" and "hidden" below refer to the
original evaluation specification and dataset, which are not redistributed.
Metric values are historical.

---

## 1. Ledger scope is authoritative

**Decision**

`data/input/source_ledger.jsonl` is the sole authority for `org_id`, `workspace_id`, source provenance, and mailbox ownership.

File paths, subjects, domains, or inferred threads never create or override scope.

**Why**

The challenge explicitly defines scope as ledger-provided input, not an inference task.

**Implications**

- Message-derived outputs carry the ledger's organisation/workspace scope.
- Thread reconstruction never crosses workspaces.
- Canonical identity is organisation-scoped.
- The same canonical identity may appear in multiple workspaces, but participation and tone remain workspace-scoped.

---

## 2. Identity is occurrence-first and deterministic

**Decision**

Start from concrete `From` / `To` / `Cc` address occurrences, then resolve them into canonical parties.

Occurrence IDs and canonical party IDs are deterministic.

**Why**

Occurrence-level modelling preserves provenance and makes completeness, uniqueness, and merge decisions auditable.

**Implications**

- Every visible address occurrence receives exactly one assignment.
- Canonical parties retain their member occurrence IDs.
- Merge evidence points back to concrete source occurrences.
- Input order must not change semantic identity results.

---

## 3. Hard identity merges are precision-first

**Decision**

A hard merge is allowed only under strong evidence.

The current hard-merge path requires:

- same organisation;
- both surfaces classified as `PERSON`;
- same email domain;
- one stable current-message signature identity per surface;
- exact agreement between the normalised stable signature identities.

**Why**

A false merge is more damaging than a missed merge because it destroys provenance and collapses distinct people.

**Implications**

- Conflicting stable signatures force `DIFFERENT_PARTY`.
- Unstable signer identities are ineligible for hard merge.
- Display-name similarity alone is not a hard-merge signal.
- Cross-domain surfaces remain separate without stronger evidence.

---

## 4. Plausible aliases remain explicitly unresolved

**Decision**

Use `POSSIBLE_SAME_PARTY` when evidence supports an alias hypothesis but is insufficient for a hard merge.

The current soft path is restricted to same-domain `PERSON` surfaces with compatible name/address evidence and no contradictory signature evidence.

**Why**

The schema provides an uncertainty channel; use it rather than forcing a merge or discarding useful evidence.

---

## 5. Role mailboxes and human operators are distinct facts

**Decision**

A shared/role mailbox remains the message's `from_party_id`.

When a current-message signature identifies one compatible human unambiguously, set `on_behalf_of_party_id` in addition to the mailbox sender.

**Why**

Transport sender and human operator are different facts. Collapsing them creates incorrect identity semantics when multiple people use one mailbox.

**Implications**

- Unsigned shared-mailbox messages stay attributed to the mailbox.
- Ambiguous signer evidence produces no operator attribution.
- Operator attribution never rewrites canonical identity.

---

## 6. Signature evidence must belong to the current message

**Decision**

Quoted or forwarded signatures are never identity evidence for the current sender.

Identity signature extraction is deliberately strict and requires a high-confidence current-message signature.

**Why**

A quoted signature identifies an earlier author, not the author of the current message.

---

## 7. Authored text is the evidence boundary for tone

**Decision**

Tone is scored only from authored text.

The authored-region implementation:

1. includes the challenge's official not-authored detector as a mandatory floor;
2. adds only conservative boilerplate exclusions;
3. preserves exact offsets into the original selected MIME part.

Evidence quotes are exact source substrings.

**Why**

Quoted history, signatures, and disclaimers are not the current sender's tone. Source-aligned evidence must also remain mechanically verifiable.

**Implications**

- The implementation may exclude more than the official floor, but never less.
- Evidence spans must not intersect rejected quoted/boilerplate regions.
- Normalised/reconstructed text is not used as an evidence quote.

---

## 8. MIME part selection is deterministic

**Decision**

Prefer the first non-attachment `text/plain` part.

If no plain-text part exists, fall back to the first `text/html` part and strip tags conservatively.

For divergent `multipart/alternative`, score the plain-text part as required by the challenge specification.

**Why**

MIME ambiguity should be resolved by a published deterministic rule, not by whichever part happens to be easiest to parse.

**Verification**

Regression tests cover:

- Base64;
- quoted-printable;
- ISO-8859-1;
- HTML-only messages;
- divergent `multipart/alternative`.

---

## 9. Thread headers are evidence, not truth

**Decision**

Thread reconstruction uses this order:

1. validated `In-Reply-To`;
2. newest valid `References` ancestor;
3. exact normalised subject + participant continuity;
4. bounded subject drift + reciprocal participant continuity.

Header links are rejected if they violate scope, chronology, or participant continuity.

**Why**

The corpus intentionally contains missing, damaged, truncated, and misleading thread metadata.

**Implications**

- Threads cannot cross organisation/workspace boundaries.
- Automatic/bounce traffic is excluded from subject-based fallback linking.
- Subject drift requires stronger continuity than exact-subject fallback.
- The participation output records the evidence class used for the thread link.

---

## 10. Invisible recipients are never fabricated

**Decision**

Known participants come from visible headers only.

If the ledger proves that a mailbox received a message but its owner is absent from visible `From` / `To` / `Cc`, set:

`INCOMPLETE_BCC_SUSPECTED`

Do not create a synthetic BCC occurrence or party.

**Why**

The ledger proves audience incompleteness, not the exact hidden-recipient header representation.

---

## 11. Tone is isolated from identity and access

**Decision**

Tone is a downstream styling/personalisation signal only.

It is never an input to:

- canonical identity;
- participant resolution;
- threading;
- audience completeness;
- scope propagation;
- structural relationship inference;
- access/permission decisions.

**Why**

This is a core pipeline invariant and an explicit output contract.

**Enforcement**

Identity, participation, threading, and audience decisions are computed before tone.

`tools/validate_submission.py` rejects tone-bearing keys in identity/participation outputs.

Regression tests intentionally inject tone into an identity artifact and require validation to fail.

`quality_report.json` also attests that tone is not used in access decisions.

---

## 12. Abstention is a semantic result, not a low-confidence escape hatch

**Decision**

Return `INSUFFICIENT_EVIDENCE` when:

- the message is automated/bounce/out-of-office;
- no valid authored evidence span exists; or
- authored content is extremely short and neutral enough that a five-axis judgement would be speculative.

For abstained messages:

- `tone: null`
- `acts: []`
- no tone evidence

**Why**

The rubric distinguishes genuine insufficiency from ordinary adjacent-value uncertainty.

Do not abstain merely because the correct ordinal value may be off by one.

---

## 13. Current runtime uses deterministic rubric-driven inference, not an LLM

**Decision**

The submission runtime is deterministic and rule-based.

- all five tone-axis scorers and communicative-act scoring live in `submission/src/tone.py`; `pipeline.py` orchestrates them;
- formality/deference intentionally remain simpler rubric-oriented lexical scorers than the more specialised warmth, directness, and urgency logic;
- no remote model or paid service is called.

**Why**

For the current challenge scope, this gives:

- reproducibility;
- inspectability;
- low operational risk;
- no external dependency;
- straightforward calibration against the published rubric.

**LLM shadow evaluation**

A development-only shadow experiment subsequently tested two remote LLM
challengers under a frozen protocol. Neither cleared the deterministic
baseline's quality gates, so the runtime decision remains deterministic. See
[`docs/EXPERIMENTS.md`](EXPERIMENTS.md) for the complete record.

---

## 14. Tone axes are independent semantics, not one sentiment/politeness score

**Decision**

Each axis follows its published rubric independently.

### Formality

Register/ceremony, not warmth.

### Warmth

Interpersonal regard toward the recipient, not global sentiment.

Third-party criticism does not automatically reduce recipient-directed warmth.

### Directness

How unhedged the ask or position is.

A question mark is not automatically indirect.

Meaning-sensitive cues use phrase/token boundaries rather than unsafe raw substring matches.

### Urgency

Time pressure, not emotional intensity.

Explicit no-rush cues take precedence over positive urgency words.

For a routine business exchange with no explicit time-pressure/no-rush cue, the default is `3`, matching the rubric.

### Deference

Status-marking toward the recipient, not formality.

Ordinary politeness alone is not maximum deference.

---

## 15. Communicative acts are independent multi-label outputs

**Decision**

Predict zero or more of:

- `REQUEST`
- `ESCALATION`
- `APOLOGY`
- `APPROVAL`
- `COMPLAINT`
- `FYI`
- `SOCIAL`

The rules are precision-first.

**Important**

There is no fallback `FYI`.

Failure to detect another act is not evidence that a message is informational FYI.

**Why**

The challenge taxonomy allows zero acts, and multiple acts may coexist.

Examples of valid combinations include:

- `FYI + REQUEST`
- `ESCALATION + REQUEST`

A social question/invitation is not automatically a business `REQUEST`.

---

## 16. Public labels are calibration data, never inference data

**Decision**

`data/reference/*` is used only during development/evaluation and is never accessed by the core inference pipeline.

**Anti-overfitting rules**

- Do not accept a rule solely because it fixes one or two public examples.
- Prefer rubric-backed or repeated error-family fixes.
- Prefer multilingual/mechanical correctness fixes over message-specific phrases.
- Keep related thread/fingerprint groups intact in any development validation split.
- Do not remove tone-relevant dates/numbers from authored-text fingerprints.
- Stop tone tuning once public gates are cleared with reasonable margin and remaining changes mainly chase examples.

**Why**

The hidden label set is disjoint; generalisation matters more than maximising the public score.

**Separation**

The submission runner may use the supplied public labels to enrich evaluation diagnostics after inference has completed. Prediction artifacts themselves do not depend on answer keys.

---

## 17. Directional tone profiles are workspace-scoped ordered dyads

**Decision**

A→B and B→A are distinct relationship-tone profiles.

Profiles are keyed by:

`(org_id, workspace_id, from_party_id, to_party_id)`

Canonical identity may span workspaces, but relationship interaction context does not.

Only `SCORED` observations for the exact ordered dyad enter profile provenance, and a scored profile requires at least three scored observations.

**Why**

The task explicitly defines relationship tone as directional, and workspace is part of the interaction/access context.

---

## 18. Recency weighting is bounded and deterministic

**Decision**

When all scored observations in a dyad have valid timestamps and the dyad spans more than one instant, aggregate tone using linear elapsed-time weights:

- oldest scored observation: `0.5`;
- newest scored observation: `1.0`;
- intermediate observations: linearly interpolated from real elapsed time.

If any scored timestamp is missing or the time span is zero, fall back to uniform weighting.

Communicative-act prevalence uses the same weights.

**Why**

Recent communication should influence the current drafting style without allowing the most recent message to erase longer-term relationship history.

A bounded rule is easier to explain and reproduce than a tuned half-life.

---

## 19. Stability is historical variability, not recency-weighted variability

**Decision**

Report per-axis population standard deviation over all scored observations without recency weighting.

Use a development-only eligibility diagnostic when a directional profile has at
least six scored observations, all timestamps are valid, the observations span
at least 30 days, and both sides of the calendar midpoint contain at least three
observations. Report numeric late-minus-early tone deltas for eligible profiles.

Keep production `trend` unset.

**Why**

The aggregate profile answers:

> What is the current typical tone?

Stability answers:

> How variable has this relationship been?

Using the same recency weighting for both would blur those two meanings.

The eligibility gate makes temporal support measurable without assigning a
semantic label. The current corpus does not supply a validated magnitude
threshold or sufficiently long longitudinal evidence to interpret a numeric
delta as persistent improvement or deterioration.

---

## 20. Structural relationship edges are intentionally not guessed

**Decision**

`relationship_edges.jsonl` is emitted as an empty deterministic output unless explicit structural evidence rules justify an edge.

The development-only authored-text audit found explicit client/counsel
predicates, but every candidate lacked two unambiguously resolved canonical
endpoints: the client was unnamed or the referenced endpoint was a firm rather
than a canonical message party. These candidates are retained in diagnostics
and rejected for production output.

Do not infer hierarchy, client/counsel status, or other structural relationships from:

- tone;
- politeness;
- communication frequency;
- directional style differences.

**Why**

The current implementation has defensible evidence models for identity, participation, threading, and tone, but not for structural relationship labels.

An empty edge set is preferable to invented organisational or social structure.

**Deferred**

Add relationship edges only when explicit predicates resolve both endpoints to
canonical parties, with uncertainty semantics, provenance, and regression
tests. Do not add fuzzy, name-only or cross-domain hard-resolution heuristics to
manufacture an endpoint.

---

## 21. Determinism is a correctness requirement

**Decision**

The same input and configuration must produce the same ordered semantic outputs.

The implementation uses deterministic:

- stable IDs;
- merge/component choices;
- output sorting;
- rule-based inference;
- canonical JSON serialisation;
- configuration/output hashes.

**Verification**

Regression tests run the pipeline twice and require byte-identical semantic JSONL outputs.

Input-order robustness is tested by reversing the source-ledger order and requiring semantic outputs to remain unchanged.

**Telemetry exception**

Operational telemetry such as wall-clock runtime and peak memory can vary between runs, so `quality_report.json` itself is not used as the byte-identical semantic determinism target.

---

## 22. Required test scenarios are regression properties, not happy-path examples

**Decision**

The challenge's required cases are represented as observable regression properties.

Negative tests deliberately corrupt otherwise valid outputs to prove that validators fail for:

- missing occurrence assignments;
- duplicate occurrence assignments;
- tone leakage into identity outputs.

Scope tests include a liveness assertion proving that at least one genuine multi-address human merge occurred before accepting zero scope violations.

**Why**

A check such as `scope_violations == 0` is meaningless if the relevant merge path never executed.

A deliberately triggered validator failure in a negative fixture is test evidence, not a development incident.

---

## 23. Quality reporting is separated from inference

**Decision**

Keep the core inference pipeline independent of public labels and enrich `quality_report.json` in a submission/evaluation runner.

The report records:

- occurrence assignment coverage;
- party membership coverage;
- membership uniqueness;
- message participation coverage;
- tone observation coverage;
- evidence-span validity;
- profile-provenance validity;
- scope violations;
- tone-key leakage count;
- deterministic hash agreement;
- canonical-party counts by kind and organisation;
- addresses-per-party and occurrences-per-party distributions;
- unresolved-pair count/rate;
- thread count and size distribution;
- prediction breakdown by language and organisation;
- predicted tone-axis distributions;
- directionality/symmetrisation diagnostics;
- runtime and peak memory;
- machine description;
- configuration fingerprint;
- output hashes;
- external-dependency usage.

When public reference labels are available, evaluation enrichment additionally records:

- public party/tone metrics;
- per-language quality metrics;
- per-organisation quality metrics;
- abstention confusion;
- empirical risk-coverage diagnostics.

**Why**

Prediction should not depend on answer keys, while the submission still needs a rich evidence-backed quality report.

---

## 24. Confidence is not presented as a calibrated probability

**Decision**

Scored observations use three fixed deterministic ordinal ranks: low, medium,
and high. They are derived from existing prediction-specific evidence cues,
cue-backed evidence selection, independent aligned targets, explicit act
alignment, and authored-text sparsity. They do not use language, identity,
reference labels, or message-specific identifiers.

Risk-coverage is reported as a diagnostic of whether those ranks are useful, not as evidence of probabilistic calibration.

Do not manufacture additional confidence granularity purely to make the curve look smoother.

**Why**

A coarse but honestly described uncertainty signal is preferable to precise-looking probabilities with no calibration basis.

---

## 25. Tone/act calibration is frozen after generalisable fixes

**Decision**

Stop further tone/act tuning after generalisable rubric/correctness fixes cleared the published public gates with useful margin.

Frozen public calibration snapshot:

| Metric | Value |
|---|---:|
| Identity pair macro-F1 | 0.9101 |
| Hard-merge precision | 1.0000 |
| Mean axis MAE | 0.5775 |
| Worst-axis MAE | 0.8310 |
| Mean off-by-one accuracy | 0.9099 |
| Acts macro-F1 | 0.9362 |
| Abstention F1 | 0.9000 |
| Over-claim rate | 0.0000 |
| Coverage of scorable messages | 0.9718 |

These are public calibration results, not claims about hidden-set performance.

**Why**

Once contract thresholds are safely passed, further public-set optimisation has decreasing value and increasing overfitting risk.

With tone and act features frozen, post-freeze engineering focused on profile semantics, diagnostics, regression coverage, reproducibility, and delivery quality rather than more tone tuning.

---

## 26. Release work is gated by feature freeze

**Decision**

Once the final release phase begins, do not add new algorithms unless a required test, validator, lockbox invariant, clean-run, or reproducibility check exposes a concrete defect.

Release-phase work is limited to delivery hardening:

- complete clean-environment test run;
- full submission run;
- validator/scorer gates;
- Docker verification;
- README/design-note consistency;
- secret/temp-file checks;
- final false-positive/false-negative review.

**Why**

Late feature work creates more integration and overfitting risk than value once the required behaviour and public quality gates are already covered.

---

## 27. Remote LLM inference is not integrated after shadow evaluation

**Context**

An LLM could potentially improve multilingual semantic interpretation, but
remote inference introduces nondeterminism, credentials, latency, cost,
availability risk, and provider/model drift.

**Evidence**

The development harness evaluated `gpt-5.6-terra` and one bounded stronger
challenger, `gpt-5.6-sol`, over the same 21 cases. Both completed
21/21 with canonical and semantic validity, but neither beat deterministic tone
quality and both regressed acts F1. Sol also introduced one prompt-injection
invariant failure. A later prompt/rubric-alignment diagnostic improved Sol tone
calibration and removed that injection failure, but did not improve acts
performance, still trailed the deterministic runtime, and did not establish
out-of-sample generalization. Detailed supports and metrics are in
[`docs/EXPERIMENTS.md`](EXPERIMENTS.md).

**Decision**

Keep the default tone/acts runtime deterministic. Retain the LLM shadow harness
as development/evaluation infrastructure, but do not add a required remote
dependency. No LLM participates in identity, access, workspace, threading, or
factual-evidence decisions.

**Consequences**

- Submission reproduction remains offline, deterministic, and credential-free.
- Future LLM hypotheses can still be tested without changing production.
- The separate prompt/rubric-alignment diagnostic is retained as development
  evidence; it does not alter the frozen Terra/Sol conclusion or justify runtime
  integration.

---

# Known limitations / deferred work

## Confidence calibration

Per-message confidence is currently coarse and heuristic, not a calibrated probability.

A future version should calibrate confidence separately from prediction quality. The current risk-coverage curve should be interpreted as a ranking diagnostic, not probability calibration.

## Formality and deference

These remain simpler heuristics than the specialised warmth/directness/urgency scorers.

They currently pass the public quality gates but are not treated as solved semantic classifiers.

## Temporal trend modelling

Recency-weighted aggregation and development-only early/late numeric diagnostics
are supported, but explicit temporal trend estimation and change-point
detection are not claimed.

`trend` remains unset rather than converting weak temporal noise into a relationship narrative.

## Relationship edges

Explicit structural predicates are audited, but candidates without two resolved
canonical endpoints are rejected. Structural relationship inference remains
intentionally conservative rather than over-claimed.

## Scale

The current implementation is in-memory and single-process, appropriate to the supplied 402-message corpus rather than a 10-million-message production mailbox.

At larger scale, the first expected pressure points are MIME parsing/state retention, broad identity candidate comparison, full recomputation, and global aggregation.

## LLM-assisted inference

No LLM is used in runtime. The development-only shadow harness provides
deterministic input construction, canonical validation, retries/timeouts,
telemetry, credential isolation, and explicit provider behavior. Frozen Terra
and Sol evaluations did not justify integration. Reopening that decision would
require a separately declared hypothesis and material improvement over the
deterministic baseline without weakening evidence, safety, or reproducibility.

---

# Decision maintenance rule

Update this file when a change alters:

- scope or identity semantics;
- admissible evidence;
- uncertainty/abstention behaviour;
- MIME/authored-text selection;
- threading or participation;
- tone-axis interpretation;
- communicative-act semantics;
- profile aggregation;
- runtime dependencies/fallbacks;
- quality-report semantics;
- reproducibility guarantees;
- a previously documented limitation.

Do not add entries for ordinary refactors or one-off debugging steps unless they change externally observable behaviour or a design invariant.
