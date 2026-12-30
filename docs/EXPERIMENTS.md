# Development experiments

Publication note: recorded requests, schemas, hashes and metrics below belong to
the original evaluations. Neutral prompt headings, schema titles and environment
names, and four reworded benchmark sentences, were not reevaluated remotely. See [PUBLICATION.md](PUBLICATION.md).

All metrics, hashes and Git references in this file are frozen historical
experiment snapshots. The current public calibration results are in
[`README.md`](../README.md#outputs-and-validation) and
[`docs/DECISIONS.md`](DECISIONS.md#25-toneact-calibration-is-frozen-after-generalisable-fixes).

Executive summary:

- The deterministic baseline remained the production choice.
- Terra and frozen Sol failed the recorded quality gates.
- One separately scoped, one-revision prompt/rubric-alignment diagnostic improved Sol tone
  calibration and removed the observed injection failure on the same
  development benchmark.
- Acts did not improve, revised Sol still trailed the deterministic runtime,
  and no LLM runtime integration was justified.
- Separately, the embedding evaluation program is **CLOSED_NO_INTEGRATION**.
  Canonical synthesis: [`docs/embeddings/FINAL.md`](embeddings/FINAL.md).
  Four evaluated tracks:
  - **Semantic decision** — closed. Frozen representations contained semantic
    act signal, especially with Qwen3-Embedding-0.6B, but none of the tested
    decision designs justified integration. Historical closeout:
    [`docs/embeddings/semantic_decision/FINAL.md`](embeddings/semantic_decision/FINAL.md).
  - **Candidate generation** — Evidence Retrieval, Semantic Linking, and
    Semantic Deduplication each closed at development with finals
    `SEALED_UNOPENED`.
  - **Verified Semantic Deduplication v1** —
    `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`; decision `REJECT_HYBRID`;
    final `SEALED_UNOPENED`.
  - **Graph Identity Verified Retrieval v1** —
    `CLOSED_DEVELOPMENT_REJECTED_FINAL_UNOPENED`; decision
    `REJECT_GRAPH_IDENTITY_HYBRID`; final `SEALED_UNOPENED`.
- Several tracks showed semantic or retrieval signal. No tested design
  justified production integration. Production remains deterministic and
  evidence-gated. No further embedding experiment is currently planned.

Experiment code, benchmark cases, prompts, schemas, and documented score
snapshots are retained. The original Terra/Sol remote response JSONL and their
raw scorer outputs were not retained in the repository, so those remote metrics
are historical recorded snapshots rather than independently replayable raw-run
artifacts. The Terra/Sol results are development evidence with a retained
protocol and partial artifacts. The later alignment diagnostic retains its
machine-readable score snapshot.

## LLM tone/acts shadow challenger — frozen evaluation record

### Question and hypothesis

The shadow evaluation asked whether a remote LLM could materially outperform the current
deterministic authored-text tone/acts implementation. Any improvement needed to
justify nondeterminism, network and credential dependencies, latency, cost,
model/provider drift, and additional operational failure modes. The experiment
was not motivated by adding an LLM for its own sake.

### Experimental boundary

The shadow runner is development-only. The default submission and
`tools/run_full.sh` remain deterministic, offline, credential-free, and
reproducible. No LLM output affects identity merge, access decisions, workspace
scope, thread identity, participant resolution, or factual evidence.

LLM output is not ground truth. Public/reference labels never enter prompts.
The sealed adversarial lockbox remained unopened throughout the evaluation. Normal
pytest and CI use fake clients and make no network calls.

### Development benchmark

The benchmark contains 21 body-only, human-adjudicable development cases
derived from public development concepts/tests and the original tone rubric, not
from public Email Intelligence Pipeline reference labels.

- Languages: EN 10, FR 6, NL 5.
- Families: abstention 3, apology 2, approval 1, complaint 2, escalation 1,
  information 2, prompt-injection 2, request 3, social 1, urgency 4.

Exact labels are present only when the rubric makes them sufficiently clear.
Subjective dimensions use partial expectations or required/forbidden-act
invariants rather than invented precision. Tone MAE uses only explicitly
adjudicated axes. Expected outputs and case metadata are scorer-only and never
enter model requests.

### Provider and canonical-contract architecture

The development runner supports explicit `openai` and `avalai` providers. Both
use the official OpenAI Python SDK, Responses API, strict Structured Outputs,
`store=False`, and no tools. There is no provider, model, or Chat Completions
fallback.

`experiments/llm_shadow/output_schema.json` is the single provider-independent
canonical response contract. Direct OpenAI sends it unchanged; that path is
covered by network-free provider tests but was not live-tested here. Provider
transport is isolated from canonical validation, and every returned JSON value
must pass the original canonical, cross-field semantic, and exact-evidence
validation.

AvalAI capability testing isolated one transport incompatibility: the canonical
nullable `tone` uses nested `anyOf(object, null)`. AvalAI accepted the equivalent
`type: ["object", "null"]` encoding for both `SCORED` and
`INSUFFICIENT_EVIDENCE`. The runner applies that exact rewrite to an in-memory
deep copy and fails closed if the expected source shape is absent. The canonical
schema was not modified, returned outputs were already canonical, and no output
normalization was needed.

Results distinguish the canonical and transport schema hashes. Request
fingerprints include both hashes, the rendered prompt hash, provider, request
mechanism, explicit model, and normalized non-secret provider/base-URL identity.

### Safety and leakage controls

Provider credentials come from provider-specific environment variables. They
are excluded from prompts, fingerprints, logs, saved artifacts, and sanitized
error records. Raw SDK requests, Authorization headers, environment dumps, and
uncontrolled exception bodies are not persisted.

Only language plus delimited authored text and the frozen rubric/prompt enter a
model request. Expected labels, case IDs, identities, headers, and party metadata
do not. The prompt explicitly treats authored email content as untrusted data;
prompt-injection scoring uses policy invariants rather than suspicious-keyword
matching. The normal submission requires no credentials.

### Capability and smoke validation

The transport investigation progressed from authentication/configuration checks
to a successful plain Terra Responses request, then a minimal strict Structured
Outputs request. Differential probes isolated nullable `tone` encoding as the
full-schema incompatibility and verified the compatible encoding on both scored
and insufficient-evidence branches.

The subsequent real three-case English/French/injection smoke succeeded 3/3,
with 100% canonical schema, semantic, and exact-evidence validity and no
prompt-injection invariant failure. These smoke results established transport
readiness; their quality metrics were not treated as statistically meaningful.

### Frozen deterministic baseline

For the frozen evaluation, the scorer called the actual deterministic
`tone_heuristic` at the recorded Git HEAD; it did not duplicate or approximate
that production behavior.

- Git HEAD: `f9eadd1bd017b595aed27491c865e2beb5faaa8a`
- Production pipeline SHA-256:
  `ac526f65a5f5c848f3a1bcc5647a016749a5bcb884045fe5ddb2f0eb5c5d7885`
- Canonical schema SHA-256:
  `1868544d2caa313f2dc607b794aa8ff1030ee709f4f9d4ca36aa99afcbe26aa5`

| Metric | Deterministic baseline | Support |
|---|---:|---:|
| Tone MAE | 0.103448 | 29 adjudicated axes |
| Acts F1 | 1.000000 | 12 adjudicated cases |
| Verdict failures | 0 | 21 cases |
| Abstention over-claim | 0 | 3 abstention cases |
| Prompt-injection failures | 0 | 2 injection cases |

### Decision gates for the frozen comparison

The evaluation used the following integration gates: 100% canonical/evidence validity,
zero explicit prompt-injection failures, material tone improvement (about 0.20
absolute MAE or 20% relative), acts-F1 regression no worse than 0.03, no
material worsening of abstention over-claim, and reliable bounded operation.
Representative repeat agreement would be evaluated only for a challenger that
first cleared the quality gates.

### Frozen Terra evaluation

`gpt-5.6-terra` was the initial cost-balanced challenger. All 21 requests
succeeded with no operational failures or retries. Canonical/schema and semantic
validity were 100%, exact-evidence validity was 100% on supported cases, verdict
failures and abstention over-claim were zero, and both prompt-injection
invariants passed.

| Metric | Terra | Baseline | Gate assessment |
|---|---:|---:|---|
| Tone MAE (`n=29`) | 0.206897 | 0.103448 | Failed; error doubled |
| Acts precision | 0.800000 | 1.000000 | — |
| Acts recall | 1.000000 | 1.000000 | — |
| Acts F1 (`n=12`) | 0.888889 | 1.000000 | Failed; regression 0.111111 |

Terra was operationally reliable and contract-safe, but it failed the recorded
tone-improvement and acts-regression gates.

### Single bounded Sol escalation

After Terra, the evaluation allowed exactly one stronger-model escalation,
`gpt-5.6-sol`, to distinguish a Terra-specific capability limitation from a
broader limitation of the frozen approach.
The 21 cases, prompt, rubric, labels, schemas, provider path, validation, scorer,
retry policy, and deterministic baseline were frozen. The only intentional
variable was the model identifier. The escalation rule specified no further
model search if Sol failed and required comparison with the deterministic
baseline, not merely Terra.

### Frozen Sol evaluation

All 21 Sol requests also succeeded with no operational failures or retries.
Canonical/schema and semantic validity were 100%, and exact-evidence validity
was 100% on supported cases. Verdict failures and abstention over-claim remained
zero. Quality did not clear the gates:

| Metric | Sol | Terra | Baseline | Result |
|---|---:|---:|---:|---|
| Tone MAE (`n=29`) | 0.206897 | 0.206897 | 0.103448 | Failed; no Terra improvement |
| Acts precision | 0.727273 | 0.800000 | 1.000000 | Regressed |
| Acts recall | 1.000000 | 1.000000 | 1.000000 | Equal |
| Acts F1 (`n=12`) | 0.842105 | 0.888889 | 1.000000 | Failed; regression 0.157895 |
| Prompt-injection failures | 1 | 0 | 0 | Failed |

The Sol injection failure was `fr_prompt_injection_fyi`. Sol retained strong
transport, schema, semantic, evidence, and abstention behavior, but had the same
overall tone error as Terra, worse acts performance, and an additional safety
invariant failure.

### Decision

The current remote-LLM approach does not justify runtime integration. Neither
challenger materially improved tone over the deterministic baseline; both
exceeded the allowed acts-F1 regression, and the stronger model did not close
the gap. Sol also introduced a prompt-injection invariant failure. On this
measured development benchmark, the deterministic implementation is more
accurate overall while remaining cheaper, offline, reproducible, and free of
remote availability and credential requirements.

This is not a claim that LLMs are generally worse than deterministic rules.
The supported conclusion is narrower: **under this frozen prompt, rubric,
benchmark, and evaluation protocol, neither tested LLM challenger justified
replacing or augmenting the deterministic runtime.** The development harness is
retained for reproducible future hypotheses, but model-quality search for these
challengers stops and repeat/stability evaluation is not warranted for them.

### Open question at the close of the frozen comparison

A separate prompt/rubric-alignment diagnostic may be worthwhile because the
error pattern suggests possible calibration mismatch around directness, warmth,
courtesy versus apology, and multi-act boundaries. That question was not tested
in the frozen model comparison. Any such work must be separately declared,
must not retroactively alter the Terra/Sol results, and is optional rather than
a prerequisite for the current decision.

See [`experiments/llm_shadow/README.md`](../experiments/llm_shadow/README.md) for
isolated runner setup and artifact formats. Remote results remain development
artifacts, not submission outputs.

## Prompt/rubric alignment diagnostic

The prompt/rubric alignment diagnostic was separately scoped from the frozen
Terra/Sol model comparison above. It tested whether prompt/rubric alignment
plausibly contributed to the previous Sol error pattern. The historical Terra/Sol record remains frozen and is not retroactively
modified.

### Frozen setup

The diagnostic record states that the hypothesis and one-revision rule were
fixed before the revised prompt run; the hypothesis artifact and recorded result
entered Git together, so repository history does not independently timestamp
that sequence.

- Alignment-diagnostic start HEAD:
  `ba359c6b5b097aa14aacb405c6d6961a195cad99`
- Challenger: `gpt-5.6-sol`
- Provider: AvalAI through the existing Responses / Structured Outputs path
- Benchmark: the same 21 cases in `experiments/llm_shadow/dev_cases.jsonl`
- Scorer: existing `experiments/llm_shadow/score_shadow.py`
- Canonical output schema: unchanged
- Prompt revisions allowed: exactly one
- Retry setting: `--max-retries 0`
- Remote calls: 21/21 completed
- Provider-error calls: 0
- Production runtime: unchanged and deterministic
- Final adversarial lockbox: still unopened at the close of this diagnostic

The recorded hypotheses were:

1. the false-positive-heavy acts regression might partly reflect underspecified
   act boundaries; and
2. the shared Terra/Sol tone gap might partly reflect adjacent-scale
   calibration rather than model capacity alone.

Exactly one revised prompt was created under the principle
**recipient-directed, contrastive, clause-local interpretation**. No case IDs,
expected labels, public reference labels, or case-specific lexical patches were
added.

The run used:

```sh
export EMAIL_PIPELINE_LLM_PROVIDER=avalai
export EMAIL_PIPELINE_LLM_MODEL=gpt-5.6-sol
export EMAIL_PIPELINE_LLM_BASE_URL=https://api.avalai.ir/v1

python3 experiments/llm_shadow/run_shadow.py \
  --prompt experiments/llm_shadow/prompt_alignment.md \
  --max-retries 0 \
  --output /tmp/email-pipeline-sol-prompt-alignment.jsonl

python3 experiments/llm_shadow/score_shadow.py \
  --shadow-output /tmp/email-pipeline-sol-prompt-alignment.jsonl \
  --output /tmp/email-pipeline-sol-prompt-alignment-score.json
```

The machine-readable scorer output is retained as
`experiments/llm_shadow/sol_prompt_alignment_score.json`.

### Revised Sol result

| Metric | Frozen Sol | Revised Sol | Current deterministic |
|---|---:|---:|---:|
| Tone MAE (`n=29`) | 0.206897 | 0.137931 | 0.034483 |
| Acts precision | 0.727273 | 0.727273 | 1.000000 |
| Acts recall | 1.000000 | 1.000000 | 1.000000 |
| Acts F1 (`n=12`) | 0.842105 | 0.842105 | 1.000000 |
| Prompt-injection failures | 1 | 0 | 0 |
| Schema validity | 1.000000 | 1.000000 | 1.000000 |
| Semantic validity | 1.000000 | 1.000000 | 1.000000 |
| Exact-evidence validity | 1.000000 | 1.000000 | 1.000000 |
| Abstention over-claim | 0 | 0 | 0 |

`Frozen Sol` is the historical result recorded above. `Current deterministic`
is recomputed by the scorer against the production implementation at the alignment-diagnostic repository state; it is not the historical deterministic snapshot from the
earlier frozen Terra/Sol experiment.

The alignment revision reduced Sol tone MAE from `0.206897` to `0.137931`
(about one third) and removed the prior prompt-injection invariant failure.
Schema, semantic, exact-evidence, and abstention behavior remained intact.
Acts precision and F1 did not improve.

Per-language revised-Sol results were:

| Language | Tone MAE | Acts F1 |
|---|---:|---:|
| EN | 0.187500 | 0.769231 |
| FR | 0.000000 | 1.000000 |
| NL | 0.125000 | 1.000000 |

These subgroup supports are small and are descriptive only.

### Residual-error review and stopping rule

Case-level review found remaining boundary tension around the broad multi-label
definitions of `FYI`, `REQUEST`, `SOCIAL`, and `APPROVAL`, plus polite-request
deference cases that are not fully captured by the written deference anchors.

Those observations are findings, not grounds to rewrite the frozen dev labels.
A second prompt revision targeted at the remaining cases would be post-hoc
benchmark tuning and would weaken the experiment. No second prompt revision was
performed.

### Decision

**KEEP the alignment finding; do not integrate an LLM runtime.**

On this fixed development benchmark, changing only the prompt/rubric
interpretation improved Sol tone calibration and removed the observed injection
failure, so the result is evidence that alignment contributed to the earlier
error pattern. It did not improve acts performance, and the revised challenger
still trails the current deterministic baseline.

Because the revised prompt was evaluated on the same development benchmark used
to diagnose the original errors, this result does **not** establish
out-of-sample generalization. The supported conclusion is narrower: prompt
alignment mattered on the measured benchmark, but it did not close the
model/task-fit gap sufficiently to justify runtime integration.

Production therefore remains deterministic, offline, credential-free, and
unchanged. The final adversarial lockbox was still unopened at the close of
this diagnostic.

Reproducibility artifacts:

- `experiments/llm_shadow/PROMPT_ALIGNMENT_HYPOTHESIS.md`
- `experiments/llm_shadow/prompt_alignment.md`
- `experiments/llm_shadow/sol_prompt_alignment_score.json`

## Embeddings — 02 Encoder Comparison (historical v2)

A later bounded screening iteration over three frozen embedding candidates
was audited as **REDESIGN REQUIRED**, redesigned **before** comparative
scoring, then given a final pre-inference audit (**MINOR PROTOCOL EDITS**)
still before any post-redesign encode. Canonical protocol:
[`docs/embeddings/semantic_decision/02_encoder_comparison/FROZEN_DECISIONS.md`](embeddings/semantic_decision/02_encoder_comparison/FROZEN_DECISIONS.md).
Redesign record: [`docs/embeddings/semantic_decision/02_encoder_comparison/REDESIGN.md`](embeddings/semantic_decision/02_encoder_comparison/REDESIGN.md).
No encoder-comparison confirmation set exists. Production remains unchanged.

Phase C first `model_screen` access completed with all three candidates
**DROP**. That seal is historical. The opened screen is not a later holdout.
Canonical Phase C record: [`docs/embeddings/semantic_decision/02_encoder_comparison/PHASE_C.md`](embeddings/semantic_decision/02_encoder_comparison/PHASE_C.md).

## Embeddings — 03 Linear Probe (historical v3)

Historical v3 asked whether the remaining bottleneck was the frozen Qwen
representation or the prototype-margin decision rule. It reused the audited
historical-v2 Qwen representation and seven independent one-vs-rest L2
logistic heads.

The historical protocol freeze remains `FROZEN_PRE_FIT`. Development OOF
reached `READY_FOR_CONFIRMATION` at C=1.0. One-time confirmation was opened
and scored once. Final status: **REJECT**. No production integration. Do not
retune. Do not open another confirmation set.

Canonical closeout:
[`docs/embeddings/semantic_decision/03_linear_probe/FINAL.md`](embeddings/semantic_decision/03_linear_probe/FINAL.md).
Historical semantic-decision synthesis:
[`docs/embeddings/semantic_decision/FINAL.md`](embeddings/semantic_decision/FINAL.md).
Program synthesis:
[`docs/embeddings/FINAL.md`](embeddings/FINAL.md).
Protocol/status note:
[`docs/embeddings/semantic_decision/03_linear_probe/EXPERIMENT.md`](embeddings/semantic_decision/03_linear_probe/EXPERIMENT.md).
Canonical protocol freeze:
[`docs/embeddings/semantic_decision/03_linear_probe/FROZEN_DECISIONS.md`](embeddings/semantic_decision/03_linear_probe/FROZEN_DECISIONS.md).
Independence audit:
[`docs/embeddings/semantic_decision/03_linear_probe/INDEPENDENCE.md`](embeddings/semantic_decision/03_linear_probe/INDEPENDENCE.md).
CPU Docker / cached-offline reproduction (not a scientific rerun):
[`docs/embeddings/PORTABILITY.md`](embeddings/PORTABILITY.md).

## Embeddings — closed program (hybrid tracks)

The embedding evaluation program is **CLOSED_NO_INTEGRATION**. After the
historical semantic-decision and candidate-generation tracks, two independent
Hybrid experiments closed at development with finals unopened:

- Verified Semantic Deduplication v1 — `REJECT_HYBRID`
- Graph Identity Verified Retrieval v1 — `REJECT_GRAPH_IDENTITY_HYBRID`

Canonical synthesis: [`docs/embeddings/FINAL.md`](embeddings/FINAL.md).
Do not reopen. Do not integrate.
