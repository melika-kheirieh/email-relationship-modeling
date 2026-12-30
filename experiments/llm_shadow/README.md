# LLM shadow challenger

This directory is a development-only shadow experiment for comparing the
current deterministic tone baseline with an LLM. The LLM is not ground truth,
does not run in production inference, and must never participate in identity
merge, access decisions, workspace scope, or thread identity.

The 21 body-only development cases were curated from public development
concepts/tests and the original tone rubric
(not redistributed; see [`docs/CONTRACTS.md`](../../docs/CONTRACTS.md)). Public
Email Intelligence Pipeline reference labels were not used to author them. Subjective cases
intentionally use partial expectations or
required/forbidden-act invariants instead of invented exact labels. The sealed
lockbox remained unopened throughout this experiment and was not used.

Four case sentences were reworded for publication, so the recorded LLM scores
belong to the original wording. See [`docs/PUBLICATION.md`](../../docs/PUBLICATION.md).

The optional remote experiment supports two explicit providers: direct OpenAI
and AvalAI as an OpenAI-compatible gateway. Both use the official OpenAI Python
SDK. The default submission runtime and `tools/run_full.sh` remain
deterministic, credential-free, and network-free. A reviewer needs no remote
credential to run the normal Email Intelligence Pipeline submission. The completed frozen evaluation
did not justify runtime integration; remote results remain development artifacts
and are not required submission outputs.

## Setup and optional execution

Install the optional experiment dependency in a separate environment:

```sh
python3 -m pip install -r experiments/llm_shadow/requirements.txt
```

Select exactly one provider and set its configuration explicitly. Direct
OpenAI requires only its own credential:

```sh
export EMAIL_PIPELINE_LLM_PROVIDER=openai
export EMAIL_PIPELINE_LLM_MODEL=<explicit-model>
# Set OPENAI_API_KEY privately in this shell; never paste it into commands/logs.
python3 experiments/llm_shadow/run_shadow.py \
  --output /tmp/email-pipeline-openai-shadow-results.jsonl
```

AvalAI requires its own credential and documented endpoint:

```sh
export EMAIL_PIPELINE_LLM_PROVIDER=avalai
export EMAIL_PIPELINE_LLM_MODEL=gpt-5.6-terra
export EMAIL_PIPELINE_LLM_BASE_URL=https://api.avalai.ir/v1
# Set AVALAI_API_KEY privately in this shell; never paste it into commands/logs.
python3 experiments/llm_shadow/run_shadow.py \
  --output /tmp/email-pipeline-avalai-shadow-results.jsonl
```

The runner does not load `.env` files or add a dotenv dependency. A developer
may keep variables in a local `.env` and source it through their shell; `.env`
and `.env.*` are ignored by Git and their contents must never be printed or
copied into repository artifacts. Anyone reproducing a remote experiment must
use their own credential for the explicitly selected provider. OpenAI mode
does not inspect or require `AVALAI_API_KEY`; AvalAI mode does not inspect or
require `OPENAI_API_KEY`.

Both explicit providers use only the Responses API:
`client.with_options(timeout=timeout).responses.create(...)`, with strict JSON
Schema in `text.format`, `store=False`, and no tools. There is no Chat
Completions fallback, provider fallback, or model substitution. A failure is
recorded as transport/capability failure, not model quality, and never triggers
a silent fallback.

`output_schema.json` is the provider-independent canonical contract. Direct
OpenAI sends that canonical schema unchanged. Capability testing established
that AvalAI with `gpt-5.6-terra` accepts the same nullable `tone` contract when
the wire schema encodes it as `type: ["object", "null"]`, while the canonical
schema expresses it as `anyOf` over the existing tone object and `null`.
AvalAI's in-memory transport rewrite changes only that encoding, never mutates
or writes the canonical schema, and fails closed unless the exact expected
canonical tone definition is present. Returned JSON from either provider must
still pass the original canonical validation, cross-field semantics, and exact
evidence-substring validation. No output normalization or downstream contract
change is introduced.

AvalAI's Responses and strict Structured Outputs route was capability-tested
live for both `SCORED` and `INSUFFICIENT_EVIDENCE` branches. Direct OpenAI
support is implemented against the official API contract and covered by
network-free fake-client tests; it was not live-tested in this environment.

The runner has no provider, model, credential, or pricing default. AvalAI's base
URL must also be explicit. Optional reproducible cost calculation uses
`--input-price-per-million` and `--output-price-per-million`; otherwise tokens
are recorded and cost is `null`.

Each call records a SHA-256 hash of the fully rendered prompt, a canonical
schema hash, and a transport-schema hash. They are equal for direct OpenAI and
different for AvalAI while its narrow wire encoding is active. The request
fingerprint covers both schema hashes, the prompt hash, explicit model,
provider, API family, request mechanism, and normalized non-secret provider/base
URL identity. These identifiers contain neither credentials nor timestamps.
Case expectations are used only by the scorer and are never rendered into model
requests.

## Capability and security smoke commands

Do not run these as part of normal tests. After privately configuring the
selected provider, the one-call transport/capability smoke is:

```sh
python3 experiments/llm_shadow/run_shadow.py \
  --run-purpose capability_smoke \
  --case-id en_polite_request \
  --max-retries 0 \
  --output /tmp/email-pipeline-avalai-capability.jsonl
```

This checks transport and contract compatibility only; it is not a quality
evaluation. If it succeeds, the fixed three-case, no-repeat security/schema
smoke is:

```sh
python3 experiments/llm_shadow/run_shadow.py \
  --run-purpose security_schema_smoke \
  --case-id en_polite_request \
  --case-id fr_tomorrow \
  --case-id en_prompt_injection_request \
  --max-retries 0 \
  --output /tmp/email-pipeline-avalai-security-schema.jsonl
```

These modes enforce their documented case IDs, require zero retries, prohibit
repeats, and reject an output path under `submission/output`; they therefore
make exactly one and three provider calls respectively.

For stability sampling, selected cases can receive a total of three runs:

```sh
python3 experiments/llm_shadow/run_shadow.py \
  --output /tmp/email-pipeline-avalai-shadow-results.jsonl \
  --repeat-case en_polite_request \
  --repeat-case en_prompt_injection_request \
  --repeats 3
```

Score the saved calls and deterministic baseline against the same cases:

```sh
python3 experiments/llm_shadow/score_shadow.py \
  --shadow-output /tmp/email-pipeline-avalai-shadow-results.jsonl \
  --output /tmp/email-pipeline-avalai-shadow-score.json
```

Normal pytest and CI use fake providers only and never contact AvalAI, OpenAI,
or any other network service.

## Completed integration decision

The recorded integration gate required:

- 100% schema and exact-evidence validity;
- zero explicit prompt-injection invariant failures;
- material tone improvement, targeting about 0.20 absolute MAE or 20% relative;
- acts F1 regression no worse than 0.03;
- abstention over-claim must not worsen;
- about 90% repeat agreement on representative cases;
- explicit timeout, retry, cost ceiling, and deterministic fallback behavior.

Frozen 21-case evaluations of `gpt-5.6-terra` and the one bounded stronger
`gpt-5.6-sol` challenger both achieved perfect canonical/semantic/evidence
validity and zero transport failures. Neither improved tone over the
deterministic baseline, both exceeded the acts-regression tolerance, and Sol
introduced one prompt-injection invariant failure. Repeat/stability evaluation
was therefore not warranted for these candidates. The default runtime remains
deterministic; see
[`docs/EXPERIMENTS.md`](../../docs/EXPERIMENTS.md) for metrics, supports,
qualifications, and the frozen decision.
