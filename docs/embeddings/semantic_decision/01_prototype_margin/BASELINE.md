# Embedding experiment baseline — `embedding-v1`

> Publication note: this is a historical baseline snapshot. Its input hashes and
> metrics describe the original evaluation dataset, which is not redistributed.
> See [PUBLICATION.md](../../../PUBLICATION.md).

Canonical Track A report: [`EXPERIMENT.md`](EXPERIMENT.md)
(COMPLETE — REJECT). This file is the A1 freeze diary.

Frozen baseline snapshot for Block A1 of the Email Semantics Embedding Roadmap
v1. This document records the state that every later embedding measurement is
compared against. At the A1 snapshot, no embedding code, dependency, or model
exists yet.

All numbers here come from one fresh execution of the existing quality gate on
the commit named below. They are public calibration results on the supplied
synthetic corpus, not hidden-set or real-world performance claims.

## 1. Identity and provenance

| Field | Value |
|---|---|
| Experiment ID | `embedding-v1` |
| Block | A1 — freeze the baseline and experiment contract |
| Baseline commit SHA | `63d8f3766d8d5616924fd6830c5eff87b0dc4dd6` |
| Baseline commit subject | `fix: harden threading and input validation` |
| Branch | `experiment/embedding-v1` (created from the commit above) |
| Upstream | `origin/main` at the same SHA |
| Remote | project GitHub remote recorded at A1 (personal namespace omitted) |
| Execution date | 2026-08-31 (gate run 09:37:25Z – 09:38:13Z) |
| Working tree at execution | clean except for `submission/output/quality_report.json` (see §7) |

## 2. Runtime environment

| Field | Value |
|---|---|
| Interpreter used by the gate | `.venv/bin/python`, CPython 3.11.9 (main, Feb 2 2026, 10:10:37) [Clang 17.0.0] |
| System `python3` (not used by the gate) | CPython 3.10.11 |
| Platform | `macOS-26.6.1-arm64-arm-64bit` (Darwin 25.6.0, build 25G76) |
| Architecture | arm64, 12 logical CPUs, 25769803776 bytes total memory |
| Pinned Docker reference environment | `python:3.11.15-slim-bookworm`, `PYTHONHASHSEED=0`, `TZ=UTC` |

`tools/run_full.sh` prefers `.venv/bin/python` when it is executable, so the
3.11.9 virtual environment — not the 3.10.11 system interpreter — produced this
baseline. Any A2+ run must use the same interpreter for comparability.

### Production dependency surface

`requirements.txt` contains exactly one entry:

```
pytest==9.1.1
```

The production runtime is offline and pure standard library. `quality_report.json`
records `external_dependencies.used = false` and `llm_usage.calls = 0`.

### Full virtual-environment inventory

The `.venv` additionally carries the development-only LLM shadow harness
dependencies. None of them is imported by the production pipeline.

```
annotated-types==0.8.0   anyio==4.14.2        certifi==2026.7.22
distro==1.9.0            h11==0.16.0          httpcore==1.0.9
httpx==0.28.1            idna==3.18           iniconfig==2.3.0
jiter==0.16.0            openai==1.109.1      packaging==26.3
pluggy==1.6.0            pydantic==2.13.4     pydantic_core==2.46.4
Pygments==2.20.0         pytest==9.1.1        sniffio==1.3.1
tqdm==4.70.0             typing-inspection==0.4.4
typing_extensions==4.16.0
```

## 3. Input, reference, and output identifiers

### Inputs

| Item | Value |
|---|---|
| `data/input` files (excluding `.DS_Store`) | 403 |
| `data/input/corpus` `.eml` files | 402 |
| `data/input/source_ledger.jsonl` sha256 | `eefd78f5a16182637b0d3bdf6a50a2bd82b34b0d0104f037328562c756a77ae5` |
| Corpus manifest sha256 | `7a21dc67f2580eab60d6481b8baaef414308ee8ea4281aea3c44994e8cd5e509` |
| `data/input` manifest sha256 | `a9a3d0543f72ee26e1b32e72fb82e197046e8f64a0cf4104ea5dc38f05490d91` |

Manifest hashes are the sha256 of the sorted `"<file sha256>  <posix path>\n"`
listing, so they change if any file content, name, or set membership changes.

Ledger scope distribution: one organisation, two workspaces (253 and 149
messages; identifiers removed for publication), single source system `outlook`.

### Reference labels

| File | sha256 | Rows |
|---|---|---:|
| `data/reference/public_tone_labels.jsonl` | `7a92ddf866fbbceb8472136a854040991c2ab5a180fa0fc5f0027cb6963822e2` | 80 |
| `data/reference/public_party_pairs.jsonl` | `5225e729b4cbdd543060f5a7f1a8dbf8eb019415bf680fe60620b043491ea81e` | 82 |
| `data/reference/dataset_profile.json` | `a4e27aa9cd71f634355c011e0dc9fd4210892f3789ec571540e5a92d77a96845` | — |
| `data/reference/SYNTHETIC_ATTESTATION.json` | `04ba17751182af15414b46af83dcc79ed8782627099555d4eb0dee385b6ac9d2` | — |

Observed label support, read from the files rather than from prose:

- Tone rows by language: `en` 48, `nl` 26, `fr` 6.
- Tone rows by verdict: 71 scorable, 9 insufficient-evidence.
- Act positive support: REQUEST 23, APPROVAL 20, FYI 9, APOLOGY 7, COMPLAINT 5, ESCALATION 5, SOCIAL 3.
- Party-pair labels: DIFFERENT_PARTY 40, SAME_PARTY 24, POSSIBLE_SAME_PARTY 18.

The `fr` subgroup (6 rows) and SOCIAL (3 positives) are too small to carry a
generalisation claim on their own. This constrains what A5 may conclude.

### Configuration fingerprint

`configuration_fingerprint`: `f7863cd3c2735c54d5b63814b83b951b44b87472557e84a18989c03bdbf3bea3`

Computed over `submission/src/{authored,common,identity,input_paths,message_classification,pipeline,profiles,source_text,thread_resolution,tone}.py`,
`tools/authored_region.py`, and `requirements.txt`. Adding an embedding package
to `requirements.txt` would change this fingerprint even with no behavioural
change, which is one more reason to keep A-track dependencies out of that file.

### Baseline semantic output hashes

These eight files are the baseline artifacts. All eight are byte-identical to
their committed versions at `63d8f37`.

| Artifact | sha256 |
|---|---|
| `party_assignments.jsonl` | `7535ab8521eb73ff94e4a9e3cbbe19159734961ba18f82bf88edb4b6761bcec0` |
| `canonical_parties.jsonl` | `6233b068f05772b71d6d7b3edc5da3720d548a898590a6d48d01348520fc7af4` |
| `possible_same_party.jsonl` | `124a45bfdbc403653a70f22101e01683a2893f498594060108db380a474b4d50` |
| `message_participants.jsonl` | `6762fc318398e7ac3653641b7a637d3f6ac2108d0d369ae5997093ef3637b87b` |
| `tone_observations.jsonl` | `c210b5e22a809b8c637d722f5be925a74cae35e7163e52b4413c5ad2a5728710` |
| `relationship_tone_profiles.jsonl` | `225e5d43deec78a478c7708a8b90171df677bfad7a7e85326a2079c53bdfa195` |
| `relationship_edges.jsonl` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` (empty file, by design) |
| `authored_region_report.jsonl` | `95d9badec46eae71dc109bb08459353f5a4af402dabe56db0767612af6d67e63` |

`authored_region_report.jsonl` is the authored-text identifier for this
experiment: its hash pins the exact authored spans and offsets any embedding arm
must consume. If it changes, preprocessing changed and no gain may be attributed
to embeddings.

## 4. Fresh baseline metrics

Command: `./tools/run_full.sh`. Result: **PASS**, `==> Full run completed successfully`.

### Public calibration snapshot

| Metric | Direction | Threshold | Fresh result | README snapshot | Match |
|---|---|---:|---:|---:|:--:|
| Identity pair 3-class macro-F1 | min | 0.80 | 0.9101 (0.9100775193798448) | 0.9101 | yes |
| Hard-merge precision | min | 0.97 | 1.0000 | 1.0000 | yes |
| Mean per-axis MAE (abstention-penalised) | max | 0.70 | 0.5775 (0.5774647887323943) | 0.5775 | yes |
| Worst-axis MAE | max | 0.90 | 0.8310 (0.8309859154929577) | 0.8310 | yes |
| Mean per-axis off-by-one accuracy | min | 0.80 | 0.9099 (0.9098591549295774) | 0.9099 | yes |
| Acts macro-F1 | min | 0.70 | 0.9362 (0.9362332112332112) | 0.9362 | yes |
| Abstention F1 | min | 0.70 | 0.9000 | 0.9000 | yes |
| Over-claim rate | max | 0.10 | 0.0000 | 0.0000 | yes |
| Coverage of scorable messages | min | 0.90 | 0.9718 (0.971830985915493) | 0.9718 | yes |

All nine gates pass; the scorer reports `"pass": true`.

### Per-act detail (the Track A target)

| Act | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| APPROVAL | 1.0000 | 1.0000 | 1.0000 | 20 |
| SOCIAL | 1.0000 | 1.0000 | 1.0000 | 3 |
| REQUEST | 1.0000 | 0.9565 | 0.9778 | 23 |
| APOLOGY | 1.0000 | 0.8571 | 0.9231 | 7 |
| COMPLAINT | 1.0000 | 0.8000 | 0.8889 | 5 |
| ESCALATION | 1.0000 | 0.8000 | 0.8889 | 5 |
| FYI | 1.0000 | 0.7778 | 0.8750 | 9 |

Precision is 1.0000 on every act; all act error is recall. The headroom is
concentrated in FYI, COMPLAINT, ESCALATION, and APOLOGY, i.e. 26 positives
total. A semantic challenger that raises recall at the cost of act precision
would regress this baseline even if macro-F1 moved little.

### Per-axis tone detail (Track A control, must not change)

| Axis | Penalised MAE | Off-by-one accuracy | n | n scored |
|---|---:|---:|---:|---:|
| urgency | 0.1549 | 0.9718 | 71 | 69 |
| directness | 0.5634 | 0.8873 | 71 | 69 |
| warmth | 0.5775 | 0.9296 | 71 | 69 |
| deference | 0.7606 | 0.8873 | 71 | 69 |
| formality | 0.8310 | 0.8732 | 71 | 69 |

### Abstention detail

| Field | Value |
|---|---:|
| Precision | 0.8182 |
| Recall | 1.0000 |
| F1 | 0.9000 |
| True abstain | 9 |
| Dodge | 2 |
| Over-claim | 0 |
| Coverage of scorable | 0.9718 |

### Identity detail

Confusion: `SAME_PARTY->SAME_PARTY` 24, `DIFFERENT_PARTY->DIFFERENT_PARTY` 40,
`POSSIBLE_SAME_PARTY->POSSIBLE_SAME_PARTY` 12, `POSSIBLE_SAME_PARTY->DIFFERENT_PARTY` 6.
Missing assignments 0. Per class: SAME_PARTY F1 1.0000, DIFFERENT_PARTY F1
0.9302 (precision 0.8696, recall 1.0000), POSSIBLE_SAME_PARTY F1 0.8000
(precision 1.0000, recall 0.6667).

### Volume and structural counts

`validate_submission.py` status PASS, 0 findings: 402 messages, 833 occurrences,
833 party assignments, 25 canonical parties, 3 possible-same-party records, 402
tone observations, 379 scored observations, 64 relationship-tone profiles, 0
relationship edges.

Input validation PASS (0 findings, 402 EML / 402 messages). Synthetic dataset
validation PASS (405 files scanned, 4452 text values, 0 findings).

### Integrity and coverage ratios

Scope violations 0. Tone keys in identity outputs 0. Recorded invariant
violations 0. Occurrence assignment, party membership, membership uniqueness,
message participation, tone observation, evidence-span validity (379/379), and
profile-provenance validity (64/64) are all rate 1.0.

## 5. Test results

| Field | Value |
|---|---|
| Command | `.venv/bin/python -m pytest -q` |
| Passed | 178 |
| Skipped | 1 |
| Failed | 0 |
| Errors | 0 |
| Duration | 38.40 s inside the gate (36.94 s on a standalone confirmation run) |

The single skip is intentional and gated:
`tests/test_adversarial_lockbox.py:8 — "sealed lockbox; set EMAIL_PIPELINE_RUN_LOCKBOX=1
only at final feature freeze"`. Per the roadmap, the lockbox has already been
opened historically, so it may serve as regression protection but must not be
presented as a fresh holdout for `embedding-v1`.

## 6. Determinism, runtime, and memory

| Field | Value |
|---|---|
| Deterministic hash agreement | 8/8, rate 1.0, `mismatches: []` |
| `check_committed_outputs.py` | `Committed semantic outputs: 8/8 match` |
| Full gate wall time | 48.39 s real / 45.97 s user / 1.91 s sys |
| Pipeline-only wall time | 2.537616 s |
| Peak RSS | 34799616 bytes (~33.2 MiB), via `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss` |

Output freshness is confirmed twice: the committed artifacts matched a fresh
production run *before* the output directory was cleared, and the regenerated
artifacts hash-matched the committed ones *after* regeneration.

## 7. Discrepancies

**Metric discrepancies against the README snapshot: none.** All nine documented
values reproduce exactly at full printed precision.

Two items are worth recording, neither of which is unexplained:

1. **`submission/output/quality_report.json` differs from its committed
   version.** The diff is two fields only:
   `peak_rss_bytes` 34947072 → 34865152 → 34799616 and `pipeline_wall_seconds`
   2.784638 → 2.359219 → 2.537616 across the committed value, the pre-existing
   working-tree value, and this run. These are host-dependent timing and memory
   measurements. `quality_report.json` is explicitly not a semantic production
   artifact and is not covered by `check_committed_outputs.py`, whose eight
   semantic files all matched byte for byte. Resolved: expected measurement
   noise, not semantic drift.

2. **A sandboxed first attempt at the gate aborted; the unsandboxed re-run is
   the baseline.** The first invocation failed at `==> Clearing previous outputs`
   with `find: sysconf(_SC_ARG_MAX): Operation not permitted` / `find: no space
   for arguments`. This is an execution-sandbox restriction on the
   `find ... -exec rm -rf {} +` form in `tools/run_full.sh`, not a repository
   defect — the same `sysconf` call had already failed for an unrelated `xargs`
   invocation in the same sandbox. Nothing was deleted, the output directory was
   verified intact, and the gate was re-run without the restriction, where it
   completed successfully. No check was bypassed, skipped, or weakened, and
   `run_full.sh` was not modified. Resolved.

There is one honest environment caveat to carry forward, not a discrepancy: the
gate ran on CPython 3.11.9 / macOS arm64, while the pinned reference container
is `python:3.11.15-slim-bookworm`. The two were not cross-validated in A1.
Cross-device floating-point identity must therefore be qualified rather than
promised, exactly as B6 requires.

## 8. Confirmation of unchanged production behaviour

- No file under `submission/src/` was read-modified; no production source was edited.
- No file under `tools/` was edited, including `run_full.sh`.
- No file under `data/` was edited. Public labels and official input data are untouched.
- No tone or identity rule was tuned.
- No embedding code, package, model, or cache was added. `requirements.txt` still contains only `pytest==9.1.1`.
- All eight semantic artifacts hash-match commit `63d8f37`; determinism is 8/8.
- `git status` shows exactly one tracked modification, `submission/output/quality_report.json`, limited to the two non-semantic measurement fields in §7.
- The only file added by A1 is this document.
- Nothing was committed, pushed, or tagged.

The original submitted revision remains reproducible from `63d8f37`.

---

# Experiment contract — `embedding-v1`

Declared before any model work, so that later results are judged against
pre-registered intent rather than post-hoc rationalisation.

## Scope

- Track A initially targets the **seven communicative acts** (REQUEST, APPROVAL, FYI, APOLOGY, COMPLAINT, ESCALATION, SOCIAL).
- The **five ordinal tone axes** (warmth, formality, directness, urgency, deference) remain unchanged baseline outputs. In Track A they are controls, not targets. Unchanged tone MAE is an invariant being verified, never evidence that embeddings model tone.
- The following must **not** change: identity resolution, threading, authored-region extraction, organisation/workspace scope, permissions, directional relationship-tone profiles, and structural relationship publication.
- Preprocessing is frozen at the baseline: existing authored-region extraction, quote/signature exclusion, and source-offset mapping are reused as-is. Automatic-message and genuine-insufficiency guards stay active in every arm; difficult examples are evaluated, not removed from denominators.

## Hypothesis

Semantic representations may improve communicative-act recognition across
paraphrases and languages, while deterministic lexical and structural rules may
remain better for exact cues, negation, abstention, and evidence boundaries.

Given the baseline's act precision of 1.0000 on all seven acts, the specific
testable expectation is that a semantic arm can recover recall on FYI,
COMPLAINT, ESCALATION, and APOLOGY without introducing false positives.

## Initial arms

1. **Existing deterministic baseline** — the frozen state recorded in this document.
2. **Frozen embedding semantic challenger** — no fine-tuning; predictions land in sidecar experiment outputs only.
3. **At most one hybrid policy**, later, and only if development evidence justifies it. It must be defined prospectively, before final-set predictions are viewed.

A6 outcome: development evidence did not justify a hybrid. Track A is
**COMPLETE — REJECT** for integration of this candidate.
Representation-level conclusion: **INCONCLUSIVE**. Track B was not started. See
[`EXPERIMENT.md`](EXPERIMENT.md).

## Constraints

- Multi-label acts remain **independent** decisions. A single argmax classifier is unsuitable; one email may be both APOLOGY and REQUEST.
- Similarity must **never** cause an identity merge or structural relationship publication. It may at most produce review candidates, and not in Track A.
- Public calibration must not be used as training or threshold-fitting data and then reported as generalisation. Fit, development, and final evaluation roles stay separate, with results reported separately rather than averaged into one headline.
- Prototype or reference examples are references, not evidence spans from the email under evaluation. Word-level explanations must not be fabricated from cosine similarity.
- No new LLM experiment. Historical LLM numbers are context only, not a third arm.
- No vector database. No API or service layer. No fine-tuning. No graph database. No model leaderboard.
- Over-length inputs are not silently truncated. For Track A they are declared unsupported by the semantic arm and fall back to unchanged rules with an explicit reason; semantic coverage and fallback reasons are reported.
- Cache entries are scoped by organisation/workspace and configuration. No private vectors or email texts are committed.

## Dependency rule

The production runtime stays lightweight and offline. Embedding or model
packages must **not** be added to `requirements.txt` during A1 — and doing so
would also perturb `configuration_fingerprint`. If needed later, they belong in
an experiment-specific dependency file or optional extra, so that the rule-only
pipeline and the ordinary CI run keep working with no model present and no
download.

## Stop rule for A1

Do not proceed to embedding implementation if the baseline cannot be reproduced,
or if an environment or output discrepancy remains unexplained.

**Status: satisfied.** The gate passed, all nine public metrics reproduced
exactly, all eight semantic artifacts are byte-identical with 8/8 determinism,
178 tests passed with one intentional gated skip, and both observed
discrepancies are explained and non-semantic. A1 is clear to close; A2 is a
separate, explicitly requested step.

## Subsequent blocks on this branch

Block A2 is recorded in [`docs/embedding/v1/DATASET.md`](DATASET.md) and
Block A3 is recorded in
[`docs/embedding/v1/REPRESENTATION.md`](REPRESENTATION.md). A2 added the
experiment data roles under `experiments/embedding_shadow/` (now `experiments/embedding/v1/`); A3 added the
experiment-only representation layer, smoke runner and one additional test
module. The suite on this branch now reports 202 passed with the same single
gated lockbox skip. The 178-test figure above remains the correct count for
baseline commit `63d8f37`. All nine public metrics, all eight semantic output
hashes and the 8/8 determinism result are unchanged.

## Decision vocabulary reserved for A6

KEEP, HYBRID, REJECT, INCONCLUSIVE — as defined in the roadmap. The provisional
screening target is +0.03 absolute final acts macro-F1 with no more than 0.01
absolute public-calibration regression, no critical invariant failure, no new
over-claim in the automated and quote-only controls, and improvement on at least
two independent scenario families. These are pragmatic experiment thresholds,
not statistical guarantees. If uncertainty dominates, the decision is
INCONCLUSIVE rather than a winner selected from noise.
