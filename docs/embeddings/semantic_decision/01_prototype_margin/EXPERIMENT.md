# Embedding experiment — Track A (`embedding-v1`)

**Status: COMPLETE — REJECT (integration of this candidate)**

**Integration decision: REJECT**

**Representation-level conclusion: INCONCLUSIVE**

**Track B: NOT STARTED / NOT JUSTIFIED FOR THIS CANDIDATE**

This is the canonical reviewer-facing record of Track A. Family-level
synthesis: [`docs/embeddings/semantic_decision/FINAL.md`](../FINAL.md). Supporting block notes
are linked at the end; they are optional evidence, not a second decision.

The experiment rejects **this candidate** for integration:

`intfloat/multilingual-e5-small` (revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`)
+ prototype family-centroid multi-label classifier
+ shared threshold `0.04`

The tested semantic candidate is rejected for integration. This experiment
does not isolate the quality of the e5-small representation itself from the
sparse prototype design and inconsistent FYI score scale, so
representation-level conclusions remain inconclusive.

It does **not** establish that embeddings in general are unsuitable for email
semantics. Production inference is unchanged.

## Question

The deterministic act layer is precision-first. On public calibration every
act has precision 1.0000; remaining errors are recall (FYI, COMPLAINT,
ESCALATION, APOLOGY). The hypothesis was:

Semantic representations might recognise communicative intent across new
wording and languages better than the lexical/rubric baseline, without
breaking that precision boundary.

## Scope

Track A targeted only the seven communicative acts: REQUEST, APPROVAL, FYI,
APOLOGY, COMPLAINT, ESCALATION, SOCIAL.

Frozen controls, not in scope: tone axes, identity, threading, authored-region
extraction, workspace scope, permissions, profiles, structural relationships.

Similarity was never allowed to merge identities or publish relationship
edges. Predictions stayed in experiment sidecars. Nothing was routed into
`submission/output/`.

## Experimental design

1. **A1** freeze the production baseline and the experiment contract.
2. **A2** author new data with separated roles. The unit of leakage prevention
   is the **scenario family**, not the individual string. A family is one
   scenario root plus its translations. Counting three languages as three
   independent successes would measure retrieval of a memorised template.
3. **A3** freeze one embedding representation. No classification yet.
4. **A4** build one prototype-based multi-label challenger. Thresholds from
   development only. Public calibration was not a fit set.
5. **A5** freeze that challenger, skip hybrid (insufficient development
   evidence), run the confirmation set **once**, do not retune.
6. **A6** record REJECT, reproduce the frozen run, close Track A.

French and Dutch rows are synthetic, `translation_reviewed: false`. They
support cross-language **consistency** checks only, not real-world FR/NL
accuracy.

The previously sealed adversarial lockbox is regression-only. It is **not** a
fresh `embedding-v1` holdout.

## Baseline

Commit `63d8f3766d8d5616924fd6830c5eff87b0dc4dd6`. Fresh public calibration
from `./tools/run_full.sh`:

| Metric | Result |
|---|---:|
| Identity pair 3-class macro-F1 | 0.9101 |
| Hard-merge precision | 1.0000 |
| Mean per-axis MAE | 0.5775 |
| Worst-axis MAE | 0.8310 |
| Mean off-by-one accuracy | 0.9099 |
| Acts macro-F1 | 0.9362 |
| Abstention F1 | 0.9000 |
| Over-claim | 0.0000 |
| Coverage of scorable | 0.9718 |

Every public act had precision 1.0000. The eight production semantic artefacts
remained byte-identical through Track A. Production `requirements.txt`
remained `pytest==9.1.1`. Embedding packages live only in
`experiments/embeddings/semantic_decision/01_prototype_margin/requirements.txt`.

Public calibration is a **guard**, not the same sample as the synthetic final
diagnostic. Do not compare 0.9362 with the confirmation F1 as if they were one
dataset.

## Candidate

| Field | Value |
|---|---|
| Model | `intfloat/multilingual-e5-small` |
| Revision (model and tokenizer) | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Prefix | `query: ` (model-card classification / symmetric-features rule) |
| Pooling / normalisation | mean / L2 |
| Dimension / max length / device | 384 / 512 / CPU |
| Backend | `transformers` AutoModel / AutoTokenizer; not sentence-transformers |
| Input | A2 authored `text` only; never `raw_body`, quotes, or headers |
| Over-length | rejected, not silently truncated |
| Classifier | no trained neural head; prototype family centroids |
| Decisions | seven independent thresholds; no argmax |
| Score | mean cosine to positive family centroids minus mean cosine to negative family centroids |
| FYI exception | no negative prototype family, so `score = pos_sim` on a different scale |
| Shared threshold | `0.04`, selected on development from a frozen grid |
| Hybrid | none |

The score is a ranking margin, not a probability or calibrated confidence.
The model was a frozen starting candidate, not a claimed best embedding.

Prototype support was sparse: only REQUEST had three independent positive
families; FYI had **zero** negative families.

## Development result (A4)

24 examples / 8 families. Contract metrics at \(t = 0.04\):

| Macro-P | Macro-R | Macro-F1 | TP / FP / FN |
|---:|---:|---:|---:|
| 0.2857 | 0.1905 | 0.2143 | 4 / 0 / 20 |

FYI fired on all 24 development rows. REQUEST, APOLOGY, COMPLAINT, ESCALATION
and SOCIAL were not recovered at the precision-preserving cut. Lower
thresholds bought recall by creating forbidden-act fires. That is not a
defensible hybrid: there was no semantic arm that recovered new acts without
broad overfire. Hybrid was therefore skipped before opening final.

## Final confirmation (A5)

One frozen run. 57 texts / **19 independent families**. SHA-256
`413d134fa0770f37b39c4b0d14bb6521edb468831b3fc518a52991d1de22b7ae`.
Coverage 57/57.

Row-level contract metrics (translations are not independent evidence):

| | Semantic \(t=0.04\) | Aligned `score_acts` on the same `text` |
|---|---:|---:|
| Macro-P | 0.2000 | 0.1429 |
| Macro-R | 0.1667 | 0.0159 |
| Macro-F1 | 0.1224 | 0.0286 |
| TP / FP / FN | 7 / 11 / 32 | 1 / 0 / 38 |
| Unscored extras | 45 | 0 |
| Insufficiency over-claim rows | 6 | 0 |

The aligned lexical baseline is near-zero **by construction**: A2 avoided
rule-encoded surfaces. That comparison is a diagnostic, not proof that
embeddings beat production.

Independent-family result:

- FYI predicted on **19/19** families
- **zero** genuinely useful independent semantic recoveries
- three families with definite forbidden-act failures (short-neutral FYI,
  greeting-only insufficiency, automated acknowledgement)
- 17/19 families language-consistent, mostly because every language predicted FYI

Apparent FYI “wins” (relocation notice, numbering change) are the same default
label that also fired on controls. They are not two new semantic recoveries.

## Failure analysis

Mechanism-level, not phrase-level.

**FYI scale and prototype support (demonstrated).** With no negative
centroids, FYI scores are raw positive cosine (~0.80–0.90) while every other
act uses a near-zero margin. A shared threshold that is conservative for
REQUEST is trivial for FYI. Gold FYI and forbidden/unscored FYI overlap.

**Topic similarity versus communicative intent (demonstrated on this
candidate).** COMPLAINT gold scores were weak or inverted on development.
Final REQUEST gold margins stayed below 0.04, including the explicit-request
family. Near-negatives that withheld REQUEST or COMPLAINT still received FYI.

**REQUEST failure.** Neither explicit nor indirect final REQUEST families
cleared the frozen threshold.

**APOLOGY failure.** Both apology families missed. Sympathy correctly did not
fire APOLOGY; that near-negative pass does not offset the misses.

**Complaint versus escalation.** Ordinary complaints missed COMPLAINT.
ESCALATION recovered only on French FD07, just above 0.04; English and Dutch
missed. Unstable, not a family-level win.

**Social / status confusion.** The social-invitation family was labelled FYI.
Short-neutral content that **forbids** FYI still received it.

**Insufficiency over-claim (demonstrated).** Greeting-only and automated
controls, labelled `INSUFFICIENT_EVIDENCE`, still received FYI (and some
APPROVAL). Below-threshold empty output is not the same as genuine
insufficiency; this candidate treated empty evidence as status language.

**No precision-preserving signal.** The public baseline’s value is precision
1.0. This candidate’s confirmation behaviour is default-FYI plus control
over-claim. That is the opposite trust profile.

Likely contributing causes that were **not** isolated as single variables:
sparse prototype families for six of seven acts; unreviewed synthetic
translations; a small confirmation set. A new iteration would have to treat
those as design constraints, not as excuses to retune this run.

## Decision

**Integration decision: REJECT**

**Representation-level conclusion: INCONCLUSIVE**

The tested semantic candidate is rejected for integration. This experiment
does not isolate the quality of the e5-small representation itself from the
sparse prototype design and inconsistent FYI score scale, so
representation-level conclusions remain inconclusive.

It produced no genuinely useful recovery across the 19 independent final
scenario families and introduced over-claim behaviour on controls. The
existing deterministic runtime therefore remains unchanged.

This rejects integration of this exact candidate, not embeddings as a general technique.

Track B is not started for this candidate. There is no runtime integration
path.

## What would justify a new iteration?

Not a patch of this run. Any change to prototypes, scoring, threshold, or
model after seeing final would need a **new** confirmation set.

A genuinely new Track A iteration might, depending on the question:

- add independent **negative FYI** families before any shared-threshold design;
- use a scoring rule whose act scores share a scale;
- train a lightweight head only if there are enough independent labelled
  families to support it without leaking the confirmation set;
- obtain independently reviewed multilingual labels before claiming FR/NL
  accuracy;
- compare a different frozen embedding model only as a **new** experiment,
  not by reusing this final diagnostic.

These are options, not a prescribed Track B.

## Limitations

- Few independent families (14 prototype / 8 development / 19 final).
- Prototype support rests on one family for six of seven acts.
- FYI had no negative prototype support.
- FR/NL translations are synthetic and unreviewed.
- Text-only `score_acts` on authored snippets is not full production inference
  (no headers, no chase-count).
- The final diagnostic was written to include novel wording and near-negatives;
  it is a hard slice, not a public-calibration replica.
- No statistical significance claim.

## Reproducibility

Paths below use the current standalone layout. Historical identifiers, dates,
freeze-time digests and measured results above retain their original meaning;
they are not measurements of the subsequently hardened production code.
The data-validation and checksum commands need no model. The optional development
commands require the separate embedding environment and may download the frozen
model; they are not part of the normal release quality gate.

Python 3.11, repository root. Embedding commands need the experiment
environment in `experiments/embeddings/semantic_decision/01_prototype_margin/requirements.txt`. Ordinary
`./tools/run_full.sh` does not.

```sh
# A1 / production guard
./tools/run_full.sh

# A2 data roles
python3 experiments/embeddings/semantic_decision/01_prototype_margin/validate_data.py
shasum -a 256 -c experiments/embeddings/semantic_decision/01_prototype_margin/data/FINAL_DIAGNOSTIC_SHA256.txt

# A3 representation smoke (prototype + development only)
python3 experiments/embeddings/semantic_decision/01_prototype_margin/run_embedding_smoke.py \
  --output-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/embedding_smoke

# A4 development challenger (does not load final)
python3 experiments/embeddings/semantic_decision/01_prototype_margin/run_challenger.py \
  --output-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/development
python3 experiments/embeddings/semantic_decision/01_prototype_margin/score_challenger.py \
  --run-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/development

```

### Historical confirmation invocation — reference only

This records the completed A5 workflow using migrated paths for navigation.
It is not a current validation instruction: do not rerun the confirmation or
use its results to retune. The recorded A6 reproduction below is historical.

```text
# A5 frozen confirmation (threshold 0.04; no grid search)
python3 experiments/embeddings/semantic_decision/01_prototype_margin/run_final_diagnostic.py \
  --output-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/final_diagnostic
python3 experiments/embeddings/semantic_decision/01_prototype_margin/score_final_diagnostic.py \
  --run-dir experiments/embeddings/semantic_decision/01_prototype_margin/runs/final_diagnostic
```

Machine-readable snapshot:
[`experiments/embeddings/semantic_decision/01_prototype_margin/experiment_summary.json`](../../../../experiments/embeddings/semantic_decision/01_prototype_margin/experiment_summary.json).

The original protocol allowed an identical-config reproduction. That historical
allowance does not authorise reopening confirmation during release verification.
Changing the challenger after seeing final requires a new experiment.

A6 reproduction (2026-08-31T14:05:55Z): same model revision, threshold 0.04,
bank fingerprint, 57/57 coverage, identical predicted act lists, macro-F1
0.1224, 0 genuine useful families. Timing differed; semantics did not.

## Ownership questions

Short prompts the author should be able to answer from the code, without a
scripted essay.

1. **Authored input.** Why does the encoder use only the A2 `text` field, and
   what goes wrong if quoted history or `raw_body` is embedded instead?
2. **E5 representation.** Why is the prefix `query: `, and what do mean
   pooling and L2 normalisation actually do to the vector used in cosine?
3. **Family centroids.** Why average embeddings inside a `scenario_family_id`
   before scoring, rather than treating each translation as its own prototype?
4. **Shared threshold.** Why was one threshold used for all seven acts, and
   why did A2’s development support make per-act thresholds unjustified?
5. **Freeze rule.** After A5, why can FYI negatives not simply be added and
   the same final diagnostic rescored?

Walk-throughs to prepare:

- **Apparent success:** `final_fd04_en` (FYI relocation) — from text, through
  FYI `pos_sim`, through \(t=0.04\), to why family-level scoring still rejects
  it as a useful recovery.
- **Failure:** `final_fd10_en` (greeting-only insufficiency) — from empty
  evidence, through FYI/APPROVAL scores, to forbidden-act over-claim.

## Supporting documents

Read this file first. The rest are block diaries:

| Document | Block |
|---|---|
| [`BASELINE.md`](BASELINE.md) | A1 freeze |
| [`DATASET.md`](DATASET.md) | A2 data roles |
| [`REPRESENTATION.md`](REPRESENTATION.md) | A3 encoder |
| [`CHALLENGER.md`](CHALLENGER.md) | A4 development |
| [`A5_FREEZE.md`](A5_FREEZE.md) | A5 pre-final freeze |
| [`FINAL.md`](FINAL.md) | A5 confirmation numbers |

Experiment code: [`experiments/embeddings/semantic_decision/01_prototype_margin/`](../../../../experiments/embeddings/semantic_decision/01_prototype_margin).
