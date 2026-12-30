# Embedding-v1 A5 freeze record

Canonical Track A report: [`EXPERIMENT.md`](EXPERIMENT.md)
(COMPLETE — REJECT for integration; representation-level conclusion
INCONCLUSIVE). This file is the pre-final freeze. No hybrid was
implemented.

This freeze was recorded **before** the frozen final diagnostic was encoded,
predicted or scored. After this point the A4 challenger is immutable for A5:
prototypes, labels, threshold, scoring rule, model, prefix, pooling and
normalisation must not change. No hybrid is implemented.

A5 is a confirmation run of the A4 candidate as-is. It is not a tuning cycle.
Any later change to the challenger would require a **new** confirmation set.

## 1. Freeze decision

**`NO HYBRID — insufficient development evidence`**

A4 found no defensible development trade-off that would justify routing rules.
FYI fired on all 24 development rows; REQUEST, APOLOGY, COMPLAINT, ESCALATION
and SOCIAL were not recovered at the precision-preserving threshold. A5
therefore runs the frozen semantic challenger alone.

## 2. Identity

| Field | Value |
|---|---|
| Experiment ID | `embedding-v1` |
| Block | A5 freeze, recorded 2026-08-31 before final access |
| Git HEAD | `63d8f3766d8d5616924fd6830c5eff87b0dc4dd6` |
| HEAD subject | `fix: harden threading and input validation` |
| Branch | `experiment/embedding-v1` |
| Tracked working-tree diff | `submission/output/quality_report.json` only (RSS / wall-time; non-semantic) |
| Untracked at freeze | A1–A4 experiment docs, `experiments/embedding_shadow/` (now `experiments/embedding/v1/`), A2–A4 tests; leftover `untitled folder/` is not part of the challenger |

## 3. Frozen representation (A3)

| Field | Value |
|---|---|
| Model | `intfloat/multilingual-e5-small` |
| Model revision | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Tokenizer revision | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Prefix | `query: ` |
| Pooling | mean |
| Normalisation | L2 |
| Dimension | 384 |
| Max length | 512 |
| Device | CPU |
| Backend | `transformers` AutoModel / AutoTokenizer |

## 4. Frozen challenger (A4)

| Field | Value |
|---|---|
| Method | Prototype family-centroid cosine margin |
| Decisions | Seven independent communicative acts; no argmax |
| Shared threshold | **0.04** |
| Threshold grid | `(-0.05, -0.02, 0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)` |
| Prototype-bank fingerprint | `9cdd09f5a24193791a765365a63d77939245fdcba5b05e6e5d713ab48fc3e8d1` |
| Hybrid | none |

Exact scoring formula:

```
score(x, act) = mean_cosine(x, positive family centroids)
              - mean_cosine(x, negative family centroids)
```

If an act has no negative prototype family, `score = positive similarity only`.
That scale mismatch is disclosed and is **not** repaired. If an act has no
positive family, it is ineligible. The score is a ranking margin, not a
probability.

Predict `act` iff the example is semantically supported and
`score(x, act) >= 0.04`.

Genuine `INSUFFICIENT_EVIDENCE` is a gold verdict, not a below-threshold score.
The challenger must not be used to invent gold acts on those rows.

## 5. Manifest and implementation hashes

| Object | SHA-256 |
|---|---|
| `prototype.jsonl` | `e0bed4261124319a59ef3554d3e9a65bf0fe404e3ca12f45485c7db25c4a8c8e` |
| `development.jsonl` | `ab2213fb45ebecd734112d016a356254f9335a8e6cb328d409630116a1d003c4` |
| `final_diagnostic.jsonl` | `413d134fa0770f37b39c4b0d14bb6521edb468831b3fc518a52991d1de22b7ae` |
| `semantic_challenger.py` | `c3f1a1238c6007d928dca974d6a7aec7d788b4d1e4ee0ba6dbf7543271291774` |
| `run_challenger.py` | `bd0e338fde7b2708f465c993f78d6d4e15dae046eddc2dea35d60881e3175b99` |
| `score_challenger.py` | `2fb21d6a4b8082d06274ba9e657b8e418b3f4142be7d88b4ea86dc5d4f2ba8ee` |
| `embedding_core.py` | `99681a3b8a8957950ce9733e99590ad722ffafeb3de7ffda29b8168f574ffabd` |
| `embedding_backend.py` | `15bc1502c37e1a8b901f21f2d74f3f837cd4250ce85c62bfc0f656e7be804db5` |
| `requirements.txt` | `93c4ab5f175d24229e46ec70a8ecaeb6db8b36e3f54d8005808044c060acbc92` |

Production `requirements.txt` remains `pytest==9.1.1`.

**Migration note (do not rewrite the table above).** Those appendix hashes
are the freeze-time snapshot, taken when the experiment lived under
`experiments/embedding_shadow/`. A later filesystem migration to
`experiments/embedding/v1/` changed path strings and repo-root depth in
some runner/support files (`run_challenger.py` docstring path,
`score_challenger.py` `ROOT` parents depth, `embedding_backend.py`
install-path error string). Those live bytes therefore no longer match the
appendix hashes. That is expected. Do **not** overwrite the freeze-time
hashes with post-move hashes.

Prediction-critical frozen assets remain unchanged: prototype, development,
and final JSONL; `scenario_families.json`; `semantic_challenger.py`;
threshold `0.04`; prototype-bank fingerprint
`9cdd09f5a24193791a765365a63d77939245fdcba5b05e6e5d713ab48fc3e8d1`;
and the final diagnostic SHA-256
`413d134fa0770f37b39c4b0d14bb6521edb468831b3fc518a52991d1de22b7ae`.
`embedding_core.py` is unchanged at the freeze hash. Unused
`embedding_core.ROOT` was left as-is because changing it would alter that
frozen file hash with no runtime effect.

## 6. Prototype-bank support at freeze

| Act | Positive families / examples | Negative families / examples |
|---|---:|---:|
| REQUEST | 3 / 8 | 3 / 9 |
| ESCALATION | 1 / 3 | 3 / 9 |
| APOLOGY | 1 / 3 | 1 / 3 |
| APPROVAL | 1 / 3 | 1 / 3 |
| COMPLAINT | 1 / 3 | 1 / 3 |
| FYI | 1 / 3 | **0 / 0** |
| SOCIAL | 1 / 3 | 1 / 3 |

## 7. A4 development metrics being confirmed against

At \(t = 0.04\), development-only, expected/forbidden contract:

| Metric | Value |
|---|---:|
| Macro precision | 0.2857 |
| Macro recall | 0.1905 |
| Macro F1 | 0.2143 |
| TP / FP / FN | 4 / 0 / 20 |

FYI fired on all 24 development rows. That behaviour is frozen, not patched.

## 8. Post-freeze prohibitions

Do not, in A5:

- alter prototypes or labels
- alter the threshold or the grid
- alter the scoring formula
- add FYI negatives
- change the embedding model, prefix, pooling or normalisation
- add routing / hybrid rules
- modify final-diagnostic examples
- rescore the same final set after a challenger change

A pure reproducibility rerun with this exact frozen configuration is allowed.
It must not influence tuning.

## 9. What A5 may still add

Experiment-local runner and scorer scripts, family-level reports, the public
calibration guard, and a provisional KEEP / REJECT / INCONCLUSIVE decision.
Those artefacts evaluate the frozen challenger. They are not part of the
challenger.
