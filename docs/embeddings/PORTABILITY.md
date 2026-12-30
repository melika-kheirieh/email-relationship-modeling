# Embedding experiment portability

Engineering/reproducibility only. Semantic-decision experiments are **CLOSED**
with **no production integration**. Program synthesis:
[`FINAL.md`](FINAL.md). Historical scientific closeout:
[`semantic_decision/FINAL.md`](semantic_decision/FINAL.md).

This document is how to rebuild the CPU experiment image and load the three
frozen Hugging Face snapshots. It is not a first screen, first confirmation,
or fresh held-out evaluation.

The portability smoke uses only the neutral string:

`Portable embedding runtime smoke test.`

It does not read historical v1 `final_diagnostic`, historical v2
`model_screen`, historical v3 `confirmation.jsonl`, the adversarial lockbox,
public calibration, or production email fixtures.

## Contract

| Mode | Status |
|---|---|
| CPU-only experiment image | **VERIFIED** |
| Cached-offline Docker (`--network none`) | **VERIFIED** |
| Normal online load using a populated persistent cache | **VERIFIED** (zero weight-blob growth) |
| Completely cold-cache first download | **EXPECTED / structurally supported** — not re-run here, to avoid a redundant multi-GB fetch of snapshots that already exist on the host |

Cached-offline portability is **not** downgraded because the cold download
was skipped.

Target: protocol reproducibility and expected metric/numerical equivalence
on CPU. **Not** bit-for-bit identical embeddings across machines, CPU
architectures, or BLAS libraries.

## Prerequisites

- Docker
- The dedicated image `email-embedding-eval` (build command below)
- For cached-offline or cache-hit online runs: a **complete** Hugging Face
  hub cache that includes blobs, not only `snapshots/` (those entries are
  often symlinks into `blobs/`)
- Internet is required only for image build and for an authorised first
  model download into an empty cache

Production `Dockerfile` / `tools/run_full.sh` stay independent. They do
not install embedding packages.

## Hugging Face cache

Inside the image, `HF_HOME=/models/huggingface`. Mount a complete host
cache there. Do not copy `snapshots/` alone.

Verified host location on the development machine:

`$HOME/.cache/huggingface`

That directory already contained the three exact pinned snapshots. Docker
smokes mounted it as `/models/huggingface`.

A repo-local `.hf-cache/` is gitignored and is a valid dedicated cache
**after** an authorised first download or after copying a complete hub
tree. Do not point Docker at an unused leftover such as
`.hf-cache-docker-smoke` (a second copy of the frozen hubs, not the
canonical cache used in the verified smokes).

Weights are **not** in git and are **not** baked into the image.

## Frozen models

| Key | Repository | Model and tokenizer revision | Expected dim |
|---|---|---|---|
| `e5_small` | `intfloat/multilingual-e5-small` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | 384 |
| `e5_base` | `intfloat/multilingual-e5-base` | `d128750597153bb5987e10b1c3493a34e5a4502a` | 768 |
| `qwen3_06b` | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | 1024 |

No `main`. No floating latest. `trust_remote_code` is false.

Approximate complete hub footprints (this machine, `du -sh`):

| Model | Hub directory |
|---|---|
| e5-small | ~470 MB |
| e5-base | ~1.1 GB |
| Qwen 0.6B | ~1.7 GB (includes leftover `.incomplete` shards beside a complete weight blob) |
| Total | ~3.3 GB |

Local snapshot trees did not include LICENSE files. Declared redistribution
permission is **NOT VERIFIED** from cache contents. Do not treat a
successful runtime download as a license grant.

## Build the CPU image

```sh
docker build -f docker/Dockerfile.embedding -t email-embedding-eval .
```

Torch is installed first from `https://download.pytorch.org/whl/cpu` at
`torch==2.13.0`, then the remaining pins in
`docker/requirements.embedding.txt` (no torch line, so pip cannot replace
the CPU wheel with a CUDA build). `docker/verify_cpu_torch.py` fails the
build if CUDA is available or if `nvidia-*` / Triton / NCCL packages are
present.

Verified image runtime: Python 3.11.15, Linux aarch64, `torch==2.13.0+cpu`,
`torch.cuda.is_available() == False`, `transformers==5.16.1`,
`tokenizers==0.23.1`, `numpy==2.4.6`, `scikit-learn==1.6.1`. Image size
about 1.8 GB **without** model weights.

## Cached-offline smoke (verified)

```sh
docker run --rm \
  --network none \
  -v "$HOME/.cache/huggingface:/models/huggingface:ro" \
  -e HF_HOME=/models/huggingface \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e HF_HUB_DISABLE_TELEMETRY=1 \
  email-embedding-eval \
  python tools/embedding_portability_smoke.py
```

This loaded e5-small, e5-base, then Qwen sequentially (not all three in
RAM at once). `--network none` plus offline Hub flags mean no Hub access.
Measured on the Linux aarch64 image with the toy text above:

| Key | Model / tokenizer revision | Device | Dim | Finite | Truncated | L2 | Tokens | Peak RSS after load |
|---|---|---|---:|---|---|---:|---:|---:|
| `e5_small` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | cpu | 384 | yes | no | 1.000000018 | 16 | ~0.90 GB |
| `e5_base` | `d128750597153bb5987e10b1c3493a34e5a4502a` | cpu | 768 | yes | no | 1.000000024 | 16 | ~1.17 GB |
| `qwen3_06b` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | cpu | 1024 | yes | no | 1.000676164 | 28 | ~1.67 GB |

Process peak RSS was about 1.67 GB (Qwen). A 4 GB memory budget is a
conservative sequential recommendation supported by that measurement.
L2 values are from this container run; they are not a cross-machine
bitwise identity claim.

## Online load with a populated persistent cache (verified)

```sh
docker run --rm \
  -v "$HOME/.cache/huggingface:/models/huggingface" \
  -e HF_HOME=/models/huggingface \
  -e HF_HUB_DISABLE_TELEMETRY=1 \
  email-embedding-eval \
  python tools/embedding_portability_smoke.py
```

Same three models, same toy text. Hub blob names and sizes for those
models were unchanged after the run (`total_size_delta_bytes = 0`).
Stderr showed local safetensors “Loading weights” only. Small Hub
metadata requests are acceptable in this mode; model-weight re-download
is not expected when the pinned snapshots are already complete.

## Fresh empty cache (not re-run)

A first run against an empty `HF_HOME` is **EXPECTED / structurally
supported**: the image does not contain weights, and `from_pretrained`
will download the pinned revisions when the network is available.

That cold download was **not** repeated here. The three snapshots already
existed under `$HOME/.cache/huggingface`. Re-fetching them would be a
redundant multi-GB use of bandwidth.

If an empirical empty-cache download test is required later, authorise it
explicitly. Until then, use the populated host cache.

A dedicated empty cache would look like:

```sh
mkdir -p .hf-cache
docker run --rm \
  -v "$PWD/.hf-cache:/models/huggingface" \
  -e HF_HOME=/models/huggingface \
  -e HF_HUB_DISABLE_TELEMETRY=1 \
  email-embedding-eval \
  python tools/embedding_portability_smoke.py
```

Do not run that command unless a first download is authorised.

## Fully offline self-contained image

Baking weights into a public image is technically possible and is **not**
the distribution strategy. Reasons: image size, duplication, and license
redistribution not verified. Mount a complete cache instead.

## Experiment reproduction (not the smoke)

01 Prototype Margin, 02 Encoder Comparison, and 03 Linear Probe (historical
v1/v2/v3) are sealed historical experiments. A later encode or score run is
**reproduction**, not a first screen, first confirmation, or fresh holdout.

Do not overwrite canonical freeze manifests, confirmation seals, or
opened-screen artefacts. Iteration READMEs list safe validate/pytest
commands. Confirmation re-encode remains refused by v3 policy.

## Two caches (do not confuse them)

| Kind | Where | What |
|---|---|---|
| Hugging Face model cache | `HF_HOME` / hub `blobs` + `snapshots` | tokenizer and weight files |
| Experiment vector cache | `experiments/embeddings/semantic_decision/01_prototype_margin/.cache/` and `.../02_encoder_comparison/.cache/` (gitignored) | JSON embeddings for repeated local encodes |

Encode scripts still call `from_pretrained` even when every requested
vector is already in the experiment cache. Offline Hub flags matter for
model load, not only for vector reuse.
