"""Fail the embedding image build if torch is not the pinned CPU wheel."""

from __future__ import annotations

import subprocess
import sys


def main() -> int:
    import torch

    ver = torch.__version__.split("+")[0]
    if ver != "2.13.0":
        print(f"unexpected torch version: {torch.__version__}", file=sys.stderr)
        return 1
    if torch.cuda.is_available():
        print("torch.cuda.is_available() is True; CPU-only image required", file=sys.stderr)
        return 1
    freeze = subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True
    ).lower()
    bad = [
        line
        for line in freeze.splitlines()
        if line.startswith(("nvidia-", "nvidia_", "triton==", "nccl=="))
    ]
    if bad:
        print("unexpected CUDA/NVIDIA/Triton/NCCL packages:", file=sys.stderr)
        print("\n".join(bad), file=sys.stderr)
        return 1
    print("cpu-torch-ok", torch.__version__, "cuda", torch.cuda.is_available())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
