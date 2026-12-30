#!/usr/bin/env python3
"""Encode v3 texts with the frozen Qwen representation.

Confirmation encode is refused until development_status is READY_FOR_CONFIRMATION.
This task must not encode confirmation.
"""

from __future__ import annotations

import argparse

try:
    from embedding_core import require_confirmation_encode_authorised
except ImportError:
    from experiments.embedding.v3.embedding_core import require_confirmation_encode_authorised


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=["development", "confirmation"])
    args = parser.parse_args()
    if args.phase == "confirmation":
        require_confirmation_encode_authorised()
        raise ValueError("confirmation encode reached an authorised state unexpectedly")
    raise ValueError(
        "development Qwen vectors are historical v2 encodings; do not re-encode in this task"
    )


if __name__ == "__main__":
    main()
