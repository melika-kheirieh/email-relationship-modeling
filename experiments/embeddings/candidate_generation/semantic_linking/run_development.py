#!/usr/bin/env python3
"""Score DEVELOPMENT only. Final remains SEALED_UNOPENED."""

from __future__ import annotations

import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT))

from src.evaluate import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
