"""Production boundary for the challenge's shared source-text floor helpers."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from authored_region import not_authored_spans, text_part  # noqa: E402


__all__ = ("not_authored_spans", "text_part")
