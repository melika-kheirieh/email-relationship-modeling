"""Write hashed evaluation artifacts. Never writes final-split contents."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = EVAL_DIR.parent

EVALUATOR_SOURCE_FILES = (
    "__init__.py",
    "constants.py",
    "loader.py",
    "cache.py",
    "execute.py",
    "metrics.py",
    "gate.py",
    "artifacts.py",
    "encoder.py",
    "runner.py",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, payload: Any) -> str:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def write_jsonl(path: Path, rows: list[dict]) -> str:
    text = "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def write_named_sha(path: Path, digest: str, sidecar_name: str) -> None:
    (path.parent / sidecar_name).write_text(f"{digest}  {path.name}\n", encoding="utf-8")
