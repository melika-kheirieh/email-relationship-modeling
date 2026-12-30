"""Development runtime loader. Refuses any final-split path."""

from __future__ import annotations

import json
from pathlib import Path

from .constants import FINAL_PATH_MARKERS

from src.models import RecordEnvelope, parse_runtime_record


def refuse_final_path(path: Path) -> None:
    parts = Path(path).resolve().parts
    for index, part in enumerate(parts):
        if part == "data" and index + 1 < len(parts) and parts[index + 1] == "final":
            raise RuntimeError("final semantic access is forbidden in Checkpoint 4")
    rendered = str(path)
    for marker in FINAL_PATH_MARKERS:
        if marker in rendered:
            raise RuntimeError("final semantic access is forbidden in Checkpoint 4")


def load_development_runtime(path: Path) -> list[dict]:
    refuse_final_path(path)
    families: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if "gold_duplicate_record_id" in payload or "label" in payload:
            raise ValueError("gold fields on runtime family")
        query = parse_runtime_record(payload["incoming"])
        candidates = [parse_runtime_record(item) for item in payload["candidates"]]
        families.append(
            {
                "family_id": payload["family_id"],
                "query": query,
                "candidates": candidates,
            }
        )
    return families


def load_development_gold(path: Path) -> dict[str, dict]:
    refuse_final_path(path)
    gold: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        gold[row["family_id"]] = row
    return gold


def envelopes_to_ids(records: list[RecordEnvelope]) -> list[str]:
    return [record.record_id for record in records]
