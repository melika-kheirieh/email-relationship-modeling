#!/usr/bin/env python3
"""Compare Email Intelligence Pipeline semantic JSONL outputs record-by-record.

Intentionally excludes quality_report.json because it contains operational/runtime
diagnostics that are not expected to be byte-stable across runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable


KeyFn = Callable[[dict[str, Any]], str]


def _field_key(*fields: str) -> KeyFn:
    def key(row: dict[str, Any]) -> str:
        return "|".join(str(row.get(field, "<missing>")) for field in fields)
    return key


def _possible_pair_key(row: dict[str, Any]) -> str:
    left = str(row.get("left_party_id", "<missing>"))
    right = str(row.get("right_party_id", "<missing>"))
    a, b = sorted((left, right))
    return f"{a}|{b}"


FILE_SPECS: dict[str, KeyFn] = {
    "authored_region_report.jsonl": _field_key("message_id"),
    "canonical_parties.jsonl": _field_key("party_id"),
    "message_participants.jsonl": _field_key("message_id"),
    "party_assignments.jsonl": _field_key("occurrence_id"),
    "possible_same_party.jsonl": _possible_pair_key,
    "relationship_edges.jsonl": _field_key(
        "org_id", "from_party_id", "to_party_id", "relation"
    ),
    "relationship_tone_profiles.jsonl": _field_key(
        "org_id", "workspace_id", "from_party_id", "to_party_id", "direction"
    ),
    "tone_observations.jsonl": _field_key("message_id"),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{lineno}: expected JSON object")
            rows.append(value)
    return rows


def index_rows(
    rows: list[dict[str, Any]], key_fn: KeyFn, *, filename: str
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = key_fn(row)
        if key in indexed:
            raise ValueError(f"{filename}: duplicate semantic key: {key}")
        indexed[key] = row
    return indexed


def diff_values(before: Any, after: Any, path: str = "") -> list[dict[str, Any]]:
    """Return leaf-level differences while preserving list semantics."""
    if type(before) is not type(after):
        return [{"path": path or "$", "before": before, "after": after}]

    if isinstance(before, dict):
        changes: list[dict[str, Any]] = []
        keys = sorted(set(before) | set(after))
        for key in keys:
            child = f"{path}.{key}" if path else key
            if key not in before:
                changes.append(
                    {"path": child, "before": "<missing>", "after": after[key]}
                )
            elif key not in after:
                changes.append(
                    {"path": child, "before": before[key], "after": "<missing>"}
                )
            else:
                changes.extend(diff_values(before[key], after[key], child))
        return changes

    if isinstance(before, list):
        if before == after:
            return []
        return [{"path": path or "$", "before": before, "after": after}]

    if before != after:
        return [{"path": path or "$", "before": before, "after": after}]

    return []


def compare_file(
    before_path: Path,
    after_path: Path,
    key_fn: KeyFn,
    *,
    max_records: int,
) -> dict[str, Any]:
    before_rows = index_rows(
        load_jsonl(before_path), key_fn, filename=before_path.name
    )
    after_rows = index_rows(
        load_jsonl(after_path), key_fn, filename=after_path.name
    )

    before_keys = set(before_rows)
    after_keys = set(after_rows)

    added = sorted(after_keys - before_keys)
    removed = sorted(before_keys - after_keys)

    changed: list[dict[str, Any]] = []
    for key in sorted(before_keys & after_keys):
        field_changes = diff_values(before_rows[key], after_rows[key])
        if field_changes:
            changed.append({"key": key, "changes": field_changes})

    return {
        "before_count": len(before_rows),
        "after_count": len(after_rows),
        "added_count": len(added),
        "removed_count": len(removed),
        "changed_count": len(changed),
        "added": added[:max_records],
        "removed": removed[:max_records],
        "changed": changed[:max_records],
        "truncated": {
            "added": max(0, len(added) - max_records),
            "removed": max(0, len(removed) - max_records),
            "changed": max(0, len(changed) - max_records),
        },
    }


def compare_dirs(
    before_dir: Path, after_dir: Path, *, max_records: int
) -> dict[str, Any]:
    files: dict[str, Any] = {}
    total_added = 0
    total_removed = 0
    total_changed = 0

    for filename, key_fn in FILE_SPECS.items():
        before_path = before_dir / filename
        after_path = after_dir / filename

        if not before_path.exists() or not after_path.exists():
            files[filename] = {
                "status": "missing",
                "before_exists": before_path.exists(),
                "after_exists": after_path.exists(),
            }
            continue

        result = compare_file(
            before_path, after_path, key_fn, max_records=max_records
        )
        result["status"] = "changed" if (
            result["added_count"]
            or result["removed_count"]
            or result["changed_count"]
        ) else "identical"

        total_added += result["added_count"]
        total_removed += result["removed_count"]
        total_changed += result["changed_count"]
        files[filename] = result

    missing_files = [
        filename
        for filename, result in files.items()
        if result["status"] == "missing"
    ]

    return {
        "before_dir": str(before_dir),
        "after_dir": str(after_dir),
        "summary": {
            "files_checked": len(FILE_SPECS),
            "missing_files": missing_files,
            "records_added": total_added,
            "records_removed": total_removed,
            "records_changed": total_changed,
            "semantic_change": bool(
                missing_files or total_added or total_removed or total_changed
            ),
        },
        "files": files,
        "note": (
            "quality_report.json is intentionally excluded because runtime/"
            "telemetry fields are operational rather than semantic output."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Email Intelligence Pipeline semantic output directories."
    )
    parser.add_argument("before_dir", type=Path)
    parser.add_argument("after_dir", type=Path)
    parser.add_argument(
        "--max-records",
        type=int,
        default=20,
        help="Maximum added/removed/changed records to print per file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the JSON report.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.max_records < 0:
        raise SystemExit("--max-records must be >= 0")
    if not args.before_dir.is_dir():
        raise SystemExit(f"not a directory: {args.before_dir}")
    if not args.after_dir.is_dir():
        raise SystemExit(f"not a directory: {args.after_dir}")

    report = compare_dirs(
        args.before_dir,
        args.after_dir,
        max_records=args.max_records,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")

    print(rendered)
    return 1 if report["summary"]["semantic_change"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
