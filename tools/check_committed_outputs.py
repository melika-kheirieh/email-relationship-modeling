#!/usr/bin/env python3
"""Verify committed semantic outputs match a fresh production pipeline run."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "input"
COMMITTED_OUTPUT_DIR = ROOT / "submission" / "output"
PIPELINE = ROOT / "submission" / "src" / "pipeline.py"

SEMANTIC_FILES = (
    "party_assignments.jsonl",
    "canonical_parties.jsonl",
    "possible_same_party.jsonl",
    "message_participants.jsonl",
    "tone_observations.jsonl",
    "relationship_tone_profiles.jsonl",
    "relationship_edges.jsonl",
    "authored_region_report.jsonl",
)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="email_pipeline_committed_outputs_") as tmp:
        fresh_output_dir = Path(tmp)
        result = subprocess.run(
            [
                sys.executable,
                str(PIPELINE),
                "--input-dir",
                str(INPUT_DIR),
                "--output-dir",
                str(fresh_output_dir),
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        if result.returncode != 0:
            print("Fresh production output generation failed.", file=sys.stderr)
            if result.stdout:
                print(result.stdout.rstrip(), file=sys.stderr)
            if result.stderr:
                print(result.stderr.rstrip(), file=sys.stderr)
            return result.returncode or 1

        mismatches = []
        for name in SEMANTIC_FILES:
            committed = COMMITTED_OUTPUT_DIR / name
            fresh = fresh_output_dir / name
            if (
                not committed.is_file()
                or not fresh.is_file()
                or committed.read_bytes() != fresh.read_bytes()
            ):
                mismatches.append(name)

    if mismatches:
        print(
            "Committed semantic outputs are stale or missing: "
            + ", ".join(mismatches),
            file=sys.stderr,
        )
        return 1

    print(f"Committed semantic outputs: {len(SEMANTIC_FILES)}/{len(SEMANTIC_FILES)} match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
