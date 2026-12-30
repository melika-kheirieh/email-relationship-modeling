"""Small shared helpers for end-to-end pipeline tests."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping


from tests.helpers import ROOT
INPUT_DIR = ROOT / "data" / "input"
PIPELINE = ROOT / "submission" / "src" / "pipeline.py"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.write_text(
        "".join(
            json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def run_pipeline(output_dir: Path, input_dir: Path = INPUT_DIR) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(PIPELINE),
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def run_message_corpus(
    tmp_path: Path,
    messages: Iterable[Mapping[str, Any]],
    *,
    default_mailbox_owner: str,
) -> Path:
    """Write a temporary corpus and ledger, then exercise the real pipeline CLI."""
    input_dir = tmp_path / "input"
    corpus_dir = input_dir / "corpus"
    corpus_dir.mkdir(parents=True)

    ledger = []
    for index, spec in enumerate(messages, 1):
        message_id = str(spec["message_id"])
        raw = spec["raw"]
        if not isinstance(raw, bytes):
            raise TypeError("fixture message raw content must be bytes")
        relative = Path("corpus") / f"{message_id}.eml"
        (input_dir / relative).write_bytes(raw)
        ledger.append(
            {
                "source_event_id": spec.get(
                    "source_event_id",
                    f"event_fixture_{index}",
                ),
                "message_id": message_id,
                "org_id": spec.get("org_id", "org_fixture"),
                "workspace_id": spec.get("workspace_id", "ws_fixture"),
                "eml_path": relative.as_posix(),
                "eml_sha256": hashlib.sha256(raw).hexdigest(),
                "source_system": spec.get("source_system", "fixture"),
                "mailbox_owner_address": spec.get(
                    "mailbox_owner_address",
                    default_mailbox_owner,
                ),
                "ingested_at": spec.get(
                    "ingested_at",
                    "2026-01-03T00:00:00+00:00",
                ),
            }
        )

    write_jsonl(input_dir / "source_ledger.jsonl", ledger)
    output_dir = tmp_path / "output"
    run_pipeline(output_dir, input_dir)
    return output_dir
