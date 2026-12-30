#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from authored_region import text_part  # noqa: E402

try:
    from submission.src.authored import intersects_not_authored
except ImportError:
    sys.path.insert(0, str(ROOT))
    from submission.src.authored import intersects_not_authored


TARGETS = {
    "LANG_EN": 12,
    "LANG_FR": 10,
    "LANG_NL": 10,
    "ACT_REQUEST": 8,
    "ACT_APOLOGY": 3,
    "ACT_FYI": 3,
    "ACT_APPROVAL": 3,
    "ACT_COMPLAINT": 3,
    "ACT_ESCALATION": 2,
    "ACT_SOCIAL": 2,
    "URGENCY_HIGH": 5,
    "URGENCY_LOW": 4,
    "WARMTH_HIGH": 4,
    "WARMTH_LOW": 4,
    "DIRECT_HIGH": 4,
    "DIRECT_LOW": 4,
    "HTML": 2,
    "NO_ACT": 4,
}


def load_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def tags_for(row: dict) -> set[str]:
    tags: set[str] = set()

    lang = str(row.get("language") or "").upper()
    if lang in {"EN", "FR", "NL"}:
        tags.add(f"LANG_{lang}")

    acts = set(row.get("acts") or [])
    for act in (
        "REQUEST",
        "APOLOGY",
        "FYI",
        "APPROVAL",
        "COMPLAINT",
        "ESCALATION",
        "SOCIAL",
    ):
        if act in acts:
            tags.add(f"ACT_{act}")

    if not acts:
        tags.add("NO_ACT")

    tone = row.get("tone") or {}
    urgency = tone.get("urgency")
    warmth = tone.get("warmth")
    directness = tone.get("directness")

    if isinstance(urgency, int):
        if urgency >= 4:
            tags.add("URGENCY_HIGH")
        elif urgency <= 2:
            tags.add("URGENCY_LOW")

    if isinstance(warmth, int):
        if warmth >= 4:
            tags.add("WARMTH_HIGH")
        elif warmth <= 2:
            tags.add("WARMTH_LOW")

    if isinstance(directness, int):
        if directness >= 4:
            tags.add("DIRECT_HIGH")
        elif directness <= 2:
            tags.add("DIRECT_LOW")

    evidence = row.get("evidence") or []
    if evidence and evidence[0].get("part_ref") == "text/html":
        tags.add("HTML")

    return tags


def stable_rank(message_id: str) -> str:
    return hashlib.sha256(message_id.encode("utf-8")).hexdigest()


def choose_rows(rows: list[dict], n: int) -> list[dict]:
    candidates = [
        row for row in rows
        if row.get("verdict") == "SCORED" and row.get("evidence")
    ]
    remaining = {id(row): row for row in candidates}
    selected: list[dict] = []
    counts = Counter()

    while remaining and len(selected) < n:
        best = None
        best_key = None

        for row in remaining.values():
            tags = tags_for(row)

            unmet_score = sum(
                1.0 + (TARGETS[tag] - counts[tag]) / max(1, TARGETS[tag])
                for tag in tags
                if tag in TARGETS and counts[tag] < TARGETS[tag]
            )

            # Small bonus for multi-signal examples; useful for conflict/precedence audit.
            overlap_bonus = 0.15 * max(0, len(tags) - 2)
            score = unmet_score + overlap_bonus

            key = (
                score,
                len(tags),
                stable_rank(str(row["message_id"])),
            )
            if best_key is None or key > best_key:
                best = row
                best_key = key

        assert best is not None
        selected.append(best)
        for tag in tags_for(best):
            counts[tag] += 1
        del remaining[id(best)]

    return selected


def clean_context(text: str) -> str:
    return (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\n", " ⏎ ")
    )


def context_window(body: str, start: int, end: int, radius: int = 180) -> str:
    a = max(0, start - radius)
    b = min(len(body), end + radius)
    prefix = "…" if a else ""
    suffix = "…" if b < len(body) else ""
    return prefix + clean_context(body[a:b]) + suffix


def md_escape(value) -> str:
    text = str(value)
    return text.replace("|", r"\|").replace("\n", " ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input-dir",
        type=Path,
        default=ROOT / "data/input",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "submission/output",
    )
    ap.add_argument(
        "--n",
        type=int,
        default=40,
    )
    ap.add_argument(
        "--report",
        type=Path,
        default=ROOT / "evidence_audit_40.md",
    )
    ap.add_argument(
        "--json",
        type=Path,
        default=ROOT / "evidence_audit_40.json",
    )
    args = ap.parse_args()

    tone_rows = load_jsonl(args.output_dir / "tone_observations.jsonl")
    ledger_rows = load_jsonl(args.input_dir / "source_ledger.jsonl")
    ledger = {row["message_id"]: row for row in ledger_rows}

    selected = choose_rows(tone_rows, args.n)
    audit_rows = []
    coverage = Counter()
    structural_failures = []

    for index, row in enumerate(selected, start=1):
        mid = row["message_id"]
        lr = ledger[mid]
        raw = (args.input_dir / lr["eml_path"]).read_bytes()
        part_ref, body = text_part(raw)

        ev = row["evidence"][0]
        start = int(ev["span_start"])
        end = int(ev["span_end"])
        quote = ev["quote"]

        exact_roundtrip = (
            ev["part_ref"] == part_ref
            and 0 <= start < end <= len(body)
            and body[start:end] == quote
        )
        clean_authored = (
            exact_roundtrip
            and not intersects_not_authored(body, start, end)
        )

        tags = sorted(tags_for(row))
        coverage.update(tags)

        item = {
            "index": index,
            "message_id": mid,
            "language": row.get("language"),
            "tone": row.get("tone"),
            "acts": row.get("acts") or [],
            "tags": tags,
            "part_ref": ev["part_ref"],
            "span_start": start,
            "span_end": end,
            "evidence": quote,
            "context": context_window(body, start, end),
            "exact_roundtrip": exact_roundtrip,
            "clean_authored": clean_authored,
            "audit": "",
            "reason": "",
        }
        audit_rows.append(item)

        if not (exact_roundtrip and clean_authored):
            structural_failures.append(mid)

    args.json.write_text(
        json.dumps(
            {
                "sample_size": len(audit_rows),
                "coverage": dict(sorted(coverage.items())),
                "structural_failures": structural_failures,
                "rows": audit_rows,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Block 3 — Prediction Evidence Audit",
        "",
        f"Deterministic stratified sample: **{len(audit_rows)}** scored messages.",
        "",
        "## Audit rule",
        "",
        "- **ACCEPT**: evidence is authored, exact, readable, and materially explains a salient predicted axis or act.",
        "- **BORDERLINE**: defensible but another authored span would explain the prediction materially better.",
        "- **REJECT**: irrelevant/misleading, boilerplate/sign-off, quoted text, or fails to explain the prediction.",
        "- For the Block 3 gate, count only **ACCEPT** as success; target is **>= 38/40**.",
        "",
        "## Automatic structural checks",
        "",
        f"- Exact-source / authored failures: **{len(structural_failures)}**",
        f"- Failed message IDs: `{', '.join(structural_failures) if structural_failures else 'none'}`",
        "",
        "## Coverage",
        "",
    ]

    for tag, count in sorted(coverage.items()):
        lines.append(f"- `{tag}`: {count}")

    lines.extend(
        [
            "",
            "## Manual audit",
            "",
            "| # | Message | Lang | Tone | Acts | Evidence | Nearby context | Structural | Audit | Reason |",
            "|---:|---|---|---|---|---|---|---|---|---|",
        ]
    )

    for item in audit_rows:
        structural = (
            "PASS"
            if item["exact_roundtrip"] and item["clean_authored"]
            else "FAIL"
        )
        lines.append(
            "| {index} | `{message_id}` | {language} | `{tone}` | `{acts}` | "
            "**{evidence}** | {context} | {structural} |  |  |".format(
                index=item["index"],
                message_id=md_escape(item["message_id"]),
                language=md_escape(item["language"]),
                tone=md_escape(json.dumps(item["tone"], sort_keys=True)),
                acts=md_escape(", ".join(item["acts"]) or "—"),
                evidence=md_escape(clean_context(item["evidence"])),
                context=md_escape(item["context"]),
                structural=structural,
            )
        )

    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "ok",
        "sample_size": len(audit_rows),
        "structural_failures": len(structural_failures),
        "report": str(args.report),
        "json": str(args.json),
        "coverage": dict(sorted(coverage.items())),
    }, ensure_ascii=False, indent=2))
    return 1 if structural_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
