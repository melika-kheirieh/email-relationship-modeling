#!/usr/bin/env python3
"""Input integrity gate. Run this before you start.

Collects every finding rather than aborting on the first, so one run tells you
everything that is wrong. Exit 0 = PASS, 1 = FAIL, 2 = usage/IO error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission" / "src"))
from input_paths import resolve_corpus_path  # noqa: E402

MID_RE = __import__("re").compile(r"^msg_[0-9a-f]{16}$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir", type=Path)
    a = ap.parse_args()
    root = a.input_dir
    findings = []

    def bad(code, detail, file="", line=0):
        findings.append({"code": code, "severity": "ERROR", "file": file,
                         "line": line, "detail": detail})

    ledger_path = root / "source_ledger.jsonl"
    corpus = root / "corpus"
    if not ledger_path.is_file():
        bad("MISSING_LEDGER", "source_ledger.jsonl not found", str(ledger_path))
        return _out(findings, {})
    if not corpus.is_dir():
        bad("MISSING_CORPUS", "corpus/ not found", str(corpus))
        return _out(findings, {})

    rows, seen_mid, seen_event = [], set(), set()
    for n, line in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            bad("BAD_JSON", str(e), "source_ledger.jsonl", n)
            continue
        rows.append((n, r))
        mid = r.get("message_id", "")
        if not MID_RE.match(mid):
            bad("BAD_MESSAGE_ID", f"{mid!r} does not match ^msg_[0-9a-f]{{16}}$",
                "source_ledger.jsonl", n)
        if mid in seen_mid:
            bad("DUPLICATE_MESSAGE_ID", mid, "source_ledger.jsonl", n)
        seen_mid.add(mid)
        ev = r.get("source_event_id", "")
        if ev in seen_event:
            bad("DUPLICATE_SOURCE_EVENT_ID", ev, "source_ledger.jsonl", n)
        seen_event.add(ev)

    on_disk = {
        p.relative_to(root).as_posix()
        for p in corpus.rglob("*.eml")
        if p.is_file()
    }
    referenced = set()
    resolved_by_row = {}
    for n, r in rows:
        rel = r.get("eml_path", "")
        try:
            resolved_by_row[(n, id(r))] = resolve_corpus_path(root, rel)
            referenced.add(Path(rel.replace("\\", "/")).as_posix())
        except ValueError as exc:
            bad("PATH_ESCAPE", str(exc), "source_ledger.jsonl", n)
    for extra in sorted(on_disk - referenced):
        bad("UNREFERENCED_FILE", f"{extra} is on disk but not in the ledger", extra)
    for missing in sorted(referenced - on_disk):
        bad("MISSING_FILE", f"{missing} is in the ledger but not on disk", missing)

    orgs, ws, langs, systems = Counter(), Counter(), Counter(), Counter()
    parser = BytesParser(policy=policy.default)
    for n, r in rows:
        rel = r.get("eml_path", "")
        p = resolved_by_row.get((n, id(r)))
        if p is None:
            continue
        if not p.is_file():
            continue
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != r.get("eml_sha256"):
            bad("SHA256_MISMATCH",
                f"expected {r.get('eml_sha256')}, file hashes to {digest}", rel, n)
        try:
            msg = parser.parsebytes(raw)
        except Exception as e:  # noqa: BLE001 - report, do not abort
            bad("UNPARSEABLE", f"{type(e).__name__}: {e}", rel, n)
        else:
            if not any(addr for _, addr in getaddresses(msg.get_all("From") or [])):
                bad("MISSING_FROM_ADDRESS",
                    "no From address; the sender cannot be attributed to a party",
                    rel, n)
        orgs[r.get("org_id")] += 1
        ws[r.get("workspace_id")] += 1
        systems[r.get("source_system")] += 1

    return _out(findings, {
        "messages": len(rows), "eml_files": len(on_disk),
        "by_org": dict(orgs), "by_workspace": dict(ws),
        "by_source_system": dict(systems),
    })


def _out(findings, counts) -> int:
    status = "PASS" if not findings else "FAIL"
    print(json.dumps({"status": status, "findings": findings, "counts": counts},
                     indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as e:
        print(json.dumps({"status": "ERROR", "detail": str(e)}), file=sys.stderr)
        sys.exit(2)
