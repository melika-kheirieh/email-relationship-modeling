#!/usr/bin/env python3
"""Synthetic-origin gate.

This corpus was generated, not derived from real mail, so there is nothing to
de-identify. This tool proves that claim rather than asserting it: every
address, URL, phone number, VAT number and IBAN in the corpus must fall inside
a reserved or deliberately-invalid range.

Belgium has no RFC 2606 analogue for phone/VAT/IBAN, so the corpus uses
reserved fiction blocks documented in NOTICE.md and enforced here.

Exit 0 = PASS, 1 = FAIL, 2 = usage/IO error.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from email import policy
from email.parser import BytesParser
from pathlib import Path

RESERVED_TLD = (".example", ".invalid", ".test", ".localhost")
RESERVED_SLD = ("example.com", "example.net", "example.org")

EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})")
URL = re.compile(r"https?://([A-Za-z0-9.\-]+)")
PHONE = re.compile(r"\+32\s?\d[\d\s]{6,}")
VAT = re.compile(r"BE\s?0\d{3}\.\d{3}\.\d{3}")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}\b")
NATIONAL = re.compile(r"\b\d{2}\.\d{2}\.\d{2}-\d{3}\.\d{2}\b")

# Documented reserved fiction blocks. See NOTICE.md.
PHONE_OK = re.compile(r"^\+32 (?:2 555 01\d{2}|470 55 \d{2} \d{2})$")
VAT_OK = re.compile(r"^BE ?0999\.999\.9\d{2}$")


def reserved(host: str) -> bool:
    h = host.lower().rstrip(".")
    return h.endswith(RESERVED_TLD) or h in RESERVED_SLD or any(
        h.endswith("." + s) for s in RESERVED_SLD)


def iban_valid(s: str) -> bool:
    """A real IBAN passes mod-97. Every IBAN in this corpus must FAIL it."""
    t = re.sub(r"\s", "", s)
    t = t[4:] + t[:4]
    n = "".join(str(int(c, 36)) for c in t)
    try:
        return int(n) % 97 == 1
    except ValueError:
        return False


def scan(name: str, blob: str, deny: set[str], findings: list) -> None:
    def bad(code, detail):
        findings.append({"code": code, "severity": "ERROR", "file": name,
                         "line": 0, "detail": detail})

    for host in EMAIL.findall(blob):
        if not reserved(host):
            bad("NON_RESERVED_EMAIL_DOMAIN", host)
        if host.lower() in deny:
            bad("DENYLISTED_DOMAIN", host)
    for host in URL.findall(blob):
        if not reserved(host):
            bad("NON_RESERVED_URL_HOST", host)
        if host.lower() in deny:
            bad("DENYLISTED_DOMAIN", host)
    for ph in PHONE.findall(blob):
        if not PHONE_OK.match(ph.strip()):
            bad("PHONE_OUTSIDE_RESERVED_BLOCK", ph.strip())
    for v in VAT.findall(blob):
        if not VAT_OK.match(v.strip()):
            bad("VAT_OUTSIDE_RESERVED_BLOCK", v.strip())
    for ib in IBAN.findall(blob):
        if iban_valid(ib):
            bad("IBAN_PASSES_MOD97", f"{ib} checksums as a real IBAN")
    for nn in NATIONAL.findall(blob):
        bad("NATIONAL_NUMBER_PATTERN", nn)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("--reference-dir", type=Path, default=None)
    a = ap.parse_args()

    deny_path = Path(__file__).with_name("reserved_domain_denylist.txt")
    deny = {ln.strip().lower() for ln in deny_path.read_text().splitlines()
            if ln.strip() and not ln.startswith("#")}

    findings: list = []
    files = values = 0
    parser = BytesParser(policy=policy.default)

    for p in sorted((a.input_dir / "corpus").glob("*.eml")):
        files += 1
        raw = p.read_bytes()
        scan(p.name, raw.decode("utf-8", errors="replace"), deny, findings)
        values += 1
        msg = parser.parsebytes(raw)
        for k, v in msg.items():           # RFC 2047 decoded header forms
            scan(p.name, f"{k}: {v}", deny, findings)
            values += 1
        for part in msg.walk():
            if part.get_content_maintype() == "multipart":
                continue
            try:
                content = part.get_content()
            except Exception:               # noqa: BLE001
                continue
            if isinstance(content, str):
                scan(p.name, content, deny, findings)
                values += 1

    led = a.input_dir / "source_ledger.jsonl"
    if led.is_file():
        files += 1
        scan(led.name, led.read_text(encoding="utf-8"), deny, findings)
        values += 1
    ref = a.reference_dir or (a.input_dir.parent / "reference")
    if ref.is_dir():
        for p in sorted(ref.glob("*.jsonl")):
            files += 1
            scan(p.name, p.read_text(encoding="utf-8"), deny, findings)
            values += 1

    status = "PASS" if not findings else "FAIL"
    print(json.dumps({"status": status, "files_scanned": files,
                      "text_values_scanned": values,
                      "findings": findings[:200],
                      "finding_count": len(findings)},
                     indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as e:
        print(json.dumps({"status": "ERROR", "detail": str(e)}), file=sys.stderr)
        sys.exit(2)
