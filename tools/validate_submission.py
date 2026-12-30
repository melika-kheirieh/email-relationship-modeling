#!/usr/bin/env python3
"""Output invariant gate.

Every check here is an invariant from `docs/TASK_SPEC.md` section 7. None of
them is about how well you did -- that is `score_public.py`. These are the
things that must be true of ANY submission for it to be gradeable at all.

The coverage denominator is recomputed from the corpus, not taken from your
output. Occurrence IDs are derived as
    occ_<blake2b(f"{message_id}|{header_field}|{index}", digest_size=8).hex()>
over the FROM/TO/CC addresses of each message, in header order. You can
recompute them with `--dump-occurrences`.

Exit 0 = PASS, 1 = FAIL, 2 = usage/IO error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from authored_region import intersects_quoted, text_part  # noqa: E402

AXES = ("formality", "warmth", "directness", "urgency", "deference")
ACTS = {"REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL"}

REQUIRED_FILES = (
    "party_assignments.jsonl", "canonical_parties.jsonl",
    "possible_same_party.jsonl", "message_participants.jsonl",
    "tone_observations.jsonl", "relationship_tone_profiles.jsonl",
    "relationship_edges.jsonl", "quality_report.json",
)

# Tone must not leak into the identity layer. The pipeline treats tone as a styling
# signal, never factual evidence and never a permission input; this gate makes
# that structural instead of aspirational.
TONE_KEY = re.compile(
    r"^(tone|formality|warmth|directness|urgency|deference|acts|"
    r"acts_distribution|sentiment)$", re.IGNORECASE)
IDENTITY_FILES = ("party_assignments.jsonl", "canonical_parties.jsonl",
                  "possible_same_party.jsonl", "message_participants.jsonl",
                  "relationship_edges.jsonl")

DEGENERACY_MIN_SD = 0.35
SYMMETRY_MAX_RATE = 0.50
PROFILE_MIN_SCORED = 3


def occ_id(message_id: str, field: str, index: int) -> str:
    return "occ_" + hashlib.blake2b(
        f"{message_id}|{field}|{index}".encode(), digest_size=8).hexdigest()


def load_jsonl(p: Path, findings, code="BAD_JSON"):
    out = []
    if not p.is_file():
        return out
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as e:
            findings.append({"code": code, "severity": "ERROR", "file": p.name,
                             "line": n, "detail": str(e)})
    return out


def walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_keys(v)


def build_truth(input_dir: Path):
    """Recompute occurrences and per-message text from the corpus itself."""
    ledger = {}
    for line in (input_dir / "source_ledger.jsonl").read_text(
            encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            ledger[r["message_id"]] = r
    parser = BytesParser(policy=policy.default)
    occ, texts, from_addr = {}, {}, {}
    for mid, r in ledger.items():
        raw = (input_dir / r["eml_path"]).read_bytes()
        msg = parser.parsebytes(raw)
        for field, hdr in (("FROM", "From"), ("TO", "To"), ("CC", "Cc")):
            values = msg.get_all(hdr) or []
            for i, (_disp, address) in enumerate(getaddresses(values)):
                if not address:
                    continue
                occ[occ_id(mid, field, i)] = {
                    "message_id": mid, "header_field": field,
                    "raw_address": address.lower(), "org_id": r["org_id"],
                    "workspace_id": r["workspace_id"]}
                if field == "FROM":
                    from_addr.setdefault(mid, address.lower())
        ref, body = text_part(raw)
        texts[mid] = (ref, body)
    return ledger, occ, texts, from_addr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("output_dir", type=Path, nargs="?")
    ap.add_argument("--dump-occurrences", action="store_true")
    a = ap.parse_args()

    findings: list = []

    def bad(code, detail, file="", line=0):
        findings.append({"code": code, "severity": "ERROR", "file": file,
                         "line": line, "detail": detail})

    ledger, truth_occ, texts, from_addr = build_truth(a.input_dir)

    if a.dump_occurrences:
        for k, v in sorted(truth_occ.items()):
            print(json.dumps({"occurrence_id": k, **v}, sort_keys=True))
        return 0
    if a.output_dir is None:
        print("output_dir is required unless --dump-occurrences", file=sys.stderr)
        return 2

    out = a.output_dir
    for name in REQUIRED_FILES:
        if not (out / name).is_file():
            bad("MISSING_OUTPUT_FILE", name, name)
    if findings:
        return _out(findings, {})

    assigns = load_jsonl(out / "party_assignments.jsonl", findings)
    parties = load_jsonl(out / "canonical_parties.jsonl", findings)
    possible = load_jsonl(out / "possible_same_party.jsonl", findings)
    participants = load_jsonl(out / "message_participants.jsonl", findings)
    tones = load_jsonl(out / "tone_observations.jsonl", findings)
    profiles = load_jsonl(out / "relationship_tone_profiles.jsonl", findings)
    edges = load_jsonl(out / "relationship_edges.jsonl", findings)
    try:
        qr = json.loads((out / "quality_report.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        bad("BAD_JSON", str(e), "quality_report.json")
        qr = {}

    # --- 1. occurrence coverage, from the recomputed denominator
    seen = Counter(r.get("occurrence_id") for r in assigns)
    for oid in truth_occ:
        if seen[oid] == 0:
            bad("OCCURRENCE_UNASSIGNED", oid, "party_assignments.jsonl")
        elif seen[oid] > 1:
            bad("OCCURRENCE_ASSIGNED_TWICE", f"{oid} x{seen[oid]}",
                "party_assignments.jsonl")
    for oid in seen:
        if oid not in truth_occ:
            bad("UNKNOWN_OCCURRENCE", str(oid), "party_assignments.jsonl")

    # --- 2. membership coverage + uniqueness
    member_of, dup = {}, Counter()
    for p in parties:
        for oid in p.get("member_occurrence_ids") or []:
            dup[oid] += 1
            member_of[oid] = p.get("party_id")
    for oid in truth_occ:
        if dup[oid] == 0:
            bad("OCCURRENCE_NOT_A_MEMBER", oid, "canonical_parties.jsonl")
        elif dup[oid] > 1:
            bad("MEMBERSHIP_NOT_UNIQUE", f"{oid} in {dup[oid]} parties",
                "canonical_parties.jsonl")

    # --- 3. assignment <-> membership agreement
    for r in assigns:
        oid, pid = r.get("occurrence_id"), r.get("party_id")
        if oid in member_of and member_of[oid] != pid:
            bad("ASSIGNMENT_MEMBERSHIP_MISMATCH",
                f"{oid}: assigned {pid}, member of {member_of[oid]}",
                "party_assignments.jsonl")

    # --- 4. no canonical party spans an organization
    party_by_id = {p.get("party_id"): p for p in parties}
    for p in parties:
        orgs = {truth_occ[o]["org_id"] for o in (p.get("member_occurrence_ids") or [])
                if o in truth_occ}
        if len(orgs) > 1:
            bad("PARTY_SPANS_ORGS", f"{p.get('party_id')} spans {sorted(orgs)}",
                "canonical_parties.jsonl")

    # --- 5. possible_same_party integrity
    for r in possible:
        lft, rgt = r.get("left_party_id"), r.get("right_party_id")
        if lft == rgt:
            bad("POSSIBLE_PAIR_SELF", str(lft), "possible_same_party.jsonl")
        for pid in (lft, rgt):
            if pid not in party_by_id:
                bad("POSSIBLE_PAIR_UNKNOWN_PARTY", str(pid),
                    "possible_same_party.jsonl")
        if len(set(r.get("evidence_occurrence_ids") or [])) < 2:
            bad("POSSIBLE_PAIR_THIN_EVIDENCE",
                f"{lft}/{rgt} needs >=2 distinct evidence occurrences",
                "possible_same_party.jsonl")

    def check_scope(row, mid, file):
        # Scope is carried from the ledger, never inferred or re-stamped.
        expected = (ledger[mid]["org_id"], ledger[mid]["workspace_id"])
        actual = (row.get("org_id"), row.get("workspace_id"))
        if actual != expected:
            bad("SCOPE_MISMATCH", f"{mid}: scope {actual} != ledger {expected}", file)

    # --- 6. message participation
    pp = {r.get("message_id"): r for r in participants}
    if len(participants) != len(pp):
        bad("DUPLICATE_PARTICIPANT_ROWS",
            f"{len(participants)} rows for {len(pp)} messages",
            "message_participants.jsonl")
    thread_of = {}
    for mid in ledger:
        r = pp.get(mid)
        if r is None:
            bad("MISSING_PARTICIPANTS", mid, "message_participants.jsonl")
            continue
        fp = r.get("from_party_id")
        if fp not in party_by_id:
            bad("UNKNOWN_FROM_PARTY", f"{mid}: {fp}", "message_participants.jsonl")
        else:
            addrs = {x.lower() for x in (party_by_id[fp].get("addresses") or [])}
            if from_addr.get(mid) and from_addr[mid] not in addrs:
                bad("FROM_PARTY_LACKS_ADDRESS",
                    f"{mid}: {fp} does not hold {from_addr[mid]}",
                    "message_participants.jsonl")
        check_scope(r, mid, "message_participants.jsonl")
        obo = r.get("on_behalf_of_party_id")
        if obo and fp in party_by_id and \
                party_by_id[fp].get("party_kind") != "ROLE_MAILBOX":
            bad("ON_BEHALF_OF_NON_ROLE_MAILBOX",
                f"{mid}: from_party {fp} is not a ROLE_MAILBOX",
                "message_participants.jsonl")
        thread_of[mid] = r.get("thread_id")

    # --- 7. tone observations
    tobs = {r.get("message_id"): r for r in tones}
    if len(tones) != len(tobs):
        bad("DUPLICATE_TONE_ROWS", f"{len(tones)} rows for {len(tobs)} messages",
            "tone_observations.jsonl")
    scored_vals = defaultdict(list)
    scored_by_dyad = defaultdict(set)
    for mid in ledger:
        r = tobs.get(mid)
        if r is None:
            bad("MISSING_TONE_OBSERVATION", mid, "tone_observations.jsonl")
            continue
        check_scope(r, mid, "tone_observations.jsonl")
        verdict = r.get("verdict")
        tone = r.get("tone")
        acts = r.get("acts") or []
        if verdict == "INSUFFICIENT_EVIDENCE":
            if tone is not None:
                bad("ABSTAINED_BUT_SCORED", f"{mid}: tone must be null",
                    "tone_observations.jsonl")
            if acts:
                bad("ABSTAINED_WITH_ACTS", f"{mid}: acts must be empty",
                    "tone_observations.jsonl")
        elif verdict == "SCORED":
            if not isinstance(tone, dict) or any(
                    not isinstance(tone.get(x), int) or not 1 <= tone.get(x, 0) <= 5
                    for x in AXES):
                bad("SCORED_TONE_INCOMPLETE", f"{mid}: all 5 axes must be int 1..5",
                    "tone_observations.jsonl")
            else:
                for x in AXES:
                    scored_vals[x].append(tone[x])
            ev = r.get("evidence") or []
            if not ev:
                bad("SCORED_WITHOUT_EVIDENCE", mid, "tone_observations.jsonl")
            ref, body = texts.get(mid, ("none", ""))
            for e in ev:
                s, t = e.get("span_start"), e.get("span_end")
                if e.get("part_ref") != ref:
                    bad("EVIDENCE_PART_REF_MISMATCH",
                        f"{mid}: part_ref {e.get('part_ref')!r} != selected {ref!r}",
                        "tone_observations.jsonl")
                if not isinstance(s, int) or not isinstance(t, int) or \
                        not 0 <= s < t <= len(body):
                    bad("EVIDENCE_SPAN_OUT_OF_RANGE",
                        f"{mid}: [{s},{t}) against {len(body)} chars",
                        "tone_observations.jsonl")
                else:
                    if e.get("quote") != body[s:t]:
                        bad("EVIDENCE_QUOTE_MISMATCH",
                            f"{mid}: quote differs from {ref} source slice [{s},{t})",
                            "tone_observations.jsonl")
                    if intersects_quoted(body, s, t):
                        bad("EVIDENCE_SPAN_IN_QUOTED_REGION",
                            f"{mid}: [{s},{t}) intersects quoted or boilerplate text",
                            "tone_observations.jsonl")
            fp = (pp.get(mid) or {}).get("from_party_id")
            for tp in (r.get("to_party_ids") or []):
                scored_by_dyad[(ledger[mid]["org_id"], fp, tp)].add(mid)
        else:
            bad("BAD_VERDICT", f"{mid}: {verdict!r}", "tone_observations.jsonl")
        if set(acts) - ACTS:
            bad("UNKNOWN_ACT", f"{mid}: {sorted(set(acts) - ACTS)}",
                "tone_observations.jsonl")
        prov = r.get("provenance") or {}
        if prov.get("eml_sha256") != ledger[mid]["eml_sha256"]:
            bad("PROVENANCE_SHA_MISMATCH", mid, "tone_observations.jsonl")

    # --- 8. degeneracy: a constant predictor is structurally invalid
    for x in AXES:
        vals = scored_vals[x]
        if len(vals) >= 2:
            sd = statistics.pstdev(vals)
            if sd < DEGENERACY_MIN_SD:
                bad("AXIS_DEGENERATE",
                    f"{x}: predicted sd {sd:.3f} < {DEGENERACY_MIN_SD}",
                    "tone_observations.jsonl")

    # --- 9. symmetrization: A->B and B->A must be allowed to differ
    prof = {(p.get("org_id"), p.get("workspace_id"), p.get("from_party_id"),
             p.get("to_party_id")): p for p in profiles}
    both, identical = 0, 0
    for (org, ws, f, t), p in prof.items():
        q = prof.get((org, ws, t, f))
        if q is None:
            continue
        if (p.get("n_scored_messages") or 0) >= 3 and \
                (q.get("n_scored_messages") or 0) >= 3:
            both += 1
            if p.get("tone") == q.get("tone") and p.get("tone") is not None:
                identical += 1
    if both and identical / both > SYMMETRY_MAX_RATE:
        bad("PROFILES_SYMMETRIZED",
            f"{identical}/{both} bidirectional dyads have identical tone vectors "
            f"(max {SYMMETRY_MAX_RATE:.0%})", "relationship_tone_profiles.jsonl")

    # --- 10. profile provenance
    for p in profiles:
        key = (p.get("org_id"), p.get("from_party_id"), p.get("to_party_id"))
        mids = set((p.get("provenance") or {}).get("message_ids") or [])
        allowed = scored_by_dyad.get(key, set())
        stray = mids - allowed
        if stray:
            bad("PROFILE_PROVENANCE_STRAY",
                f"{key}: {len(stray)} message(s) are not SCORED observations for "
                f"this ordered dyad", "relationship_tone_profiles.jsonl")
        ws = p.get("workspace_id")
        foreign = sorted(m for m in mids & allowed if ws is not None
                         and ledger[m]["workspace_id"] != ws)
        if foreign:
            bad("PROFILE_SCOPE_MISMATCH",
                f"{key}: {len(foreign)} provenance message(s) are outside "
                f"workspace {ws}", "relationship_tone_profiles.jsonl")
        if p.get("n_scored_messages") != len(mids):
            bad("PROFILE_COUNT_MISMATCH",
                f"{key}: n_scored_messages={p.get('n_scored_messages')} but "
                f"{len(mids)} provenance ids", "relationship_tone_profiles.jsonl")
        if p.get("verdict") == "SCORED" and len(mids) < PROFILE_MIN_SCORED:
            bad("PROFILE_TOO_THIN",
                f"{key}: SCORED needs >= {PROFILE_MIN_SCORED} messages",
                "relationship_tone_profiles.jsonl")

    # --- 11. tone/identity separation
    for name in IDENTITY_FILES:
        rows = (load_jsonl(out / name, findings) if name.endswith(".jsonl") else [])
        for row in rows:
            leaked = sorted({k for k in walk_keys(row) if TONE_KEY.match(k)})
            if leaked:
                bad("TONE_LEAKED_INTO_IDENTITY_LAYER",
                    f"{leaked} present in {name}; tone must not be identity "
                    f"evidence", name)
                break
    sep = (qr.get("separation") or {})
    if sep.get("tone_used_in_access_decisions") is not False:
        bad("SEPARATION_NOT_ATTESTED",
            "quality_report.separation.tone_used_in_access_decisions must be false",
            "quality_report.json")

    # --- 12. quality report shape
    for k in ("input_counts", "output_counts", "coverage", "party_metrics",
              "tone_metrics", "abstention", "distributions", "separation",
              "runtime", "configuration_fingerprint", "output_hashes"):
        if k not in qr:
            bad("QUALITY_REPORT_MISSING_KEY", k, "quality_report.json")

    return _out(findings, {
        "messages": len(ledger), "occurrences": len(truth_occ),
        "party_assignments": len(assigns), "canonical_parties": len(parties),
        "possible_same_party": len(possible), "tone_observations": len(tones),
        "relationship_tone_profiles": len(profiles),
        "relationship_edges": len(edges),
        "scored_observations": sum(len(v) for v in scored_vals.values()) // len(AXES)
        if scored_vals else 0,
    })


def _out(findings, counts) -> int:
    status = "PASS" if not findings else "FAIL"
    print(json.dumps({"status": status, "finding_count": len(findings),
                      "findings": findings[:300], "counts": counts},
                     indent=2, sort_keys=True))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as e:
        print(json.dumps({"status": "ERROR", "detail": str(e)}), file=sys.stderr)
        sys.exit(2)
