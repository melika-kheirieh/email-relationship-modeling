#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

try:  # package import (tests)
    from .authored import (
        authored_spans,
        clean_authored,
        confidence_rank,
        evidence_span,
        select_prediction_evidence,
    )
    from .common import norm_addr, stable_id
    from .message_classification import (
        SHARED_AUTO_MARKERS,
        is_automated_message,
    )
    from .profiles import AXES, aggregate_directional_profile, timestamp_bounds
    from .source_text import text_part
    from .tone import score_acts, score_deference, score_directness, score_formality, score_urgency, score_warmth
    from .thread_resolution import (
        audience_completeness,
        build_header_mid_index,
        reconstruct_threads,
    )
    from .input_paths import resolve_corpus_path
    from .identity import (
        build_identity_profiles,
        resolve_identities,
        resolve_on_behalf_of,
    )
except ImportError:  # direct script execution
    from authored import (
        authored_spans,
        clean_authored,
        confidence_rank,
        evidence_span,
        select_prediction_evidence,
    )
    from common import norm_addr, stable_id
    from message_classification import SHARED_AUTO_MARKERS, is_automated_message
    from profiles import AXES, aggregate_directional_profile, timestamp_bounds
    from source_text import text_part
    from tone import score_acts, score_deference, score_directness, score_formality, score_urgency, score_warmth
    from thread_resolution import (
        audience_completeness,
        build_header_mid_index,
        reconstruct_threads,
    )
    from input_paths import resolve_corpus_path
    from identity import (
        build_identity_profiles,
        resolve_identities,
        resolve_on_behalf_of,
    )

PARSER = BytesParser(policy=policy.default)


def occ_id(message_id: str, field: str, index: int) -> str:
    return "occ_" + hashlib.blake2b(
        f"{message_id}|{field}|{index}".encode(), digest_size=8
    ).hexdigest()


def load_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def dump_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def configuration_fingerprint() -> tuple[str, list[str]]:
    """Hash every local file that can change semantic inference."""
    paths = sorted((ROOT / "submission" / "src").glob("*.py"))
    paths.extend((ROOT / "tools" / "authored_region.py", ROOT / "requirements.txt"))
    digest = hashlib.sha256()
    basis = []
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        basis.append(relative)
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest(), basis


def word_tokens(text: str):
    return re.findall(r"[A-Za-zÀ-ÿ']+", text.lower())


def detect_language(text: str) -> str:
    toks = word_tokens(text)
    if not toks:
        return "en"
    c = Counter(toks)
    fr = sum(c[w] for w in ("je", "vous", "nous", "le", "la", "les", "des", "merci", "bonjour", "bien", "pour", "avec", "votre", "veuillez"))
    nl = sum(c[w] for w in ("ik", "u", "wij", "we", "de", "het", "een", "dank", "beste", "met", "voor", "graag", "jouw", "uw"))
    en = sum(c[w] for w in ("i", "you", "we", "the", "a", "and", "please", "thank", "dear", "with", "for", "your"))
    if fr >= max(2, nl + 1, en + 1):
        return "fr"
    if nl >= max(2, fr + 1, en + 1):
        return "nl"
    return "en"


def is_automated(msg, address: str, subject: str, authored: str) -> bool:
    auto = (msg.get("Auto-Submitted") or "").lower()
    precedence = (msg.get("Precedence") or "").lower()
    ctype = msg.get_content_type().lower()
    local = norm_addr(address).split("@", 1)[0]
    t = f"{subject}\n{authored}".lower()
    markers = SHARED_AUTO_MARKERS + ("message could not be delivered",)
    return is_automated_message(
        auto_submitted=auto,
        precedence=precedence,
        is_delivery_report=(
            ctype == "multipart/report"
            or "delivery-status"
            in str(msg.get("Content-Type", "")).lower()
        ),
        sender_locals=(local,),
        marker_text=t,
        markers=markers,
    )


def clamp(v, lo=1, hi=5):
    return max(lo, min(hi, int(round(v))))


def tone_heuristic(text: str):
    warmth = score_warmth(text)
    directness = score_directness(text)
    urgency = score_urgency(text)

    tone = {
        "formality": score_formality(text),
        "warmth": clamp(warmth),
        "directness": clamp(directness),
        "urgency": clamp(urgency),
        "deference": score_deference(text),
    }
    return tone, score_acts(text)


def parse_date(msg):
    try:
        d = parsedate_to_datetime(msg.get("Date"))
        if d is not None:
            return d.isoformat()
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, default=ROOT / "data/input")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "submission/output")
    args = ap.parse_args()
    t0 = time.perf_counter()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    ledger_rows = load_jsonl(args.input_dir / "source_ledger.jsonl")
    ledger = {r["message_id"]: r for r in ledger_rows}

    messages = {}
    header_ids_by_mid = {}
    raw_data = {}
    for mid in sorted(ledger):
        lr = ledger[mid]
        try:
            eml_path = resolve_corpus_path(args.input_dir, lr["eml_path"])
        except ValueError as exc:
            raise SystemExit(f"input path rejected: {exc}") from exc
        raw = eml_path.read_bytes()
        raw_data[mid] = raw
        msg = PARSER.parsebytes(raw)
        messages[mid] = msg
        hmid = str(msg.get("Message-ID") or "").strip()
        if hmid:
            header_ids_by_mid[mid] = hmid

    # Only IDs occurring in exactly one message are safe structural pointers.
    header_mid_to_mid = build_header_mid_index(header_ids_by_mid)

    occurrences = []
    by_addr = defaultdict(list)
    display_by_addr = defaultdict(Counter)
    occ_by_message_field = defaultdict(list)
    for mid in sorted(messages):
        msg, lr = messages[mid], ledger[mid]
        for field, hdr in (("FROM", "From"), ("TO", "To"), ("CC", "Cc")):
            vals = msg.get_all(hdr) or []
            for i, (disp, addr) in enumerate(getaddresses(vals)):
                if not addr:
                    continue
                addr_n = norm_addr(addr)
                oid = occ_id(mid, field, i)
                row = {
                    "occurrence_id": oid,
                    "message_id": mid,
                    "header_field": field,
                    "raw_address": addr_n,
                    "raw_display_name": disp or None,
                    "org_id": lr["org_id"],
                    "workspace_id": lr["workspace_id"],
                }
                occurrences.append(row)
                by_addr[(lr["org_id"], addr_n)].append(row)
                if disp:
                    display_by_addr[(lr["org_id"], addr_n)][disp.strip()] += 1
                occ_by_message_field[(mid, field)].append(row)

    # from_party_id must name a canonical party holding the From address, and a
    # party needs at least one address occurrence.
    senderless = sorted(mid for mid in messages if not occ_by_message_field[(mid, "FROM")])
    if senderless:
        raise SystemExit(
            "input rejected: message(s) without a From address cannot be "
            f"attributed to a canonical party: {', '.join(senderless)}"
        )

    identity_profiles = build_identity_profiles(
        by_addr=by_addr,
        display_by_addr=display_by_addr,
        messages=messages,
        raw_data=raw_data,
        ledger=ledger,
        occ_by_message_field=occ_by_message_field,
    )
    party_for_addr, canonical_parties, assignments, possible_same = resolve_identities(
        by_addr=by_addr,
        display_by_addr=display_by_addr,
        profiles=identity_profiles,
    )

    thread_root, reply_to, thread_ev = reconstruct_threads(
        messages=messages,
        ledger=ledger,
        occ_by_message_field=occ_by_message_field,
        party_for_addr=party_for_addr,
        header_mid_to_mid=header_mid_to_mid,
    )

    participants = []
    tone_rows = []
    authored_rows = []
    date_by_mid = {}
    dyad_all = defaultdict(list)
    dyad_scored = defaultdict(list)

    for mid in sorted(messages):
        msg, lr = messages[mid], ledger[mid]
        org, ws = lr["org_id"], lr["workspace_id"]
        from_occ = occ_by_message_field[(mid, "FROM")]
        to_occ = occ_by_message_field[(mid, "TO")]
        cc_occ = occ_by_message_field[(mid, "CC")]
        from_pid = party_for_addr[(org, from_occ[0]["raw_address"])]
        to_pids = sorted({party_for_addr[(org, o["raw_address"])] for o in to_occ})
        cc_pids = sorted({party_for_addr[(org, o["raw_address"])] for o in cc_occ})
        all_header_addrs = {o["raw_address"] for o in from_occ + to_occ + cc_occ}
        audience = audience_completeness(
            lr.get("mailbox_owner_address", ""), all_header_addrs
        )

        ref, body = text_part(raw_data[mid])
        spans = authored_spans(body)
        authored = clean_authored(body, spans)
        subject = str(msg.get("Subject") or "")
        automated = is_automated(msg, from_occ[0]["raw_address"] if from_occ else "", subject, authored)
        on_behalf_of_pid = None
        if from_occ:
            on_behalf_of_pid = resolve_on_behalf_of(
                org_id=org,
                from_address=from_occ[0]["raw_address"],
                body=body,
                profiles=identity_profiles,
                party_for_addr=party_for_addr,
            )
        participants.append({
            "message_id": mid,
            "org_id": org,
            "workspace_id": ws,
            "from_party_id": from_pid,
            "on_behalf_of_party_id": on_behalf_of_pid,
            "to_party_ids": to_pids,
            "cc_party_ids": cc_pids,
            "audience_completeness": audience,
            "thread_id": stable_id("thread_", thread_root[mid]),
            "reply_to_message_id": reply_to[mid],
            "thread_evidence": thread_ev[mid],
            "is_automated": automated,
        })
        authored_rows.append({
            "message_id": mid,
            "part_ref": ref,
            "authored_spans": [{"span_start": a, "span_end": b} for a, b in spans],
            "method": "conservative_multilingual_v2",
        })

        lang = detect_language(authored)
        words = word_tokens(authored)
        fallback_ev = evidence_span(body, spans)
        insufficient = automated or fallback_ev is None or (len(words) < 4 and not re.search(r"[!?]", authored))
        if insufficient:
            tone = None
            acts = []
            verdict = "INSUFFICIENT_EVIDENCE"
            evidence = []
            conf = 0.90 if automated or fallback_ev is None else 0.55
        else:
            tone, acts = tone_heuristic(authored)
            verdict = "SCORED"
            ev = select_prediction_evidence(
                body,
                spans,
                tone,
                acts,
                score_urgency=score_urgency,
                score_warmth=score_warmth,
                score_directness=score_directness,
                score_acts=score_acts,
            ) or fallback_ev
            s, e, q = ev
            evidence = [{"part_ref": ref, "span_start": s, "span_end": e, "quote": q}]
            conf = confidence_rank(
                body,
                spans,
                tone,
                acts,
                ev,
                score_urgency=score_urgency,
                score_warmth=score_warmth,
                score_directness=score_directness,
                score_acts=score_acts,
            )

        auth_hash = sha256_bytes(authored.encode("utf-8"))
        tone_rows.append({
            "message_id": mid,
            "org_id": org,
            "workspace_id": ws,
            "from_party_id": from_pid,
            "to_party_ids": to_pids,
            "tone": tone,
            "acts": acts,
            "verdict": verdict,
            "confidence": conf,
            "evidence": evidence,
            "provenance": {
                "source_event_id": lr["source_event_id"],
                "eml_sha256": lr["eml_sha256"],
                "authored_text_sha256": auth_hash,
                "model_ref": "rubric-hybrid-0.2",
            },
            "language": lang,
        })
        date_by_mid[mid] = parse_date(msg)
        for tp in to_pids:
            key = (org, ws, from_pid, tp)
            dyad_all[key].append(mid)
            if verdict == "SCORED":
                dyad_scored[key].append(mid)

    tone_by_mid = {r["message_id"]: r for r in tone_rows}
    profiles = []
    for (org, ws, fp, tp), mids in sorted(dyad_all.items()):
        scored = sorted(set(dyad_scored.get((org, ws, fp, tp), [])))
        tone = None
        verdict = "INSUFFICIENT_EVIDENCE"
        acts_dist = {}
        stability = {
            "per_axis_stddev": {},
            "trend": None,
            "method": "insufficient_scored_observations",
        }
        if len(scored) >= 3:
            verdict = "SCORED"
            tone, acts_dist, stability = aggregate_directional_profile(
                scored,
                tone_by_mid,
                date_by_mid,
            )
        if not scored:
            continue
        first_message_at, last_message_at = timestamp_bounds(mids, date_by_mid)
        profiles.append({
            "org_id": org,
            "workspace_id": ws,
            "from_party_id": fp,
            "to_party_id": tp,
            "direction": "FROM_TO",
            "tone": tone,
            "acts_distribution": acts_dist,
            "n_messages": len(set(mids)),
            "n_scored_messages": len(scored),
            "stability": stability,
            "first_message_at": first_message_at,
            "last_message_at": last_message_at,
            "provenance": {"message_ids": scored},
            "verdict": verdict,
        })

    edges = []

    assignments.sort(key=lambda r: r["occurrence_id"])
    canonical_parties.sort(key=lambda r: r["party_id"])
    participants.sort(key=lambda r: r["message_id"])
    tone_rows.sort(key=lambda r: r["message_id"])
    authored_rows.sort(key=lambda r: r["message_id"])
    profiles.sort(key=lambda r: (r["org_id"], r.get("workspace_id") or "", r["from_party_id"], r["to_party_id"]))

    files = {
        "party_assignments.jsonl": assignments,
        "canonical_parties.jsonl": canonical_parties,
        "possible_same_party.jsonl": possible_same,
        "message_participants.jsonl": participants,
        "tone_observations.jsonl": tone_rows,
        "relationship_tone_profiles.jsonl": profiles,
        "relationship_edges.jsonl": edges,
        "authored_region_report.jsonl": authored_rows,
    }
    for name, rows in files.items():
        dump_jsonl(out / name, rows)

    scored = [r for r in tone_rows if r["verdict"] == "SCORED"]
    pred_dist = {}
    for ax in AXES:
        vals = [r["tone"][ax] for r in scored]
        pred_dist[ax] = {
            "n": len(vals),
            "sd": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "hist": {str(i): vals.count(i) for i in range(1, 6)},
        }

    hashes = {name: sha256_file(out / name) for name in sorted(files)}
    config_hash, config_basis = configuration_fingerprint()
    elapsed = time.perf_counter() - t0
    quality = {
        "input_counts": {"messages": len(messages), "occurrences": len(occurrences)},
        "output_counts": {
            "party_assignments": len(assignments),
            "canonical_parties": len(canonical_parties),
            "possible_same_party": len(possible_same),
            "message_participants": len(participants),
            "tone_observations": len(tone_rows),
            "relationship_tone_profiles": len(profiles),
            "relationship_edges": len(edges),
        },
        "coverage": {
            "occurrence_assignment": {"numerator": len(assignments), "denominator": len(occurrences), "rate": len(assignments) / len(occurrences)},
            "message_participation": {"numerator": len(participants), "denominator": len(messages), "rate": len(participants) / len(messages)},
            "tone_observation": {"numerator": len(tone_rows), "denominator": len(messages), "rate": len(tone_rows) / len(messages)},
        },
        "party_metrics": {"note": "public scorer metrics are stored separately after the first full run"},
        "tone_metrics": {"note": "public scorer metrics are stored separately after the first full run"},
        "abstention": {
            "scored": len(scored),
            "insufficient_evidence": len(tone_rows) - len(scored),
            "rate": (len(tone_rows) - len(scored)) / len(tone_rows),
        },
        "distributions": {"tone_axes": pred_dist},
        "separation": {
            "tone_used_in_identity_layer": False,
            "tone_used_in_access_decisions": False,
            "enforcement_note": "Identity and participation are computed before tone; tone fields are never inputs to canonicalization, threading, audience, or access decisions.",
        },
        "runtime": {"seconds": round(elapsed, 6)},
        "llm_usage": {"used": False, "calls": 0, "cost": 0},
        "configuration_fingerprint": config_hash,
        "configuration_fingerprint_basis": config_basis,
        "output_hashes": hashes,
    }
    (out / "quality_report.json").write_text(json.dumps(quality, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "ok",
        "messages": len(messages),
        "occurrences": len(occurrences),
        "parties": len(canonical_parties),
        "scored": len(scored),
        "abstained": len(tone_rows) - len(scored),
        "profiles": len(profiles),
        "runtime_seconds": round(elapsed, 3),
    }, indent=2))


if __name__ == "__main__":
    main()
