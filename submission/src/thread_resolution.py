from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

try:
    from .common import norm_addr
    from .message_classification import (
        SHARED_AUTO_MARKERS,
        is_automated_message,
    )
except ImportError:
    from common import norm_addr
    from message_classification import SHARED_AUTO_MARKERS, is_automated_message


_REPLY_PREFIX_RE = re.compile(r"^(?:re|fw|fwd|tr|antw)\s*:\s*", re.IGNORECASE)
_SUBJECT_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalized_subject(subject: str) -> str:
    """Strip stacked multilingual reply/forward prefixes deterministically."""
    s = (subject or "").strip().lower()
    while True:
        new = _REPLY_PREFIX_RE.sub("", s)
        if new == s:
            return re.sub(r"\s+", " ", s).strip()
        s = new


def _subject_tokens(subject: str) -> set[str]:
    return set(_SUBJECT_TOKEN_RE.findall(normalized_subject(subject)))


def normalize_message_id(value) -> str | None:
    normalized = str(value or "").strip()
    return normalized or None


def build_header_mid_index(message_id_by_mid) -> dict[str, str]:
    """Return only unique normalized Message-ID -> message-id mappings."""
    occurrences = defaultdict(list)
    for mid, header_mid in sorted(message_id_by_mid.items()):
        normalized = normalize_message_id(header_mid)
        if normalized is not None:
            occurrences[normalized].append(mid)
    return {
        header_mid: mids[0]
        for header_mid, mids in occurrences.items()
        if len(mids) == 1
    }


def _parse_date(msg) -> datetime | None:
    try:
        parsed = parsedate_to_datetime(msg.get("Date"))
    except Exception:
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        # Naive email dates are interpreted as UTC, never as local time.
        return parsed.replace(tzinfo=timezone.utc)
    try:
        return parsed.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        return None


def _date_sort_key(value: datetime | None, mid: str):
    """Known dates first, then unknown dates, with a stable message tie-break."""
    if value is None:
        return (1, (), mid)
    return (0, (value,), mid)


def _ordered_candidate(candidates, facts):
    """Choose the latest known date, or the stable latest unknown candidate."""
    known = [mid for mid in candidates if facts[mid]["date"] is not None]
    pool = known or list(candidates)
    return max(pool, key=lambda mid: _date_sort_key(facts[mid]["date"], mid))


def _is_automated_for_threading(msg, from_addresses: set[str]) -> bool:
    auto = str(msg.get("Auto-Submitted") or "").strip().lower()
    precedence = str(msg.get("Precedence") or "").strip().lower()
    ctype = str(msg.get("Content-Type") or "").lower()
    subject = str(msg.get("Subject") or "").lower()

    sender_locals = (
        norm_addr(address).split("@", 1)[0]
        for address in from_addresses
    )
    return is_automated_message(
        auto_submitted=auto,
        precedence=precedence,
        is_delivery_report=(
            "multipart/report" in ctype or "delivery-status" in ctype
        ),
        sender_locals=sender_locals,
        marker_text=subject,
        markers=SHARED_AUTO_MARKERS,
    )


def audience_completeness(mailbox_owner_address: str, visible_addresses) -> str:
    """Classify recipient visibility without inventing a missing BCC party.

    The ledger mailbox owner is evidence that the mailbox received the message.
    If that address is absent from From/To/Cc, the visible audience is incomplete.
    """
    owner = norm_addr(mailbox_owner_address)
    if not owner:
        return "UNKNOWN"
    visible = {norm_addr(a) for a in visible_addresses if a}
    if owner in visible:
        return "COMPLETE"
    return "INCOMPLETE_BCC_SUSPECTED"


def _build_facts(messages, ledger, occ_by_message_field, party_for_addr):
    facts = {}
    for mid, msg in messages.items():
        org = ledger[mid]["org_id"]
        from_occ = occ_by_message_field[(mid, "FROM")]
        recipient_occ = (
            occ_by_message_field[(mid, "TO")]
            + occ_by_message_field[(mid, "CC")]
        )
        from_addresses = {o["raw_address"] for o in from_occ}
        sender_parties = {
            party_for_addr[(org, o["raw_address"])] for o in from_occ
        }
        recipient_parties = {
            party_for_addr[(org, o["raw_address"])] for o in recipient_occ
        }
        facts[mid] = {
            "org_id": org,
            "workspace_id": ledger[mid]["workspace_id"],
            "subject": str(msg.get("Subject") or ""),
            "normalized_subject": normalized_subject(str(msg.get("Subject") or "")),
            "date": _parse_date(msg),
            "sender_parties": sender_parties,
            "recipient_parties": recipient_parties,
            "participants": sender_parties | recipient_parties,
            "automated": _is_automated_for_threading(msg, from_addresses),
        }
    return facts


def _header_target_is_valid(child_mid: str, target_mid: str, facts) -> bool:
    """Validate a header target before allowing it to connect components."""
    if child_mid == target_mid:
        return False
    child = facts[child_mid]
    target = facts[target_mid]
    if child["org_id"] != target["org_id"]:
        return False
    # Workspace is a real isolation boundary in this challenge. A corrupt
    # Message-ID pointer must never join two workspace-scoped histories.
    if child["workspace_id"] != target["workspace_id"]:
        return False
    if child["date"] and target["date"] and child["date"] < target["date"]:
        return False

    overlap = len(child["participants"] & target["participants"])
    if overlap == 0:
        return False

    if (
        child["normalized_subject"]
        and child["normalized_subject"] == target["normalized_subject"]
    ):
        return True

    # Subject drift is allowed, but only with much stronger continuity and
    # bounded time. This protects against unrelated/corrupt header pointers.
    reciprocal = bool(
        child["sender_parties"] & target["recipient_parties"]
    ) and bool(target["sender_parties"] & child["recipient_parties"])
    if not reciprocal or overlap < 2:
        return False
    if child["date"] is None or target["date"] is None:
        return False
    delta_days = (child["date"] - target["date"]).total_seconds() / 86400
    if delta_days > 14:
        return False

    left = _subject_tokens(child["subject"])
    right = _subject_tokens(target["subject"])
    if not left or not right:
        return False
    shared = len(left & right)
    containment = shared / min(len(left), len(right))
    return containment >= 0.6


def _is_safe_subject_drift(child, target) -> bool:
    """Conservative no-header subject drift: one subject extends the other."""
    if child["date"] is None or target["date"] is None:
        return False
    delta_days = (child["date"] - target["date"]).total_seconds() / 86400
    if not (0 <= delta_days <= 7):
        return False

    overlap = len(child["participants"] & target["participants"])
    reciprocal = bool(
        child["sender_parties"] & target["recipient_parties"]
    ) and bool(target["sender_parties"] & child["recipient_parties"])
    if overlap < 2 or not reciprocal:
        return False

    left = _subject_tokens(child["subject"])
    right = _subject_tokens(target["subject"])
    if len(left) < 2 or len(right) < 2 or left == right:
        return False

    # A suffix/prefix addition such as "Room plan 2031-7788" ->
    # "Room plan 2031-7788 - variance" is a controlled drift. Merely sharing
    # generic tokens is not enough.
    smaller, larger = (left, right) if len(left) <= len(right) else (right, left)
    return smaller < larger and len(smaller) / len(larger) >= 0.75


def reconstruct_threads(
    *,
    messages,
    ledger,
    occ_by_message_field,
    party_for_addr,
    header_mid_to_mid,
):
    """Return deterministic thread roots, reply targets and evidence labels."""
    facts = _build_facts(messages, ledger, occ_by_message_field, party_for_addr)
    parent = {mid: mid for mid in messages}
    evidence = {mid: "NONE" for mid in messages}
    reply_to = {mid: None for mid in messages}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    ordered = sorted(
        messages,
        key=lambda mid: _date_sort_key(facts[mid]["date"], mid),
    )

    # Header pass: validate In-Reply-To first. If corrupt/missing, fall back to
    # the newest valid known References ancestor; this also handles truncation.
    for mid in ordered:
        msg = messages[mid]
        irt = str(msg.get("In-Reply-To") or "").strip()
        irt_target = header_mid_to_mid.get(irt) if irt else None
        valid_irt_target = (
            irt_target
            if irt_target is not None
            and _header_target_is_valid(mid, irt_target, facts)
            else None
        )

        # RFC-style References preserve ancestry order; the final reference is
        # the structural direct-parent candidate. Keep that order rather than
        # choosing a target by message timestamp.
        refs = re.findall(r"<[^>]+>", str(msg.get("References") or ""))
        valid_reference_targets = []
        for ref in refs:
            candidate = header_mid_to_mid.get(ref)
            if (
                candidate is not None
                and candidate not in valid_reference_targets
                and _header_target_is_valid(mid, candidate, facts)
            ):
                valid_reference_targets.append(candidate)

        last_ref = refs[-1] if refs else None
        final_ref_target = header_mid_to_mid.get(last_ref) if last_ref else None
        valid_final_ref_target = (
            final_ref_target
            if final_ref_target is not None
            and _header_target_is_valid(mid, final_ref_target, facts)
            else None
        )

        if valid_irt_target is not None:
            # In-Reply-To is the direct-parent signal. Only override it when
            # References gives a different *valid final* parent, which is an
            # explicit structural contradiction rather than a timestamp guess.
            if (
                valid_final_ref_target is not None
                and valid_final_ref_target != valid_irt_target
            ):
                target = valid_final_ref_target
            else:
                target = valid_irt_target
        else:
            # Missing/invalid IRT: fall back to the newest structurally listed
            # valid References ancestor (the last valid item in header order).
            target = (
                valid_reference_targets[-1]
                if valid_reference_targets
                else None
            )
        if target is not None:
            union(mid, target)
            reply_to[mid] = target
            evidence[mid] = "HEADER"

    # Fallback 1: exact normalized subject + canonical participant continuity.
    # Automatic/bounce traffic is deliberately excluded: recurring generic
    # subjects are not evidence of one conversation.
    history = defaultdict(list)
    for mid in ordered:
        fact = facts[mid]
        key = (fact["org_id"], fact["workspace_id"], fact["normalized_subject"])
        if evidence[mid] == "NONE" and not fact["automated"] and fact["normalized_subject"]:
            candidates = []
            for target in history[key]:
                tf = facts[target]
                overlap = len(fact["participants"] & tf["participants"])
                if overlap < 2:
                    continue
                reciprocal = bool(
                    fact["sender_parties"] & tf["recipient_parties"]
                ) and bool(tf["sender_parties"] & fact["recipient_parties"])
                if not reciprocal:
                    continue
                if fact["date"] and tf["date"]:
                    delta_days = (fact["date"] - tf["date"]).total_seconds() / 86400
                    if not (0 <= delta_days <= 30):
                        continue
                candidates.append(target)
            if candidates:
                target = _ordered_candidate(candidates, facts)
                union(mid, target)
                reply_to[mid] = target
                evidence[mid] = "SUBJECT_PARTICIPANT"
        history[key].append(mid)

    # Fallback 2: bounded subject drift with reciprocal participants. Prefer the
    # nearest earlier candidate and do not bridge already-auto-classified mail.
    for index, mid in enumerate(ordered):
        if evidence[mid] != "NONE" or facts[mid]["automated"]:
            continue
        fact = facts[mid]
        candidates = []
        for target in ordered[:index]:
            tf = facts[target]
            if tf["automated"]:
                continue
            if fact["org_id"] != tf["org_id"] or fact["workspace_id"] != tf["workspace_id"]:
                continue
            if _is_safe_subject_drift(fact, tf):
                candidates.append(target)
        if candidates:
            target = _ordered_candidate(candidates, facts)
            union(mid, target)
            reply_to[mid] = target
            evidence[mid] = "TIME_PROXIMITY"

    roots = {mid: find(mid) for mid in messages}
    return roots, reply_to, evidence
