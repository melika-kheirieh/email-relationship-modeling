"""Shared helpers for threading/audience tests. Not collected as tests."""

from collections import defaultdict
from email.message import EmailMessage

from submission.src.thread_resolution import (
    build_header_mid_index,
    reconstruct_threads,
)


def make_message(*, mid, subject, sender, to, date, irt=None, refs=None, auto=None):
    msg = EmailMessage()
    msg["Message-ID"] = f"<{mid}@example.test>"
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to
    msg["Date"] = date
    if irt:
        msg["In-Reply-To"] = f"<{irt}@example.test>"
    if refs:
        msg["References"] = " ".join(f"<{r}@example.test>" for r in refs)
    if auto:
        msg["Auto-Submitted"] = auto
    msg.set_content("body")
    return msg


def occurrence(mid, field, address):
    return {"message_id": mid, "header_field": field, "raw_address": address}


def run_threads(specs):
    messages = {s["mid"]: s["msg"] for s in specs}
    ledger = {
        s["mid"]: {
            "org_id": s.get("org", "org_test"),
            "workspace_id": s.get("ws", "ws_a"),
            "mailbox_owner_address": s.get("owner", "alice@example.test"),
        }
        for s in specs
    }
    occs = defaultdict(list)
    party_for_addr = {}
    for s in specs:
        mid = s["mid"]
        for field, addresses in (("FROM", s["from"]), ("TO", s["to"]), ("CC", s.get("cc", []))):
            for addr in addresses:
                occs[(mid, field)].append(occurrence(mid, field, addr))
                party_for_addr[(ledger[mid]["org_id"], addr)] = f"party_{addr}"
    hmap = build_header_mid_index({
        mid: str(msg["Message-ID"]) for mid, msg in messages.items()
    })
    return reconstruct_threads(
        messages=messages,
        ledger=ledger,
        occ_by_message_field=occs,
        party_for_addr=party_for_addr,
        header_mid_to_mid=hmap,
    )
