"""Expectations written by reading the demo messages, not by copying pipeline output.

Messages are named by the local part of their Message-ID header.
"""

from email import policy
from email.parser import BytesParser

import pytest

from tests.helpers.support import INPUT_DIR, load_jsonl, run_pipeline

INES = {"ines.calder@harbourlight.example", "i.calder@harbourlight.example"}
TOMAS = {"tomas.wren@harbourlight.example"}
T_WREN = {"t.wren@harbourlight.example"}

# Every party in the headers. "T. Wren" never signs, so it must stay separate.
PEOPLE = [
    INES,
    TOMAS,
    T_WREN,
    {"odile@kilnworks.example"},
    {"joris@tidalarchive.example"},
]
SERVICES = [
    {"info@harbourlight.example"},
    {"mailer-daemon@harbourlight.example"},
    {"no-reply@bookings.example"},
]

# Three automated notices and a one-word reply.
ABSTAIN = {"ooo", "bounce", "booking", "ok"}

REPLIES = {
    "mic-stand-re": "mic-stand",
    "school-visit-re": "school-visit",
    "playlist-2": "playlist-1",
    "playlist-3": "playlist-2",
    "playlist-re": "playlist-3",
    "ok": "booking",
}

# Only acts a reader would not argue about.
CLEAR_ACTS = {
    ("mic-stand", "REQUEST"),
    ("school-visit", "REQUEST"),
    ("expo-fr", "REQUEST"),
    ("tapes-nl", "REQUEST"),
    ("info-unsigned", "REQUEST"),
    ("playlist-1", "REQUEST"),
    ("playlist-2", "REQUEST"),
    ("playlist-3", "REQUEST"),
    ("playlist-3", "ESCALATION"),
    ("playlist-re", "APOLOGY"),
    ("school-visit-re", "APPROVAL"),
    ("complaint", "COMPLAINT"),
    ("cable-count", "FYI"),
    ("expo-fr-info", "FYI"),
    ("rota", "SOCIAL"),
    ("info-signed", "SOCIAL"),
}
# "You need to finish ..." is a request that the rules do not recognise.
KNOWN_MISSES = {("playlist-2", "REQUEST")}


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    output = tmp_path_factory.mktemp("demo")
    run_pipeline(output)
    key = {}
    for row in load_jsonl(INPUT_DIR / "source_ledger.jsonl"):
        raw = (INPUT_DIR / row["eml_path"]).read_bytes()
        header = BytesParser(policy=policy.default).parsebytes(raw)["Message-ID"]
        key[row["message_id"]] = str(header).strip("<>").split("@")[0]

    def by_key(name):
        return {key[row["message_id"]]: row for row in load_jsonl(output / name)}

    return {
        "key": key,
        "output": output,
        "parties": load_jsonl(output / "canonical_parties.jsonl"),
        "messages": by_key("message_participants.jsonl"),
        "tone": by_key("tone_observations.jsonl"),
    }


def test_parties_match_the_people_in_the_messages(demo):
    addresses = {row["party_id"]: set(row["addresses"]) for row in demo["parties"]}
    assert sorted(map(sorted, addresses.values())) == sorted(
        map(sorted, PEOPLE + SERVICES)
    )
    people = [set(p["addresses"]) for p in demo["parties"] if p["party_kind"] == "PERSON"]
    assert sorted(map(sorted, people)) == sorted(map(sorted, PEOPLE))

    [pair] = load_jsonl(demo["output"] / "possible_same_party.jsonl")
    assert addresses[pair["left_party_id"]] | addresses[pair["right_party_id"]] == (
        TOMAS | T_WREN
    )


def test_shared_mailbox_is_attributed_only_when_signed(demo):
    addresses = {row["party_id"]: set(row["addresses"]) for row in demo["parties"]}
    signed = demo["messages"]["info-signed"]["on_behalf_of_party_id"]
    assert addresses[signed] == INES
    assert demo["messages"]["info-unsigned"]["on_behalf_of_party_id"] is None


def test_replies_and_threads_follow_the_conversations(demo):
    key, messages = demo["key"], demo["messages"]
    replies = {
        name: key[row["reply_to_message_id"]]
        for name, row in messages.items()
        if row["reply_to_message_id"]
    }
    assert replies == REPLIES
    # Each of the 6 replies joins an existing thread; the other 19 start one.
    assert len({row["thread_id"] for row in messages.values()}) == 25 - 6
    for child, parent in REPLIES.items():
        assert messages[child]["thread_id"] == messages[parent]["thread_id"]


def test_tone_agrees_with_a_plain_reading(demo):
    tone = demo["tone"]
    assert {k for k, row in tone.items() if row["verdict"] != "SCORED"} == ABSTAIN

    found = {(name, act) for name, row in tone.items() for act in row["acts"]}
    assert CLEAR_ACTS - found == KNOWN_MISSES

    def names(axis, value):
        return {k for k, row in tone.items() if row["tone"] and row["tone"][axis] == value}

    assert names("urgency", 1) == {"mic-stand", "tapes-nl"}  # "No rush", "Geen haast"
    assert names("urgency", 5) == {"playlist-2", "playlist-3"}  # "today", "now"
    assert names("warmth", 1) == {"complaint", "playlist-3"}
    assert names("warmth", 5) == {"rota", "info-signed"}


def test_quoted_text_does_not_set_the_reply_tone(demo):
    # The quoted originals say "No rush" and "third reminder"; the replies do not.
    assert demo["tone"]["mic-stand-re"]["tone"]["urgency"] != 1
    assert "ESCALATION" not in demo["tone"]["playlist-re"]["acts"]
    assert demo["tone"]["playlist-re"]["tone"]["warmth"] != 1
