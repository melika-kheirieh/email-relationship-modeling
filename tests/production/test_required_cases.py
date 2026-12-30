from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import getaddresses

import pytest

from tests.helpers.support import INPUT_DIR, load_jsonl, run_message_corpus, run_pipeline
from tools.authored_region import text_part


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("required_cases_output")
    run_pipeline(output_dir)
    return output_dir


def test_automated_senders_abstain_end_to_end(full_run):
    participants = {
        row["message_id"]: row
        for row in load_jsonl(full_run / "message_participants.jsonl")
    }
    tones = {
        row["message_id"]: row
        for row in load_jsonl(full_run / "tone_observations.jsonl")
    }

    automated_message_ids = [
        message_id
        for message_id, row in participants.items()
        if row.get("is_automated") is True
    ]

    # Liveness: the corpus must actually exercise this path.
    assert automated_message_ids

    ledger = {
        row["message_id"]: row
        for row in load_jsonl(INPUT_DIR / "source_ledger.jsonl")
    }
    categories = {
        "out_of_office": set(),
        "bounce": set(),
        "no_reply": set(),
    }
    parser = BytesParser(policy=policy.default)
    for message_id, row in ledger.items():
        raw = (INPUT_DIR / row["eml_path"]).read_bytes()
        message = parser.parsebytes(raw)
        sender = (getaddresses(message.get_all("From") or []) or [("", "")])[0][1]
        local = sender.lower().split("@", 1)[0]
        subject = str(message.get("Subject") or "").lower()
        auto_submitted = str(message.get("Auto-Submitted") or "").lower()
        content_type = str(message.get("Content-Type") or "").lower()

        if auto_submitted == "auto-replied" or any(
            marker in subject
            for marker in ("out of office", "afwezigheidsbericht", "absence du bureau")
        ):
            categories["out_of_office"].add(message_id)
        if (
            "multipart/report" in content_type
            or "mailer-daemon" in local
            or "postmaster" in local
        ):
            categories["bounce"].add(message_id)
        if "no-reply" in local or "noreply" in local:
            categories["no_reply"].add(message_id)

    for category, message_ids in categories.items():
        assert message_ids, f"corpus must exercise {category}"
        assert message_ids.issubset(automated_message_ids)

    for message_id in automated_message_ids:
        observation = tones[message_id]
        assert observation["verdict"] == "INSUFFICIENT_EVIDENCE"
        assert observation["tone"] is None
        assert observation["acts"] == []


def test_role_mailbox_attribution_is_end_to_end(full_run):
    parties = {
        row["party_id"]: row
        for row in load_jsonl(full_run / "canonical_parties.jsonl")
    }
    participants = load_jsonl(full_run / "message_participants.jsonl")
    role_messages = [
        row
        for row in participants
        if parties[row["from_party_id"]]["party_kind"] == "ROLE_MAILBOX"
    ]

    assert role_messages
    assert any(row["on_behalf_of_party_id"] is None for row in role_messages)
    assert any(row["on_behalf_of_party_id"] is not None for row in role_messages)
    for row in role_messages:
        assert parties[row["from_party_id"]]["party_kind"] == "ROLE_MAILBOX"
        if row["on_behalf_of_party_id"] is not None:
            assert parties[row["on_behalf_of_party_id"]]["party_kind"] == "PERSON"


def test_one_human_many_encoded_and_case_varied_surfaces(tmp_path):
    first = (
        b"Message-ID: <one@example.test>\r\n"
        b"Date: Thu, 1 Jan 2026 09:00:00 +0000\r\n"
        b"From: =?UTF-8?Q?Stone=2C_Alice?= <a.stone@example.test>\r\n"
        b"To: Recipient <recipient@example.test>\r\n"
        b"Subject: First\r\n\r\n"
        b"Please review.\r\n\r\n-- \r\nAlice Stone\r\n"
    )
    second = (
        b"Message-ID: <two@example.test>\r\n"
        b"Date: Fri, 2 Jan 2026 09:00:00 +0000\r\n"
        b"From: ALICE STONE <alice.stone@example.test>\r\n"
        b"To: Recipient <recipient@example.test>\r\n"
        b"Subject: Second\r\n\r\n"
        b"Please confirm.\r\n\r\n-- \r\nALICE STONE\r\n"
    )

    output = run_message_corpus(
        tmp_path,
        [
            {"message_id": "msg_fixture_one", "raw": first},
            {"message_id": "msg_fixture_two", "raw": second},
        ],
        default_mailbox_owner="recipient@example.test",
    )
    parties = load_jsonl(output / "canonical_parties.jsonl")
    merged = [
        row
        for row in parties
        if set(row["addresses"])
        == {"a.stone@example.test", "alice.stone@example.test"}
    ]

    assert b"=?UTF-8?Q?" in first
    assert len(merged) == 1
    assert {"Stone, Alice", "ALICE STONE"}.issubset(
        set(merged[0]["display_name_variants"])
    )


def test_invisible_recipient_is_flagged_without_party_fabrication(tmp_path):
    message = EmailMessage()
    message["Message-ID"] = "<bcc@example.test>"
    message["Date"] = "Thu, 1 Jan 2026 09:00:00 +0000"
    message["From"] = "Sender <sender@example.test>"
    message["To"] = "Visible <visible@example.test>"
    message["Subject"] = "Visible audience only"
    message.set_content("Please review the attached note.")

    output = run_message_corpus(
        tmp_path,
        [{"message_id": "msg_fixture_bcc", "raw": message.as_bytes()}],
        default_mailbox_owner="hidden.owner@example.test",
    )
    parties = load_jsonl(output / "canonical_parties.jsonl")
    participant = load_jsonl(output / "message_participants.jsonl")[0]

    assert participant["audience_completeness"] == "INCOMPLETE_BCC_SUSPECTED"
    assert "hidden.owner@example.test" not in {
        address
        for party in parties
        for address in party["addresses"]
    }


def _as_bytes(message: EmailMessage) -> bytes:
    return message.as_bytes()


def test_base64_text_plain_decodes_to_intended_text():
    message = EmailMessage()
    message.set_content(
        "Please confirm the signed copy.",
        cte="base64",
    )

    ref, text = text_part(_as_bytes(message))

    assert ref == "text/plain"
    assert "Please confirm the signed copy." in text


def test_quoted_printable_text_plain_decodes_to_intended_text():
    message = EmailMessage()
    message.set_content(
        "Merci, veuillez confirmer aujourd'hui.",
        cte="quoted-printable",
    )

    ref, text = text_part(_as_bytes(message))

    assert ref == "text/plain"
    assert "Merci, veuillez confirmer aujourd'hui." in text


def test_iso_8859_1_text_plain_decodes_to_intended_text():
    message = EmailMessage()
    message.set_content(
        "Bonjour, le café est confirmé.",
        charset="iso-8859-1",
    )

    ref, text = text_part(_as_bytes(message))

    assert ref == "text/plain"
    assert "Bonjour, le café est confirmé." in text


def test_html_only_falls_back_to_stripped_html():
    message = EmailMessage()
    message.set_content(
        "<html><body><p>Please confirm today.</p>"
        "<p>Thank you.</p></body></html>",
        subtype="html",
    )

    ref, text = text_part(_as_bytes(message))

    assert ref == "text/html"
    assert "Please confirm today." in text
    assert "Thank you." in text
    assert "<p>" not in text
    assert "<html>" not in text


def test_divergent_multipart_alternative_prefers_text_plain():
    message = EmailMessage()
    message.set_content(
        "PLAIN VERSION: Please confirm the filing.",
    )
    message.add_alternative(
        "<html><body>HTML VERSION: Ignore the filing.</body></html>",
        subtype="html",
    )

    ref, text = text_part(_as_bytes(message))

    assert ref == "text/plain"
    assert "PLAIN VERSION: Please confirm the filing." in text
    assert "HTML VERSION" not in text


def test_directional_profiles_are_distinct_and_can_differ(full_run):
    profiles = [
        row
        for row in load_jsonl(full_run / "relationship_tone_profiles.jsonl")
        if row.get("verdict") == "SCORED"
    ]

    by_key = {
        (
            row["org_id"],
            row.get("workspace_id"),
            row["from_party_id"],
            row["to_party_id"],
        ): row
        for row in profiles
    }

    reciprocal_pairs = []
    for key, forward in by_key.items():
        org_id, workspace_id, from_party_id, to_party_id = key
        reverse_key = (
            org_id,
            workspace_id,
            to_party_id,
            from_party_id,
        )
        reverse = by_key.get(reverse_key)
        if reverse is None:
            continue

        # Count each unordered pair once.
        if from_party_id < to_party_id:
            reciprocal_pairs.append((forward, reverse))

    # Liveness: the corpus must contain at least one scored pair in both directions.
    assert reciprocal_pairs

    # A directional implementation must allow the two directions to differ.
    assert any(
        forward["tone"] != reverse["tone"]
        for forward, reverse in reciprocal_pairs
    )


def test_pipeline_profiles_use_bounded_recency_aggregation(full_run):
    profiles = [
        row
        for row in load_jsonl(full_run / "relationship_tone_profiles.jsonl")
        if row["verdict"] == "SCORED"
    ]
    tones = {
        row["message_id"]: row
        for row in load_jsonl(full_run / "tone_observations.jsonl")
    }

    assert profiles
    assert all(
        row["stability"]["method"] == "unweighted_population_stddev"
        for row in profiles
    )
    assert any(
        row["stability"]["recency_weighting"]["method"]
        == "linear_timestamp_recency_0.5_to_1.0"
        for row in profiles
    )

    def differs_from_unweighted(row):
        mids = row["provenance"]["message_ids"]
        for axis in ("formality", "warmth", "directness", "urgency", "deference"):
            mean = round(sum(tones[mid]["tone"][axis] for mid in mids) / len(mids), 3)
            if row["tone"][axis] != mean:
                return True
        return False

    assert any(differs_from_unweighted(row) for row in profiles)
