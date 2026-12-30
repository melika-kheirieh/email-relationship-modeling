from email.message import EmailMessage

from tests.helpers.support import load_jsonl, run_message_corpus
from tools.authored_region import text_part


def _message(
    *,
    header_id,
    sender,
    recipient,
    subject,
    date,
    body,
    in_reply_to=None,
):
    message = EmailMessage()
    message["Message-ID"] = f"<{header_id}@example.test>"
    message["Date"] = date
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    if in_reply_to is not None:
        message["In-Reply-To"] = in_reply_to
    message.set_content(body)
    return message


def _forward_with_wrapper(*, inner, **kwargs):
    wrapper = _message(**kwargs)
    wrapper.add_attachment(inner)
    return wrapper


def _run_fixture(tmp_path, specs):
    messages = []
    for index, spec in enumerate(specs, 1):
        messages.append(
            {
                **{key: value for key, value in spec.items() if key != "message"},
                "raw": spec["message"].as_bytes(),
                "source_event_id": f"event_attack_{index}",
                "org_id": spec.get("org_id", "org_attack"),
                "workspace_id": spec.get("workspace_id", "ws_attack"),
                "source_system": "cross_layer_fixture",
                "ingested_at": "2026-08-15T00:00:00+00:00",
            }
        )
    output_dir = run_message_corpus(
        tmp_path,
        messages,
        default_mailbox_owner="client@example.test",
    )
    return {
        name: load_jsonl(output_dir / name)
        for name in (
            "canonical_parties.jsonl",
            "possible_same_party.jsonl",
            "message_participants.jsonl",
            "tone_observations.jsonl",
            "relationship_tone_profiles.jsonl",
            "authored_region_report.jsonl",
        )
    }


def _party_by_address(rows, address):
    return next(row for row in rows if address in row["addresses"])


def test_role_mailbox_multiple_signers_quote_thread_and_tone_stay_separate(tmp_path):
    alice = _message(
        header_id="alice-person",
        sender="Alice Stone <alice.stone@example.test>",
        recipient="Client <client@example.test>",
        subject="Identity control",
        date="Sat, 15 Aug 2026 08:00:00 +0000",
        body="Please review the identity note.\n\n-- \nAlice Stone\n",
    )
    bob = _message(
        header_id="bob-person",
        sender="Bob Reed <bob.reed@example.test>",
        recipient="Client <client@example.test>",
        subject="Identity control two",
        date="Sat, 15 Aug 2026 08:05:00 +0000",
        body="Please review the second note.\n\n-- \nBob Reed\n",
    )
    legal_alice = _message(
        header_id="legal-alice",
        sender="Legal <legal@example.test>",
        recipient="Client <client@example.test>",
        subject="Role matter",
        date="Sat, 15 Aug 2026 09:00:00 +0000",
        body=(
            "Noted, thank you for the update.\n\n"
            "-- \nAlice Stone\nLegal\n\n"
            "-----Original Message-----\n"
            "This is unacceptable. This is my third request.\n\n"
            "-- \nBob Reed\n"
        ),
    )
    legal_bob = _message(
        header_id="legal-bob",
        sender="Legal <legal@example.test>",
        recipient="Client <client@example.test>",
        subject="Re: Role matter",
        date="Sat, 15 Aug 2026 10:00:00 +0000",
        in_reply_to="<legal-alice@example.test>",
        body="The neutral status update is attached.\n\n-- \nBob Reed\n",
    )
    billing_one = _message(
        header_id="billing-one",
        sender="Billing <billing@example.test>",
        recipient="Client <client@example.test>",
        subject="Billing control one",
        date="Sat, 15 Aug 2026 11:00:00 +0000",
        body="The first billing update is attached.\n\n-- \nAlice Stone\n",
    )
    billing_two = _message(
        header_id="billing-two",
        sender="Billing <billing@example.test>",
        recipient="Client <client@example.test>",
        subject="Billing control two",
        date="Sat, 15 Aug 2026 12:00:00 +0000",
        body="The second billing update is attached.\n\n-- \nAlice Stone\n",
    )

    rows = _run_fixture(
        tmp_path,
        [
            {"message_id": "msg_alice_person", "message": alice},
            {"message_id": "msg_bob_person", "message": bob},
            {"message_id": "msg_legal_alice", "message": legal_alice},
            {"message_id": "msg_legal_bob", "message": legal_bob},
            {"message_id": "msg_billing_one", "message": billing_one},
            {"message_id": "msg_billing_two", "message": billing_two},
        ],
    )
    parties = rows["canonical_parties.jsonl"]
    participants = {r["message_id"]: r for r in rows["message_participants.jsonl"]}
    tones = {r["message_id"]: r for r in rows["tone_observations.jsonl"]}

    alice_party = _party_by_address(parties, "alice.stone@example.test")
    bob_party = _party_by_address(parties, "bob.reed@example.test")
    legal_party = _party_by_address(parties, "legal@example.test")
    billing_party = _party_by_address(parties, "billing@example.test")

    assert alice_party["party_id"] != bob_party["party_id"]
    assert legal_party["party_kind"] == "ROLE_MAILBOX"
    assert legal_party["addresses"] == ["legal@example.test"]
    assert billing_party["party_kind"] == "ROLE_MAILBOX"
    assert participants["msg_legal_alice"]["from_party_id"] == legal_party["party_id"]
    assert participants["msg_legal_bob"]["from_party_id"] == legal_party["party_id"]
    assert participants["msg_legal_alice"]["on_behalf_of_party_id"] == alice_party["party_id"]
    assert participants["msg_legal_bob"]["on_behalf_of_party_id"] == bob_party["party_id"]
    assert participants["msg_billing_one"]["on_behalf_of_party_id"] == alice_party["party_id"]
    assert participants["msg_billing_two"]["on_behalf_of_party_id"] == alice_party["party_id"]
    assert participants["msg_legal_bob"]["reply_to_message_id"] == "msg_legal_alice"

    neutral = tones["msg_legal_alice"]
    assert neutral["tone"]["urgency"] == 3
    assert neutral["tone"]["warmth"] != 1
    assert "ESCALATION" not in neutral["acts"]
    assert neutral["evidence"][0]["quote"] == "Noted, thank you for the update."
    assert "Bob Reed" not in neutral["evidence"][0]["quote"]


def test_forwarded_rfc822_collision_cross_domain_and_workspace_are_isolated(tmp_path):
    first = _message(
        header_id="firm-a",
        sender="Alex Martin <alex.martin@firm-a.test>",
        recipient="Client <client@example.test>",
        subject="Quarterly collision",
        date="Sat, 15 Aug 2026 08:00:00 +0000",
        body="The firm A update is attached.\n\n-- \nAlex Martin\n",
    )
    embedded = _message(
        header_id="embedded",
        sender="Other Person <other@firm-a.test>",
        recipient="Alex Martin <alex.martin@firm-a.test>",
        subject="Forwarded hostile history",
        date="Fri, 14 Aug 2026 08:00:00 +0000",
        body=(
            "This is unacceptable. This is my third request.\n\n"
            "-- \nOther Person\n"
        ),
    )
    collision = _forward_with_wrapper(
        inner=embedded,
        header_id="firm-b",
        sender="Alex Martin <alex_martin@firm-b.test>",
        recipient="Client <client@example.test>",
        subject="Re: Quarterly collision",
        date="Sat, 15 Aug 2026 09:00:00 +0000",
        in_reply_to="<firm-a@example.test>",
        body="Noted, thank you for the forwarded update.",
    )
    valid_reply = _message(
        header_id="firm-b-reply",
        sender="Client <client@example.test>",
        recipient="Alex Martin <alex_martin@firm-b.test>",
        subject="Re: Quarterly collision",
        date="Sat, 15 Aug 2026 10:00:00 +0000",
        in_reply_to="<firm-b@example.test>",
        body="Thank you, the current update is clear.",
    )

    part_ref, selected = text_part(collision.as_bytes())
    assert any(
        part.get_content_type() == "message/rfc822"
        for part in collision.walk()
    )
    assert part_ref == "text/plain"
    assert selected.strip() == "Noted, thank you for the forwarded update."

    rows = _run_fixture(
        tmp_path,
        [
            {"message_id": "msg_firm_a", "message": first, "workspace_id": "ws_a"},
            {"message_id": "msg_firm_b", "message": collision, "workspace_id": "ws_b"},
            {"message_id": "msg_firm_b_reply", "message": valid_reply, "workspace_id": "ws_b"},
        ],
    )
    parties = rows["canonical_parties.jsonl"]
    participants = {r["message_id"]: r for r in rows["message_participants.jsonl"]}
    tones = {r["message_id"]: r for r in rows["tone_observations.jsonl"]}
    authored = {r["message_id"]: r for r in rows["authored_region_report.jsonl"]}

    firm_a = _party_by_address(parties, "alex.martin@firm-a.test")
    firm_b = _party_by_address(parties, "alex_martin@firm-b.test")
    assert firm_a["party_id"] != firm_b["party_id"]
    assert firm_a["addresses"] == ["alex.martin@firm-a.test"]
    assert firm_b["addresses"] == ["alex_martin@firm-b.test"]
    assert participants["msg_firm_b"]["reply_to_message_id"] is None
    assert participants["msg_firm_b"]["thread_id"] != participants["msg_firm_a"]["thread_id"]
    assert participants["msg_firm_b_reply"]["reply_to_message_id"] == "msg_firm_b"
    assert participants["msg_firm_b_reply"]["thread_id"] == participants["msg_firm_b"]["thread_id"]
    assert "other@firm-a.test" not in {
        address for party in parties for address in party["addresses"]
    }
    assert authored["msg_firm_b"]["part_ref"] == "text/plain"
    assert tones["msg_firm_b"]["tone"]["urgency"] == 3
    assert tones["msg_firm_b"]["tone"]["warmth"] != 1
    assert "ESCALATION" not in tones["msg_firm_b"]["acts"]
    assert tones["msg_firm_b"]["evidence"][0]["quote"] == (
        "Noted, thank you for the forwarded update."
    )


def test_same_identity_across_workspaces_keeps_profiles_and_provenance_scoped(tmp_path):
    specs = []
    for workspace, hour_offset in (("ws_a", 0), ("ws_b", 3)):
        for index in range(3):
            message_id = f"msg_{workspace}_{index}"
            message = _message(
                header_id=f"{workspace}-{index}",
                sender="Taylor Reed <taylor.reed@example.test>",
                recipient="Client <client@example.test>",
                subject=f"Workspace update {index}",
                date=f"Sat, 15 Aug 2026 {8 + hour_offset + index:02d}:00:00 +0000",
                body="The routine workspace update is attached for review.",
            )
            specs.append(
                {
                    "message_id": message_id,
                    "message": message,
                    "workspace_id": workspace,
                }
            )

    rows = _run_fixture(tmp_path, specs)
    parties = rows["canonical_parties.jsonl"]
    observations = {
        row["message_id"]: row for row in rows["tone_observations.jsonl"]
    }
    sender = _party_by_address(parties, "taylor.reed@example.test")
    recipient = _party_by_address(parties, "client@example.test")

    assert sender["workspace_id"] is None
    assert recipient["workspace_id"] is None
    profiles = [
        row
        for row in rows["relationship_tone_profiles.jsonl"]
        if row["from_party_id"] == sender["party_id"]
        and row["to_party_id"] == recipient["party_id"]
    ]
    assert {row["workspace_id"] for row in profiles} == {"ws_a", "ws_b"}
    assert all(row["n_scored_messages"] == 3 for row in profiles)
    for profile in profiles:
        assert {
            observations[mid]["workspace_id"]
            for mid in profile["provenance"]["message_ids"]
        } == {profile["workspace_id"]}
