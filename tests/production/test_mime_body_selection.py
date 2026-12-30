"""Current-message MIME boundaries must isolate identity and tone evidence."""

from email.message import EmailMessage

import pytest

from tests.helpers.support import load_jsonl, run_message_corpus
from tools.authored_region import text_part

CURRENT_HTML = "<p>Thanks for the update. We can review this next week.</p>"
ATTACHED_TEXT = (
    "Send payment immediately now! Your delays are unacceptable.\n"
    "-- \nMallory Stone\n"
)


def message(identifier, sender):
    result = EmailMessage()
    result["Message-ID"] = f"<{identifier}@example.test>"
    result["From"] = sender
    result["To"] = "bob@example.test"
    result["Date"] = "Thu, 1 Jan 2026 09:00:00 +0000"
    result["Subject"] = identifier
    return result


def forwarded_message():
    forwarded = message("forwarded", "mallory@example.test")
    forwarded.set_content(ATTACHED_TEXT)
    return forwarded


@pytest.mark.parametrize("disposition", ["attachment", "inline", None])
def test_html_body_does_not_descend_into_forwarded_message(disposition):
    outer = message("outer", "alice@example.test")
    outer.set_content(CURRENT_HTML, subtype="html")
    outer.add_attachment(forwarded_message())
    attached = list(outer.iter_parts())[-1]
    del attached["Content-Disposition"]
    if disposition is not None:
        attached["Content-Disposition"] = disposition

    ref, body = text_part(outer.as_bytes())

    assert ref == "text/html"
    assert body == "Thanks for the update. We can review this next week.\n\n"
    assert "Mallory" not in body
    assert "Send payment" not in body


def test_html_attachment_only_has_no_eligible_body():
    outer = message("attachment-only", "alice@example.test")
    outer.make_mixed()
    outer.add_attachment("<p>Send payment immediately now!</p>", subtype="html")

    assert text_part(outer.as_bytes()) == ("none", "")


@pytest.mark.parametrize("subtype", ["plain", "html"])
def test_attachment_container_excludes_all_descendant_body_parts(subtype):
    outer = message("container-only", "alice@example.test")
    outer.make_mixed()
    container = EmailMessage()
    container.make_mixed()
    container["Content-Disposition"] = "attachment"
    child = EmailMessage()
    child.set_content(ATTACHED_TEXT if subtype == "plain" else CURRENT_HTML, subtype=subtype)
    assert child.get_content_disposition() is None
    container.attach(child)
    outer.attach(container)

    assert text_part(outer.as_bytes()) == ("none", "")


@pytest.mark.parametrize("first_subtype", ["plain", "html"])
def test_ordinary_alternatives_prefer_plain_text_regardless_of_order(first_subtype):
    outer = message("alternative", "alice@example.test")
    plain = "Current plain body: café.\n"
    html = "<p>Divergent HTML body: respond immediately!</p>"
    bodies = {"plain": plain, "html": html}
    second = "html" if first_subtype == "plain" else "plain"
    outer.set_content(bodies[first_subtype], subtype=first_subtype)
    outer.add_alternative(bodies[second], subtype=second)

    assert text_part(outer.as_bytes()) == ("text/plain", plain)


def test_attached_plain_text_does_not_override_eligible_html():
    outer = message("html-with-text-file", "alice@example.test")
    outer.set_content(CURRENT_HTML, subtype="html")
    outer.add_attachment(ATTACHED_TEXT, subtype="plain")

    assert text_part(outer.as_bytes()) == (
        "text/html", "Thanks for the update. We can review this next week.\n\n"
    )


def html_with_named_text_file(identifier, sender, naming):
    outer = message(identifier, sender)
    outer.set_content(CURRENT_HTML, subtype="html")
    if naming == "inline_filename":
        outer.add_attachment(ATTACHED_TEXT, subtype="plain", disposition="inline", filename="notes.txt")
    else:
        outer.add_attachment(ATTACHED_TEXT, subtype="plain", filename="notes.txt")
        attached = list(outer.iter_parts())[-1]
        del attached["Content-Disposition"]
        attached.set_param("name", "notes.txt")
        assert attached.get_content_disposition() is None
    return outer


@pytest.mark.parametrize("naming", ["inline_filename", "content_type_name"])
def test_named_text_file_does_not_override_eligible_html(naming):
    outer = html_with_named_text_file("named-text-file", "alice@example.test", naming)

    assert text_part(outer.as_bytes()) == (
        "text/html", "Thanks for the update. We can review this next week.\n\n"
    )


@pytest.mark.parametrize("naming", ["inline_filename", "content_type_name"])
def test_named_text_file_cannot_merge_identities_or_supply_tone(tmp_path, naming):
    outer = html_with_named_text_file("outer", "alice@example.test", naming)
    mallory = message("mallory", "mallory@example.test")
    mallory.set_content("I approve the filing. Please proceed.\n-- \nMallory Stone\n")

    output = run_message_corpus(
        tmp_path,
        [
            {"message_id": "msg_outer", "raw": outer.as_bytes()},
            {"message_id": "msg_mallory", "raw": mallory.as_bytes()},
        ],
        default_mailbox_owner="bob@example.test",
    )
    parties = load_jsonl(output / "canonical_parties.jsonl")
    assert all(len(p["addresses"]) == 1 for p in parties)

    observation = {
        r["message_id"]: r for r in load_jsonl(output / "tone_observations.jsonl")
    }["msg_outer"]
    assert observation["verdict"] == "SCORED"
    assert "COMPLAINT" not in observation["acts"]
    for evidence in observation["evidence"]:
        assert evidence["part_ref"] == "text/html"
        assert "payment" not in evidence["quote"]


def test_forwarded_signature_and_prose_cannot_be_attributed_to_outer_sender(tmp_path):
    outer = message("outer", "alice@example.test")
    outer.set_content(CURRENT_HTML, subtype="html")
    outer.add_attachment(forwarded_message())
    mallory = message("mallory", "mallory@example.test")
    mallory.set_content("I approve the filing. Please proceed.\n-- \nMallory Stone\n")
    only_attachment = message("attachment-only", "carol@example.test")
    only_attachment.make_mixed()
    only_attachment.add_attachment("<p>Send payment immediately now!</p>", subtype="html")

    output = run_message_corpus(
        tmp_path,
        [
            {"message_id": "msg_outer", "raw": outer.as_bytes()},
            {"message_id": "msg_mallory", "raw": mallory.as_bytes()},
            {"message_id": "msg_attachment_only", "raw": only_attachment.as_bytes()},
        ],
        default_mailbox_owner="bob@example.test",
    )
    parties = load_jsonl(output / "canonical_parties.jsonl")
    alice_party = next(p for p in parties if "alice@example.test" in p["addresses"])
    mallory_party = next(p for p in parties if "mallory@example.test" in p["addresses"])
    assert alice_party["party_id"] != mallory_party["party_id"]
    assert alice_party["addresses"] == ["alice@example.test"]

    participants = {r["message_id"]: r for r in load_jsonl(output / "message_participants.jsonl")}
    tones = {r["message_id"]: r for r in load_jsonl(output / "tone_observations.jsonl")}
    authored = {r["message_id"]: r for r in load_jsonl(output / "authored_region_report.jsonl")}
    observation = tones["msg_outer"]
    assert participants["msg_outer"]["from_party_id"] == alice_party["party_id"]
    assert observation["from_party_id"] == alice_party["party_id"]
    assert observation["verdict"] == "SCORED"
    assert observation["tone"]["urgency"] < 5
    assert "COMPLAINT" not in observation["acts"]
    assert authored["msg_outer"]["part_ref"] == "text/html"
    assert observation["evidence"]
    source = "Thanks for the update. We can review this next week.\n\n"
    for evidence in observation["evidence"]:
        assert evidence["part_ref"] == "text/html"
        assert evidence["quote"] == source[evidence["span_start"]:evidence["span_end"]]
        assert "payment" not in evidence["quote"]
        assert "Mallory" not in evidence["quote"]

    assert authored["msg_attachment_only"]["part_ref"] == "none"
    assert tones["msg_attachment_only"]["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert tones["msg_attachment_only"]["evidence"] == []
    assert tones["msg_attachment_only"]["acts"] == []
