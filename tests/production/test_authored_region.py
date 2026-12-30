from submission.src.authored import (
    authored_spans,
    clean_authored,
    evidence_span,
    intersects_not_authored,
)
from submission.src.pipeline import tone_heuristic
from submission.src.source_text import (
    not_authored_spans as boundary_not_authored_spans,
    text_part as boundary_text_part,
)
from tools.authored_region import (
    not_authored_spans as floor_not_authored_spans,
    text_part as floor_text_part,
)


def test_source_text_boundary_preserves_floor_helpers():
    raw = (
        b"Content-Type: text/plain; charset=utf-8\r\n\r\n"
        b"Current reply.\r\n\r\n-- \r\nSender Name\r\n"
    )
    text = "Current reply.\n\n-----Original Message-----\nOlder text.\n"

    assert boundary_text_part(raw) == floor_text_part(raw)
    assert boundary_not_authored_spans(text) == floor_not_authored_spans(text)


def test_calm_reply_excludes_furious_angle_quote():
    text = (
        "Thanks. I will review this tomorrow.\n\n"
        "> This is completely unacceptable!\n"
        "> I want an answer immediately!\n"
    )
    spans = authored_spans(text)
    authored = clean_authored(text, spans)

    assert "Thanks. I will review this tomorrow." in authored
    assert "completely unacceptable" not in authored
    reply_tone, _ = tone_heuristic(authored)
    contaminated_tone, _ = tone_heuristic(text)
    assert reply_tone["urgency"] < contaminated_tone["urgency"]


def test_bottom_posting_keeps_reply_below_angle_quote():
    text = (
        "> Could you send the signed copy today?\n"
        "> This is urgent.\n\n"
        "I have attached the signed copy. No further action is needed.\n"
    )
    authored = clean_authored(text, authored_spans(text))

    assert "Could you send" not in authored
    assert "I have attached the signed copy." in authored


def test_original_message_boundary_is_excluded():
    text = (
        "I will review and revert.\n\n"
        "-----Original Message-----\n"
        "This older message is furious and urgent.\n"
    )
    authored = clean_authored(text, authored_spans(text))
    assert authored == "I will review and revert."


def test_localized_original_message_boundaries_are_excluded():
    for marker in (
        "-----Oorspronkelijk bericht-----",
        "-----Message d'origine-----",
    ):
        text = f"Current reply.\n\n{marker}\nOlder content.\n"
        authored = clean_authored(text, authored_spans(text))
        assert authored == "Current reply."


def test_rfc_signature_separator_is_excluded():
    text = "Please review clause 4.\n\n-- \nAlice Stone\nPartner\n"
    authored = clean_authored(text, authored_spans(text))
    assert authored == "Please review clause 4."


def test_unseparated_signature_after_signoff_is_excluded():
    text = "I have approved the draft.\n\nKind regards,\nAlice Stone\nPartner\n"
    authored = clean_authored(text, authored_spans(text))
    assert authored == "I have approved the draft."


def test_mobile_signoff_is_excluded():
    text = "Approved from my side.\n\nSent from my iPhone :)\n"
    authored = clean_authored(text, authored_spans(text))
    assert authored == "Approved from my side."


def test_disclaimer_is_excluded_without_ruler():
    text = (
        "Please send the final version.\n\n"
        "This e-mail and any attachment are confidential. Delete it if it reached you by mistake.\n"
    )
    authored = clean_authored(text, authored_spans(text))
    assert authored == "Please send the final version."


def test_evidence_quote_is_exact_source_substring_and_clean():
    text = (
        "Please confirm by Friday.\n\n"
        "-- \nJordan Lee\nManaging Partner\n"
    )
    spans = authored_spans(text)
    ev = evidence_span(text, spans)
    assert ev is not None
    start, end, quote = ev
    assert quote == text[start:end]
    assert not intersects_not_authored(text, start, end)
