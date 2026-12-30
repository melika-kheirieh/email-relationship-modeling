from submission.src.authored import (
    authored_spans,
    clean_authored,
    confidence_rank,
    intersects_not_authored,
    prediction_cues,
    select_prediction_evidence,
)
from submission.src.tone import (
    score_acts,
    score_directness,
    score_urgency,
    score_warmth,
)
from tools.authored_region import text_part


def _model_selection(text: str):
    spans = authored_spans(text)
    authored = clean_authored(text, spans)
    tone = {
        "urgency": score_urgency(authored),
        "warmth": score_warmth(authored),
        "directness": score_directness(authored),
    }
    acts = score_acts(authored)
    ev = select_prediction_evidence(
        text,
        spans,
        tone,
        acts,
        score_urgency=score_urgency,
        score_warmth=score_warmth,
        score_directness=score_directness,
        score_acts=score_acts,
    )
    return ev, tone, acts


def _confidence(text: str):
    spans = authored_spans(text)
    authored = clean_authored(text, spans)
    tone = {
        "urgency": score_urgency(authored),
        "warmth": score_warmth(authored),
        "directness": score_directness(authored),
    }
    acts = score_acts(authored)
    evidence = select_prediction_evidence(
        text,
        spans,
        tone,
        acts,
        score_urgency=score_urgency,
        score_warmth=score_warmth,
        score_directness=score_directness,
        score_acts=score_acts,
    )
    assert evidence is not None
    return confidence_rank(
        text,
        spans,
        tone,
        acts,
        evidence,
        score_urgency=score_urgency,
        score_warmth=score_warmth,
        score_directness=score_directness,
        score_acts=score_acts,
    )


def test_confidence_rank_orders_explicit_cues_above_routine_fallback():
    explicit = _confidence("Please send the signed copy within two hours.")
    routine = _confidence("The signed copy is attached for routine reference.")

    assert explicit > routine


def test_confidence_rank_orders_cue_backed_evidence_above_neutral_fallback():
    cue_backed = _confidence("Please review the attached schedule carefully.")
    fallback = _confidence("The attached schedule contains the current figures.")

    assert cue_backed > fallback


def test_sparse_scorable_cue_does_not_receive_highest_confidence_rank():
    assert _confidence("ASAP!") < 0.72


def test_quoted_content_does_not_increase_confidence_rank():
    authored = "Please review the attached schedule carefully."
    with_quote = (
        authored
        + "\n\n> This is unacceptable. This is my third request. Reply now!"
    )

    assert _confidence(with_quote) == _confidence(authored)


def test_equivalent_multilingual_explicit_cues_share_confidence_rank():
    ranks = {
        _confidence("Please send the signed copy within two hours."),
        _confidence("Veuillez envoyer la copie signée dans deux heures."),
        _confidence("Stuur de ondertekende kopie binnen twee uur."),
    }

    assert ranks == {0.72}


def test_confidence_rank_is_deterministic():
    text = "Please send the signed copy within two hours."

    assert _confidence(text) == _confidence(text)


def test_prefers_sentence_that_explains_request_and_urgency():
    text = "Thanks for the update. Please send the signed copy within two hours."
    ev, tone, acts = _model_selection(text)
    assert tone["urgency"] == 5
    assert "REQUEST" in acts
    assert ev is not None
    start, end, quote = ev
    assert quote == "Please send the signed copy within two hours."
    assert quote == text[start:end]


def test_no_rush_precedence_selects_relief_not_conflicting_deadline():
    text = "No rush. Actually, please send this within two hours."
    ev, tone, acts = _model_selection(text)
    assert tone["urgency"] == 1
    assert "REQUEST" in acts
    assert ev is not None
    start, end, quote = ev
    assert quote == "No rush."
    assert quote == text[start:end]


def test_quote_with_strong_cues_cannot_be_selected():
    text = (
        "Thanks. I will review this tomorrow.\n\n"
        "> This is completely unacceptable!\n"
        "> I want an answer immediately!\n"
    )
    ev, _, _ = _model_selection(text)
    assert ev is not None
    start, end, quote = ev
    assert "unacceptable" not in quote.lower()
    assert "immediately" not in quote.lower()
    assert quote == text[start:end]
    assert not intersects_not_authored(text, start, end)


def test_signature_cue_is_excluded():
    text = (
        "The draft is attached for reference.\n\n"
        "-- \n"
        "Please Reply Immediately\n"
    )
    ev, _, _ = _model_selection(text)
    assert ev is not None
    start, end, quote = ev
    assert quote == "The draft is attached for reference."
    assert quote == text[start:end]
    assert not intersects_not_authored(text, start, end)


def test_apology_act_gets_prediction_specific_evidence():
    text = "Thanks for your patience. I apologise. That was our error."
    ev, _, acts = _model_selection(text)
    assert "APOLOGY" in acts
    assert ev is not None
    _, _, quote = ev
    assert quote in {"I apologise.", "That was our error."}


def test_fyi_act_gets_prediction_specific_evidence():
    text = "Hello Alice. FYI, the deployment completed successfully."
    ev, _, acts = _model_selection(text)
    assert "FYI" in acts
    assert ev is not None
    _, _, quote = ev
    assert quote == "FYI, the deployment completed successfully."


def test_explicit_act_outranks_incidental_warmth_when_not_conflicting():
    text = "Thank you so much. FYI, the deployment completed successfully."
    ev, _, acts = _model_selection(text)
    assert "FYI" in acts
    assert ev is not None
    _, _, quote = ev
    assert quote == "FYI, the deployment completed successfully."


def test_neutral_fallback_skips_greeting_when_substantive_sentence_exists():
    text = "Hello Alice,\n\nThe latest draft is attached for reference."
    ev, _, acts = _model_selection(text)
    assert acts == []
    assert ev is not None
    _, _, quote = ev
    assert quote == "The latest draft is attached for reference."


def test_source_candidates_never_bridge_non_authored_gap():
    text = (
        "First authored sentence.\n"
        "> Please reply immediately.\n"
        "Second authored sentence.\n"
    )
    spans = authored_spans(text)
    authored = clean_authored(text, spans)
    tone = {
        "urgency": score_urgency(authored),
        "warmth": score_warmth(authored),
        "directness": score_directness(authored),
    }
    cues = prediction_cues(
        text,
        spans,
        tone,
        score_acts(authored),
        score_urgency=score_urgency,
        score_warmth=score_warmth,
        score_directness=score_directness,
        score_acts=score_acts,
    )
    quoted_at = text.index(">")
    assert all(not (cue.start < quoted_at < cue.end) for cue in cues)


def test_html_part_keeps_source_exact_prediction_evidence():
    raw = (
        b"MIME-Version: 1.0\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n\r\n"
        b"<p>Thanks for the update.</p>"
        b"<p>Please send the signed copy within two hours.</p>"
    )
    ref, body = text_part(raw)
    assert ref == "text/html"
    ev, tone, acts = _model_selection(body)
    assert tone["urgency"] == 5
    assert "REQUEST" in acts
    assert ev is not None
    start, end, quote = ev
    assert "within two hours" in quote.lower()
    assert quote == body[start:end]


def test_non_utf8_part_keeps_exact_fyi_evidence():
    body = "Merci. Pour information, le dossier est fermé."
    raw = (
        b"MIME-Version: 1.0\r\n"
        b"Content-Type: text/plain; charset=iso-8859-1\r\n"
        b"Content-Transfer-Encoding: 8bit\r\n\r\n"
        + body.encode("iso-8859-1")
    )
    ref, decoded = text_part(raw)
    assert ref == "text/plain"
    ev, _, acts = _model_selection(decoded)
    assert "FYI" in acts
    assert ev is not None
    start, end, quote = ev
    assert "Pour information" in quote
    assert quote == decoded[start:end]


def test_conventional_signoff_never_becomes_prediction_evidence():
    text = (
        "Dear Tomas,\n\n"
        "Signed off. You can hang the poster up.\n\n"
        "The blue version it is.\n\n"
        "All the best,"
    )
    ev, _, _ = _model_selection(text)
    assert ev is not None
    start, end, quote = ev
    assert quote == "You can hang the poster up."
    assert quote == text[start:end]
    assert quote.lower() != "all the best,"


def test_late_authored_urgent_cue_is_selected_over_early_neutral_sentence():
    text = (
        "Sharing a routine status note for context.\n"
        "The attachment has the details.\n"
        "Please send the signed copy within two hours."
    )
    ev, tone, acts = _model_selection(text)
    assert tone["urgency"] == 5
    assert "REQUEST" in acts
    assert ev is not None
    start, end, quote = ev
    assert quote == "Please send the signed copy within two hours."
    assert quote == text[start:end]


def test_structurally_valid_but_semantically_irrelevant_sentence_is_not_selected():
    text = (
        "This sentence is intentionally unrelated.\n"
        "No rush.\n"
        "Please send the signed copy within two hours."
    )
    ev, tone, acts = _model_selection(text)
    assert tone["urgency"] == 1
    assert "REQUEST" in acts
    assert ev is not None
    start, end, quote = ev
    assert quote == "No rush."
    assert quote == text[start:end]


def test_abbreviated_signoff_is_not_neutral_fallback():
    text = "Beste Tomas,\n\nDe laatste versie zit in de bijlage.\n\nMvg,"
    ev, _, _ = _model_selection(text)
    assert ev is not None
    start, end, quote = ev
    assert quote == "De laatste versie zit in de bijlage."
    assert quote == text[start:end]
