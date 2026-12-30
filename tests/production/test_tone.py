from submission.src.tone import (
    score_acts,
    score_deference,
    score_directness,
    score_formality,
    score_urgency,
    score_warmth,
)


def test_formality_characterization_anchors():
    assert score_formality("Dear counsel, pursuant to section 4 hereby.") == 5
    assert score_formality("Hi, thanks!") == 1
    assert score_formality("I'm ready.") == 1


def test_deference_characterization_anchors():
    assert score_deference("I may have misread this; with your permission.") == 5
    assert score_deference("Could you send it?") == 4
    assert score_deference("I need you to send it.") == 1


def test_directness_rubric_anchors():
    assert score_directness(
        "There is one loose end: the ladder is still outside. "
        "Tidy-up can wait."
    ) == 1
    assert score_directness(
        "I was wondering whether the hall could be aired "
        "when you have a moment."
    ) == 2
    assert score_directness("Could you send the signed copy?") == 3
    assert score_directness("We do not accept the second quotation.") == 4
    assert score_directness("Send me the signed version.") == 5


def test_question_is_not_automatically_indirect():
    assert score_directness("Is the figure final?") == 3


def test_token_boundary_prevents_dutch_substring_false_command():
    assert score_directness("Je kan de folder versturen als dat past.") != 5


def test_warmth_rubric_anchors():
    assert score_warmth("The revised schedule is attached.") == 2
    assert score_warmth("Thanks. The revised schedule is attached.") == 3
    assert score_warmth(
        "Thank you for watering the plants yesterday."
    ) == 4
    assert score_warmth(
        "Congratulations on the promotion — drinks after the match?"
    ) == 5


def test_third_party_criticism_is_not_automatically_cold():
    assert score_warmth(
        "Their contractor made a mess of the schedule. Best regards."
    ) == 3


def test_urgency_negation_precedes_urgency_word():
    assert score_urgency(
        "Geen enkele urgentie, na de vakantie kan ook."
    ) == 1


def test_urgency_no_rush_and_short_clock():
    assert score_urgency("Take your time with the poster.") == 1
    assert score_urgency("I need the poster in the next couple of hours.") == 5


def test_acts_do_not_use_fyi_as_default():
    assert score_acts("The revised schedule is attached.") == []


def test_explicit_fyi_and_request_can_coexist():
    acts = score_acts(
        "For your information, the access code changes tomorrow. "
        "Could you confirm receipt?"
    )
    assert "FYI" in acts
    assert "REQUEST" in acts


def test_social_question_is_not_a_business_request():
    acts = score_acts("Congratulations! Drinks after the match?")
    assert acts == ["SOCIAL"]


def test_third_chase_is_escalation():
    acts = score_acts(
        "Here is my third request about the poster. Please confirm today."
    )
    assert "ESCALATION" in acts
    assert "REQUEST" in acts


def test_substantive_apology_but_not_courtesy_softener():
    assert "APOLOGY" in score_acts(
        "I apologise. We printed the poster upside down "
        "and that was our error."
    )
    assert "APOLOGY" not in score_acts(
        "Apologies for coming back about the poster. Could you review it?"
    )


def test_multilingual_approval_and_social():
    assert "APPROVAL" in score_acts("Akkoord van mijn kant; de folder kan naar de drukker.")
    assert "SOCIAL" in score_acts("Gefeliciteerd met je nieuwe fiets.")

def test_urgency_routine_exchange_defaults_to_three():
    assert score_urgency("The revised schedule is attached.") == 3
    assert score_urgency("Approved. Go ahead and print the poster.") == 3


def test_multilingual_modal_requests_are_consistent_without_question_marks():
    equivalents = (
        "Could you forward the revised annex",
        "Peux-tu transmettre l'annexe révisée",
        "Kun je de herziene bijlage doorsturen",
    )

    for text in equivalents:
        assert "REQUEST" in score_acts(text)


def test_multilingual_polite_requests_do_not_depend_on_known_verbs():
    equivalents = (
        "Please archive the correspondence",
        "S'il vous plaît, archivez la correspondance",
        "Archiveer de correspondentie alstublieft",
    )

    for text in equivalents:
        assert "REQUEST" in score_acts(text)


def test_unrelated_later_please_does_not_soften_bare_imperative():
    assert score_directness(
        "Fix the ledger now. Please note that the attachment follows separately."
    ) == 5


def test_multilingual_embedded_requests_are_consistent():
    equivalents = (
        "I was wondering whether you could share the calculation",
        "Je me demandais si vous pourriez partager le calcul",
        "Ik vroeg me af of u de berekening kunt delen",
    )

    for text in equivalents:
        assert "REQUEST" in score_acts(text)


def test_multilingual_tomorrow_deadline_is_stronger_than_routine_exchange():
    routine = (
        "Please send the summary.",
        "Merci d'envoyer le résumé.",
        "Stuur de samenvatting.",
    )
    tomorrow = (
        "Please send the summary tomorrow.",
        "Merci d'envoyer le résumé demain.",
        "Stuur de samenvatting morgen.",
    )

    for routine_text, deadline_text in zip(routine, tomorrow):
        assert score_urgency(routine_text) == 3
        assert score_urgency(deadline_text) == 4


def test_multilingual_same_day_and_short_clock_are_high_urgency():
    same_day = (
        "Please return the signed page tonight.",
        "Veuillez renvoyer la page signée ce soir.",
        "Bezorg de ondertekende pagina vanavond.",
    )
    short_clock = (
        "Please respond within 2 hours.",
        "Merci de répondre d'ici 2 heures.",
        "Graag binnen 2 uur antwoorden.",
    )
    spelled_short_clock = (
        "Please respond within one hour.",
        "Merci de répondre d'ici une heure.",
        "Graag binnen een uur antwoorden.",
    )

    for text in same_day + short_clock + spelled_short_clock:
        assert score_urgency(text) == 5


def test_multilingual_no_rush_overrides_near_term_words():
    examples = (
        "No rush; tomorrow is perfectly fine.",
        "Aucune urgence ; demain me convient parfaitement.",
        "Geen haast; morgen is helemaal prima.",
    )

    for text in examples:
        assert score_urgency(text) == 1


def test_dutch_discourse_now_is_not_automatically_urgent():
    assert score_urgency(
        "Nu heb ik de aangepaste factuur ontvangen. Kunnen jullie die nakijken?"
    ) == 3


def test_explicit_recipient_complaints_are_consistent_across_languages():
    examples = (
        "Your handling of this file is unacceptable.",
        "Votre gestion de ce dossier est inadmissible.",
        "Uw behandeling van dit dossier is onaanvaardbaar.",
    )

    for text in examples:
        assert score_warmth(text) == 1
        assert "COMPLAINT" in score_acts(text)


def test_repeated_recipient_contact_is_cold_escalation_across_languages():
    examples = (
        "This is the fourth time I have contacted you about the missing refund.",
        "C'est la quatrième fois que je vous contacte au sujet du remboursement.",
        "Dit is de vierde keer dat ik u contacteer over de ontbrekende terugbetaling.",
    )

    for text in examples:
        assert score_warmth(text) == 1
        assert "ESCALATION" in score_acts(text)
        assert score_urgency(text) == 5


def test_multilingual_third_party_criticism_does_not_lower_recipient_warmth():
    examples = (
        "Their supplier called the process unacceptable. Kind regards.",
        "Leur fournisseur juge la procédure inadmissible. Cordialement.",
        "Hun leverancier noemt de procedure onaanvaardbaar. Met vriendelijke groet.",
    )

    for text in examples:
        assert score_warmth(text) == 3


def test_french_ceremonial_closing_is_not_a_request():
    assert score_acts(
        "Veuillez agréer, Madame, l'expression de mes salutations distinguées."
    ) == []


def test_generic_help_statement_is_not_a_request_or_bare_imperative():
    text = "Help remains available through the support portal."

    assert "REQUEST" not in score_acts(text)
    assert score_directness(text) != 5


def test_recipient_directed_help_requests_are_preserved():
    examples = (
        "Help me reconcile these totals.",
        "Help us close this issue today.",
        "Kun je ons helpen met deze afrekening?",
        "Aidez-nous à contrôler ces chiffres.",
    )

    for text in examples:
        assert "REQUEST" in score_acts(text)


def test_repeated_third_party_contact_is_not_recipient_escalation_or_coldness():
    examples = (
        "This is the fifth time the carrier has contacted us about the credit.",
        "C'est la cinquième fois que le transporteur nous contacte au sujet de l'avoir.",
        "Dit is de vijfde keer dat de vervoerder ons contacteert over het tegoed.",
    )

    for text in examples:
        assert "ESCALATION" not in score_acts(text)
        assert score_warmth(text) != 1
        assert score_urgency(text) == 3


def test_repeated_sender_to_recipient_contact_remains_escalation_and_cold():
    examples = (
        "This is the fifth time we have contacted you about the credit.",
        "C'est la cinquième fois que nous vous contactons au sujet de l'avoir.",
        "Dit is de vijfde keer dat wij u contacteren over het tegoed.",
    )

    for text in examples:
        assert "ESCALATION" in score_acts(text)
        assert score_warmth(text) == 1
        assert score_urgency(text) == 5


def test_no_rush_overrides_repeated_recipient_chase_urgency():
    assert score_urgency(
        "Here is my third request about the poster, but genuinely no rush."
    ) == 1


def test_third_party_complaint_subject_does_not_make_recipient_cold():
    examples = (
        "The carrier's conduct is unacceptable. Best regards.",
        "Le transporteur juge cette conduite inadmissible. Bien cordialement.",
        "De vervoerder noemt deze aanpak onaanvaardbaar. Vriendelijke groeten.",
    )

    for text in examples:
        assert score_warmth(text) == 3


def test_clear_recipient_complaint_wins_over_third_party_possessive():
    assert score_warmth(
        "Your handling of their reimbursement request is unacceptable."
    ) == 1


def test_immediate_as_an_adjective_is_not_time_pressure():
    examples = (
        "Please call my immediate manager.",
        "Veuillez appeler mon responsable immédiat.",
    )

    for text in examples:
        assert score_urgency(text) != 5


def test_social_same_day_phrases_are_not_high_urgency():
    examples = (
        "Coffee tonight?",
        "Un dîner ce soir ?",
        "Samen iets drinken vanavond?",
    )

    for text in examples:
        assert score_urgency(text) != 5


def test_social_tomorrow_phrases_are_not_elevated_urgency():
    examples = (
        "Shall we meet tomorrow for breakfast?",
        "On déjeune ensemble demain ?",
        "Zullen we morgen samen lunchen?",
    )

    for text in examples:
        assert score_urgency(text) == 3


def test_action_bound_temporal_phrases_remain_urgent_across_languages():
    same_day = (
        "Please upload the signed form tonight.",
        "Veuillez transmettre le formulaire signé ce soir.",
        "Bezorg het getekende formulier vanavond.",
    )
    next_day = (
        "Please upload the signed form tomorrow.",
        "Merci d'envoyer le formulaire signé demain.",
        "Stuur het getekende formulier morgen.",
    )

    for text in same_day:
        assert score_urgency(text) == 5
    for text in next_day:
        assert score_urgency(text) == 4


def test_short_clock_and_no_rush_precedence_survive_temporal_refinement():
    short_clock = (
        "Please reply within three hours.",
        "Merci de répondre d'ici trois heures.",
        "Graag binnen drie uur antwoorden.",
    )
    no_rush = (
        "No hurry; sending it tonight is optional.",
        "Aucune urgence ; vous pouvez l'envoyer ce soir.",
        "Geen haast; u mag het vanavond sturen.",
    )

    for text in short_clock:
        assert score_urgency(text) == 5
    for text in no_rush:
        assert score_urgency(text) == 1


def test_mandatory_same_day_deadlines_remain_high_urgency():
    examples = (
        "The filing must go out tonight.",
        "Le dépôt doit partir ce soir.",
        "De indiening moet vanavond verstuurd zijn.",
    )

    for text in examples:
        assert score_urgency(text) == 5
