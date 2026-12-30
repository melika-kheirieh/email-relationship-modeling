from __future__ import annotations

import re


def _legacy_contains_any(text: str, phrases) -> bool:
    """Substring matcher for live formality/deference scoring.

    Formality and deference keep this original pipeline rule; other axes use
    token-boundary phrase matching.
    """
    return any(phrase in text for phrase in phrases)


def _legacy_clamp(value, lo=1, hi=5):
    """Ordinal clamp used by live formality/deference scoring."""
    return max(lo, min(hi, int(round(value))))


def score_formality(text: str) -> int:
    """Score formality using the existing pipeline rubric verbatim."""
    t = text.lower()
    wc = len(re.findall(r"[A-Za-zÀ-ÿ']+", text.lower()))
    formal = (
        "dear mr", "dear ms", "dear mrs", "dear counsel", "dear sir", "dear madam",
        "kind regards", "yours sincerely", "yours faithfully", "pursuant to", "hereby",
        "geachte", "met vriendelijke groet", "hoogachtend",
        "maître", "cher maître", "chère maître", "je vous prie d'agréer", "veuillez agréer",
    )
    informal = ("hi ", "hey ", "cheers", "thanks!", "thx", ":)", ";)", "salut ", "hoi ", "hey,")
    formality = 3
    if _legacy_contains_any(t, formal): formality += 1
    if _legacy_contains_any(t, ("pursuant", "statutory", "article ", "section ", "court", "tribunal", "wetboek")): formality += 1
    if _legacy_contains_any(t, informal): formality -= 1
    if re.search(r"\b(i'm|i'll|we're|don't|can't|won't|you're)\b", t): formality -= 1
    if wc < 8 and not _legacy_contains_any(t, formal): formality -= 1
    return _legacy_clamp(formality)


def score_deference(text: str) -> int:
    """Score deference using the existing pipeline rubric verbatim."""
    t = text.lower()
    hedges = (
        "i was wondering", "would you mind", "might possibly", "if you could", "when you have a moment",
        "perhaps", "maybe", "possibly", "zou u", "misschien", "pourriez-vous", "serait-il possible",
    )
    defer_hi = (
        "i may well have", "i may have misread", "would you be happy for me", "happy for me to",
        "defer to your", "follow your judgement", "your guidance", "with your permission",
        "ik volg uw oordeel", "uw oordeel", "avec votre accord", "je m'en remets à votre",
    )
    defer_low = (
        "you are doing", "you need to", "this is not what i asked", "i need you to", "make sure you",
        "jij doet", "u moet", "vous devez", "je vous demande de",
    )
    deference = 3
    if _legacy_contains_any(t, defer_hi): deference += 2
    elif _legacy_contains_any(t, ("would you", "could you", "your view", "your thoughts", "would you prefer", "kunt u", "pourriez-vous")): deference += 1
    if _legacy_contains_any(t, defer_low): deference -= 2
    if _legacy_contains_any(t, ("apologies", "apologise", "apologize", "sorry", "mes excuses", "désolé", "excuses")) and _legacy_contains_any(t, hedges + defer_hi):
        deference += 1
    return _legacy_clamp(deference)


def _phrase_present(text: str, phrase: str) -> bool:
    """Match a lexical phrase at token boundaries, not as a substring."""
    pattern = re.escape(phrase.lower()).replace(r"\ ", r"\s+")
    return re.search(
        r"(?<!\w)" + pattern + r"(?!\w)",
        text.lower(),
        re.UNICODE,
    ) is not None


def _contains_any_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    return any(_phrase_present(text, phrase) for phrase in phrases)


_REQUEST_SURFACE_PHRASES = (
    # English
    "could you",
    "would you",
    "can you",
    "would you rather",
    "would there be any chance",
    "i was wondering whether",
    "please",
    "if you could",
    "i need it",
    "i need this",
    "i need you to",
    # Dutch
    "kan je",
    "kun je",
    "kunt u",
    "kan u",
    "kunnen jullie",
    "zou je",
    "zou u",
    "zouden jullie",
    "graag",
    "alstublieft",
    "alsjeblieft",
    "ik heb dit",
    "waar blijft",
    "ik vroeg me af of",
    "ik vraag me af of",
    # French
    "pourriez-vous",
    "pourrais-tu",
    "pouvez-vous",
    "peux-tu",
    "s'il vous plaît",
    "s’il vous plaît",
    "svp",
    "merci de",
    "je me demandais si",
    "j'aimerais savoir si",
    "j’aimerais savoir si",
    "nous vous saurions gré",
    "nous vous prions de bien vouloir",
)

_REQUEST_BARE_ACTION_PATTERN = (
    r"(?:send|confirm|provide|review|call|return|fix|check|resend|"
    r"forward|archive|reply|respond|"
    r"stuur|bezorg|bevestig|controleer|archiveer|antwoord|"
    r"help\s+(?:me|us)|los|"
    r"corrigeer|betaal|"
    r"envoyez|confirmez|transmettez|régularisez|archivez|répondez|"
    r"aidez|remboursez|vérifiez|corrigez|renvoyez|partagez)"
)

_REQUEST_FRENCH_INFINITIVE_PATTERN = (
    r"(?:envoyer|confirmer|transmettre|régulariser|archiver|répondre|"
    r"aider|rembourser|vérifier|corriger|renvoyer|partager)"
)

_REQUEST_IMPERATIVE_RE = re.compile(
    r"(?im)(?:^|[.!?]\s+)\s*(?:"
    r"(?P<soft>please\s+|graag\s+|merci\s+(?:de\s+|d['’])|veuillez\s+|"
    r"s['’]il\s+vous\s+plaît[,\s]+|alstublieft\s+|alsjeblieft\s+)"
    r"(?:" + _REQUEST_BARE_ACTION_PATTERN + r"|"
    + _REQUEST_FRENCH_INFINITIVE_PATTERN + r")|"
    r"(?P<bare>" + _REQUEST_BARE_ACTION_PATTERN + r"))\b"
)

_STRONG_COMPLAINT_PHRASES = (
    "unacceptable",
    "not acceptable",
    "onaanvaardbaar",
    "niet aanvaardbaar",
    "inacceptable",
    "inadmissible",
    "scandaleux",
    "scandaleuse",
)

_ACT_COMPLAINT_PHRASES = _STRONG_COMPLAINT_PHRASES + (
    "formal complaint",
    "complaint",
    "i am dissatisfied",
    "we are dissatisfied",
    "disappointed",
    "poor service",
    "ontevreden",
    "mécontent",
    "mécontente",
)


def _request_imperative(text: str) -> re.Match[str] | None:
    return _REQUEST_IMPERATIVE_RE.search(text)


def _has_request_surface(text: str) -> bool:
    return (
        _contains_any_phrase(text, _REQUEST_SURFACE_PHRASES)
        or _request_imperative(text) is not None
    )


def _has_strong_complaint(text: str) -> bool:
    lowered = text.lower()
    for phrase in _STRONG_COMPLAINT_PHRASES:
        pattern = re.escape(phrase).replace(r"\ ", r"\s+")
        for match in re.finditer(
            r"(?<!\w)" + pattern + r"(?!\w)",
            lowered,
            re.UNICODE,
        ):
            clause_start = max(
                lowered.rfind(".", 0, match.start()),
                lowered.rfind("!", 0, match.start()),
                lowered.rfind("?", 0, match.start()),
            ) + 1
            clause = lowered[clause_start:match.end()]
            recipient_directed = re.search(
                r"(?i)\b(your|you|votre|vos|vous|uw|u)\b",
                clause,
            )
            third_party_subject = (
                re.search(
                    r"(?i)\b(their|his|her|leur|leurs|son|sa|ses|"
                    r"hun|zijn|haar)\b",
                    clause,
                )
                or re.search(
                    r"(?i)\b(?:the\s+)?[\w'-]+(?:'s|’s)\b",
                    clause,
                )
                or re.search(
                    r"(?i)\b(?:le|la|les|un|une)\s+[\w'-]+\b.{0,60}"
                    r"\b(?:juge|considère|qualifie)\b",
                    clause,
                    re.DOTALL,
                )
                or re.search(
                    r"(?i)\b(?:de|het|een)\s+[\w'-]+\b.{0,60}"
                    r"\b(?:noemt|vindt|beschouwt)\b",
                    clause,
                    re.DOTALL,
                )
            )
            if recipient_directed or not third_party_subject:
                return True
    return False


def _has_act_complaint(text: str) -> bool:
    return _contains_any_phrase(text, _ACT_COMPLAINT_PHRASES)


def _has_repeated_recipient_chase(text: str) -> bool:
    patterns = (
        r"\b(?:third|three|fourth|fifth|[3-9](?:rd|th))\b.{0,90}"
        r"\b(?:i|we)\s+(?:have\s+)?contact(?:ed|ing)?\s+you\b",
        r"\b(?:my|our)\s+(?:third|fourth|fifth|[3-9](?:rd|th))\s+"
        r"(?:message|email|request|reminder|chase)\b",
        r"\b(?:troisième|trois|quatrième|cinquième|[3-9]e)\b.{0,90}"
        r"\b(?:je|nous)\s+vous\s+contact(?:e|ons|ais|ions|é|és)\b",
        r"\b(?:mon|ma|mes|notre|nos)\s+"
        r"(?:troisième|quatrième|cinquième|[3-9]e)\s+"
        r"(?:message|courriel|demande|rappel|relance)\b",
        r"\b(?:derde|drie|vierde|vijfde|[3-9]e)\b.{0,90}"
        r"\b(?:ik|wij|we)\s+(?:hebben?\s+)?(?:u|je|jou|jullie)\s+"
        r"contact(?:eer|eerde|eren|eerd)\b",
        r"\b(?:mijn|ons|onze)\s+(?:derde|vierde|vijfde|[3-9]e)\s+"
        r"(?:bericht|mail|verzoek|herinnering)\b",
    )
    return any(
        re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        for pattern in patterns
    )


def _has_short_clock(text: str) -> bool:
    return re.search(
        r"(?i)\b(?:"
        r"(?:within|in)\s+(?:\d+|one|two|three)\s+(?:minutes?|hours?)|"
        r"(?:d['’]ici|dans)\s+(?:\d+|un|une|deux|trois)\s+"
        r"(?:minutes?|heures?)|"
        r"binnen\s+(?:\d+|een|twee|drie)\s+(?:minuten?|uur)"
        r")\b",
        text,
    ) is not None


def _has_immediate_action(text: str) -> bool:
    return (
        _request_imperative(text) is not None
        and _contains_any_phrase(text, ("now", "maintenant", "nu"))
    )


def _has_temporal_action_pressure(
    text: str,
    temporal_phrases: tuple[str, ...],
) -> bool:
    """Require an authored action or deadline around an ambiguous time cue."""
    if not _contains_any_phrase(text, temporal_phrases):
        return False

    explicit_deadline = re.search(
        r"(?i)\b(?:by|before|due|deadline|expires?|expire|expirera|"
        r"avant|d['’]ici|échéance|tegen|uiterlijk|verloopt?)\b.{0,35}"
        r"\b(?:today|tonight|tomorrow|"
        r"aujourd'hui|ce\s+soir|demain|vandaag|vanavond|morgen)\b",
        text,
        re.DOTALL,
    )
    mandatory_deadline = re.search(
        r"(?i)\b(?:must|has\s+to|doit|moet)\b.{0,60}"
        r"\b(?:today|tonight|tomorrow|aujourd'hui|ce\s+soir|demain|"
        r"vandaag|vanavond|morgen)\b",
        text,
        re.DOTALL,
    )
    french_modal_question = re.search(
        r"(?i)\bvous\s+pouvez\b[^?]{0,100}\?",
        text,
        re.DOTALL,
    )
    return bool(
        _has_request_surface(text)
        or explicit_deadline
        or mandatory_deadline
        or french_modal_question
    )


def _has_immediate_time_pressure(text: str) -> bool:
    adverb = _contains_any_phrase(
        text,
        ("immediately", "immédiatement", "onmiddellijk", "meteen"),
    )
    temporal_noun_phrase = re.search(
        r"(?i)\b(?:immediate\s+(?:action|attention|response|reply|payment|"
        r"refund|resolution)|(?:action|réponse|attention|intervention|"
        r"paiement|remboursement)\s+"
        r"immédiat(?:e|es|s)?|(?:onmiddellijke|directe)\s+"
        r"(?:actie|aandacht|reactie|betaling|terugbetaling))\b",
        text,
    )
    explicit_demand = re.search(
        r"(?i)\b(?:(?:i|we)\s+(?:want|need|require)|"
        r"(?:j['’]ai|nous\s+avons)\s+besoin|"
        r"(?:je|nous)\s+(?:veux|voulons|exige|exigeons)|"
        r"(?:ik\s+heb|wij\s+hebben|we\s+hebben)\s+.{0,20}\bnodig|"
        r"(?:ik|wij|we)\s+(?:wil|willen|eis|eisen))\b.{0,60}"
        r"\b(?:immediately|immédiatement|onmiddellijk|meteen)\b",
        text,
        re.DOTALL,
    )
    return bool(
        temporal_noun_phrase
        or explicit_demand
        or (adverb and _has_request_surface(text))
    )


def score_directness(text: str) -> int:
    """Score directness from 1..5 using rubric-aligned multilingual cues."""
    lowered = text.lower()

    buried = (
        "would there be any chance of",
        "there is one loose end",
        "if you could pick that up at some point",
    )
    dutch_buried = re.search(
        r"\bzou\s+(?:je|u)\b.{0,50}\beventueel\b",
        lowered,
        re.DOTALL,
    )
    if _contains_any_phrase(text, buried) or dutch_buried:
        return 1

    heavy_hedges = (
        "i was wondering whether",
        "might possibly be able to",
        "when you have a moment",
        "ik vroeg me af of",
        "ik vraag me af of",
        "misschien eens",
        "als je even tijd hebt",
        "pourriez-vous",
        "je me demandais si",
        "j'aimerais savoir si",
        "j’aimerais savoir si",
        "serait-il possible",
    )
    light_hedges = (
        "perhaps",
        "maybe",
        "possibly",
        "misschien",
        "wellicht",
        "peut-être",
    )
    light_hedge_count = sum(
        _phrase_present(text, phrase) for phrase in light_hedges
    )
    if _contains_any_phrase(text, heavy_hedges) or light_hedge_count >= 2:
        return 2

    imperative_matches = list(_REQUEST_IMPERATIVE_RE.finditer(text))
    if imperative_matches:
        if any(match.group("soft") is None for match in imperative_matches):
            return 5
        return 3

    enumerated_demand = re.search(
        r"(?i)(?:^|[.!?]\s+)\s*"
        r"(three things|drie zaken|trois choses)\s*:",
        text,
    )
    if enumerated_demand:
        softeners = (
            "please",
            "graag",
            "merci de",
            "could you",
            "would you",
            "kan je",
            "kunt u",
            "pourriez-vous",
        )
        if not _contains_any_phrase(text, softeners):
            return 5
        return 3

    plain_position = (
        "we do not accept",
        "we don't accept",
        "we will not",
        "stands as drafted",
        "position is unchanged",
        "our position is unchanged",
        "i need",
        "we need",
        "not acceptable",
        "unacceptable",
        "ons standpunt blijft",
        "wij aanvaarden niet",
        "u moet",
        "notre position demeure",
        "nous n'acceptons pas",
        "n'accepte pas",
        "vous devez",
    )
    if _contains_any_phrase(text, plain_position):
        return 4

    if "?" in text:
        return 3

    softened_request = (
        "could you",
        "would you",
        "can you",
        "please",
        "if you could",
        "kan je",
        "kunt u",
        "zou je",
        "zou u",
        "graag",
        "merci de",
        "veuillez",
    )
    if _contains_any_phrase(text, softened_request) or _has_request_surface(text):
        return 3

    clear_statement = (
        "approved",
        "go ahead",
        "proceed",
        "fine by me",
        "happy with that version",
        "akkoord",
        "prima zo",
        "goedgekeurd",
        "j'approuve",
        "accord",
    )
    if _contains_any_phrase(text, clear_statement):
        return 4

    return 3


def score_warmth(text: str) -> int:
    """Score recipient-directed warmth from 1..5 using rubric-aligned cues."""

    cold = (
        "not what i asked",
        "again failed",
        "no substantive reply",
        "regret that you",
        "geen inhoudelijk antwoord",
        "aucune réponse sur le fond",
        "n'est guère défendable",
        "not defensible",
    )
    repeated_failure = re.search(
        r"(?i)\b(second|third|three times|tweede|derde|troisième|deuxième)\b"
        r".{0,90}\b(fail|wrong|reply|request|demande|verzoek|antwoord|fout)",
        text,
        re.DOTALL,
    )
    legal_threat = _contains_any_phrase(
        text,
        (
            "reserve the right",
            "reserves the right",
            "without further notice",
            "se réserve de saisir",
            "serons contraints d'agir",
            "zonder verdere kennisgeving",
        ),
    )
    if (
        _contains_any_phrase(text, cold)
        or _has_strong_complaint(text)
        or repeated_failure
        or _has_repeated_recipient_chase(text)
        or legal_threat
    ):
        return 1

    social = (
        "congratulations",
        "congrats",
        "happy birthday",
        "birthday",
        "félicitations",
        "bon anniversaire",
        "gefeliciteerd",
        "proficiat",
        "verjaardag",
        "drinks after",
        "coffee after",
        "lunch after",
        "dinner after",
        "join us for",
        "would love to see you",
    )
    personal_interest = (
        re.search(
            r"(?i)\bhope\b.{0,60}\b"
            r"(you|your|things|move|break|holiday|family)\b",
            text,
            re.DOTALL,
        )
        or re.search(r"(?i)\bik hoop dat\b", text)
        or re.search(r"(?i)\bj['’]espère que\b", text)
    )
    if _contains_any_phrase(text, social) or personal_interest:
        return 5

    appreciation = (
        "really appreciate",
        "much appreciated",
        "thank you so much",
        "thank you for",
        "thanks for",
        "many thanks for",
        "grateful for",
        "dank voor",
        "bedankt voor",
        "bedankt om",
        "heel erg bedankt",
        "hartelijk dank voor",
        "merci pour",
        "merci beaucoup pour",
        "je vous remercie pour",
    )
    impact = re.search(
        r"(?i)\b(made a real difference|changed our approach|saved us|helped us)\b",
        text,
    )
    praise = re.search(
        r"(?i)\b(your|jouw|uw|votre)\b.{0,50}"
        r"\b(excellent|helpful|clear|right|spot on|precies juist|"
        r"duidelijk|utile|clair)\b",
        text,
        re.DOTALL,
    )
    if _contains_any_phrase(text, appreciation) or impact or praise:
        return 4

    courtesy = (
        "thank you",
        "thanks",
        "many thanks",
        "appreciate",
        "merci",
        "dank",
        "bedankt",
        "hartelijk dank",
        "kind regards",
        "best regards",
        "regards",
        "all the best",
        "warm regards",
        "met vriendelijke groet",
        "vriendelijke groeten",
        "hartelijke groeten",
        "groetjes",
        "cordialement",
        "bien cordialement",
        "sincèrement",
    )
    if _contains_any_phrase(text, courtesy):
        return 3

    return 2


def score_urgency(text: str) -> int:
    """Score time pressure, keeping explicit no-rush cues ahead of urgency words."""

    no_rush = (
        "no rush",
        "no hurry",
        "take your time",
        "whenever you can",
        "whenever you get to it",
        "nothing turns on it",
        "geen haast",
        "neem gerust je tijd",
        "geen enkele urgentie",
        "pas d'urgence",
        "aucune urgence",
        "prenez votre temps",
    )
    if _contains_any_phrase(text, no_rush):
        return 1

    high = (
        "same day",
        "asap",
        "by close of business",
        "before the end of the day",
        "next couple of hours",
        "before 18:00",
        "before 18u",
        "cannot be extended",
        "vandaag nog",
        "dringend",
        "urgence",
        "n'est pas prorogeable",
    )
    if (
        _contains_any_phrase(text, high)
        or _has_repeated_recipient_chase(text)
        or _has_short_clock(text)
        or _has_immediate_action(text)
        or _has_immediate_time_pressure(text)
        or _has_temporal_action_pressure(
            text,
            (
                "today",
                "tonight",
                "vandaag",
                "vanavond",
                "aujourd'hui",
                "ce soir",
            ),
        )
    ):
        return 5

    dated_or_chase = (
        "by tomorrow",
        "deadline",
        "by friday",
        "by monday",
        "following up",
        "follow up",
        "reminder",
        "chasing",
        "tegen morgen",
        "rappel",
        "relance",
        "ten laatste",
        "au plus tard",
    )
    if (
        _contains_any_phrase(text, dated_or_chase)
        or _has_temporal_action_pressure(
            text,
            ("tomorrow", "demain", "morgen"),
        )
        or re.search(
            r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b",
            text.lower(),
        )
    ):
        return 4

    # Rubric default for a routine business exchange with no explicit
    # time-pressure or no-rush cue.
    return 3


def score_acts(text: str) -> list[str]:
    """Predict independent multi-label communicative acts.

    The rules are precision-first and intentionally avoid an FYI fallback.
    Absence of another act is not itself evidence of FYI.
    """
    acts: set[str] = set()

    social = (
        "congratulations",
        "congrats",
        "happy birthday",
        "birthday",
        "félicitations",
        "bon anniversaire",
        "gefeliciteerd",
        "proficiat",
        "verjaardag",
    )
    social_invitation = re.search(
        r"(?i)\b(drinks|coffee|lunch|dinner)\b.{0,40}"
        r"\b(after|together|join|invite)",
        text,
    )
    if _contains_any_phrase(text, social) or social_invitation:
        acts.add("SOCIAL")

    repeated_chase = _has_repeated_recipient_chase(text)
    threat_to_raise = _contains_any_phrase(
        text,
        (
            "reserve the right",
            "without further notice",
            "raise this with",
            "refer this to",
            "se réserve de saisir",
            "sans autre avis",
            "serons contraints d'agir",
            "zonder verdere kennisgeving",
        ),
    )
    if repeated_chase or threat_to_raise:
        acts.add("ESCALATION")

    explicit_complaint = _has_act_complaint(text)
    repeated_defect = (
        re.search(
            r"(?i)\b(second|third|three|multiple)\b.{0,110}"
            r"\b(wrong|failed|failure|versions?)\b",
            text,
            re.DOTALL,
        )
        or re.search(
            r"(?i)\b(tweede|derde|drie|meerdere)\b.{0,110}"
            r"\b(fout|verkeerd|mislukt|versies?)\b",
            text,
            re.DOTALL,
        )
        or re.search(
            r"(?i)\b(deuxième|troisième|trois|plusieurs)\b.{0,110}"
            r"\b(erron|incorrect|échec|versions?)\b",
            text,
            re.DOTALL,
        )
        or re.search(
            r"(?i)\b(versions?)\b.{0,80}\b(none|aucun|geen)\b"
            r".{0,50}\b(reconcile|concord|klopp)",
            text,
            re.DOTALL,
        )
    )
    negative_legal_evaluation = _contains_any_phrase(
        text,
        (
            "not defensible",
            "n'est guère défendable",
            "niet verdedigbaar",
        ),
    )
    if (
        explicit_complaint
        or repeated_defect
        or (threat_to_raise and negative_legal_evaluation)
    ):
        acts.add("COMPLAINT")

    courtesy_apology = (
        _contains_any_phrase(
            text,
            (
                "apologies for coming back",
                "sorry to bother",
                "sorry to chase",
            ),
        )
        or re.search(r"(?i)\bexcuses\s+als\b", text)
    )
    substantive_apology = _contains_any_phrase(
        text,
        (
            "i apologise",
            "i apologize",
            "we apologise",
            "we apologize",
            "it should not have happened",
            "that was our error",
            "that was our fault",
            "het spijt me",
            "dat is onze verantwoordelijkheid",
            "dat was onze fout",
            "nous regrettons que",
            "nous regrettons",
            "désolé",
            "désolée",
            "mes excuses",
        ),
    )
    if substantive_apology and not courtesy_apology:
        acts.add("APOLOGY")

    approval = (
        _contains_any_phrase(
            text,
            (
                "approved",
                "i approve",
                "we approve",
                "fine by me",
                "go ahead",
                "happy with that version",
                "yes, proceed",
                "agreed in principle",
                "approved on my side",
                "akkoord van mijn kant",
                "goedgekeurd",
                "prima zo",
                "j'approuve",
                "nous approuvons",
                "accord de notre part",
            ),
        )
        or re.search(
            r"(?im)^\s*goed\s*,\s*(?:zodra|mits|als)\b",
            text,
        )
    )
    if approval:
        acts.add("APPROVAL")

    explicit_fyi = _contains_any_phrase(
        text,
        (
            "for your information",
            "for information",
            "fyi",
            "ter info",
            "ter informatie",
            "pour information",
            "à titre d'information",
        ),
    )
    status_handoff = re.search(
        r"(?i)\bi am out\b.{0,140}"
        r"\b(team|covered|covering|handover|sits with)\b",
        text,
        re.DOTALL,
    )
    if explicit_fyi or status_handoff:
        acts.add("FYI")

    request_phrase = _has_request_surface(text)
    imperative = _request_imperative(text)
    social_question = (
        "SOCIAL" in acts
        and re.search(
            r"(?i)\b(drinks|coffee|lunch|dinner)\b.{0,40}\?",
            text,
        )
    )
    information_question = "?" in text and not social_question
    ceremonial_closing_only = (
        _contains_any_phrase(
            text,
            (
                "veuillez agréer",
                "je vous prie d'agréer",
            ),
        )
        and not (request_phrase or imperative or information_question)
    )
    if (
        request_phrase or imperative or information_question
    ) and not ceremonial_closing_only:
        acts.add("REQUEST")

    return sorted(acts)
