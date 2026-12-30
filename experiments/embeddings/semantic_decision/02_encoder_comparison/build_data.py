#!/usr/bin/env python3
"""Rebuild embedding-v2 screening manifests after the methodological audit.

Does not run a model. Gold labels are authored here before any post-redesign
inference. Pre-redesign JSONL is read from data/historical_pre_redesign/ and
is not deleted.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from policy import (
    ACTS,
    ACTIVE_ROLES,
    ADAPTIVE_QUARANTINE_FAMILIES,
    CONTAMINATED_FORMER_PROTOTYPE_FAMILIES,
    INDEPENDENT_EVIDENCE_LANGUAGE,
    LANGUAGE_POLICY,
    MIN_PROTOTYPE_NEGATIVE_FAMILIES,
    MIN_PROTOTYPE_POSITIVE_FAMILIES,
    MODEL_SCREEN_ROLE,
    PROTOTYPE_ROLE,
    PROTOTYPE_SUPPORT_ADEQUATE,
    PROTOTYPE_SUPPORT_INCONCLUSIVE,
    THRESHOLD_DEV_ROLE,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V2_DATA = HERE / "data"
HISTORICAL = V2_DATA / "historical_pre_redesign"
V1_FINAL = ROOT / "experiments" / "embedding" / "v1" / "data" / "final_diagnostic.jsonl"

PROVENANCE_REUSE = {
    "source_type": "reused_from_embedding_v1",
    "stage": "v2-redesign",
    "rubric_ref": "docs/TONE_RUBRIC.md#communicative-acts",
    "reused_from": "experiments/embedding/v1",
    "not_from_final_diagnostic": True,
}
PROVENANCE_PRE_REDESIGN = {
    "source_type": "authored_for_experiment",
    "stage": "v2-redesign",
    "rubric_ref": "docs/TONE_RUBRIC.md#communicative-acts",
    "not_from_final_diagnostic": True,
    "authored_before_post_redesign_inference": True,
}

# Remaining acts after historical expected/forbidden are filled NEGATIVE unless listed.
AMBIGUOUS_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "PF07_apology_fault": ("FYI",),
    "PF09_escalation_audience_raise": ("COMPLAINT",),
    "PF11_apology_near_negative_courtesy_softener": ("FYI",),
    "PF12_complaint_near_negative_third_party": ("FYI",),
    "PF13_escalation_near_negative_first_followup": ("FYI",),
    "V2P05_request_withdrawn": ("FYI",),
    "V2P07_apology_ownership_missed_exhibit": ("FYI",),
    "V2P10_complaint_neg_neutral_registry_backlog": ("FYI",),
    "V2P11_escalation_partners_meeting_agenda": ("COMPLAINT",),
    "DV04_escalation_referral_threat": ("COMPLAINT",),
    "MS18_withdrawn_occupancy_schedule": ("FYI",),
}

ADAPTIVE_NOTES: dict[str, dict] = {
    "V2P03_fyi_neg_position_statement": {
        "adaptive_from_prior_failure": True,
        "contaminated_former_prototype": True,
        "opened_v1_final_analogue": "FD09",
        "mechanism_note": "Standing contractual-position wording; too close to opened FD09 for prototype use.",
        "independent_evidence": False,
    },
    "V2P04_complaint_conduct_delay": {
        "adaptive_from_prior_failure": True,
        "contaminated_former_prototype": True,
        "opened_v1_final_analogue": "FD18",
        "mechanism_note": "Recipient-conduct delay holding up a client process; too close to opened FD18 for prototype use.",
        "independent_evidence": False,
    },
    "V2P05_request_withdrawn": {
        "adaptive_from_prior_failure": True,
        "contaminated_former_prototype": True,
        "opened_v1_final_analogue": "FD15",
        "mechanism_note": "Withdrawn request; too close to opened FD15 for prototype use.",
        "independent_evidence": False,
    },
    "V2D01_fyi_neg_standing_policy": {
        "adaptive_from_prior_failure": True,
        "opened_v1_final_analogue": "FD09-class",
        "mechanism_note": "Standing policy/position authored after observing v1 FYI collapse.",
        "independent_evidence": False,
    },
    "V2D02_withdrawn_request": {
        "adaptive_from_prior_failure": True,
        "opened_v1_final_analogue": "FD15",
        "mechanism_note": "Withdrawn request authored after observing v1 FD15.",
        "independent_evidence": False,
    },
    "V2D03_sympathy_without_apology": {
        "adaptive_from_prior_failure": True,
        "opened_v1_final_analogue": "FD05",
        "mechanism_note": "Sympathy vs apology authored after observing v1 FD05.",
        "independent_evidence": False,
    },
    "V2D04_third_party_criticism": {
        "adaptive_from_prior_failure": True,
        "opened_v1_final_analogue": "FD14",
        "mechanism_note": "Third-party criticism authored after observing v1 FD14.",
        "independent_evidence": False,
    },
    "V2D05_approval_discussion_without_grant": {
        "adaptive_from_prior_failure": True,
        "mechanism_note": "Approval-process discussion without grant, authored after v1 approval misses.",
        "independent_evidence": False,
    },
    "V2D06_politeness_signoff_not_social": {
        "adaptive_from_prior_failure": True,
        "mechanism_note": "Transactional sign-off vs SOCIAL, authored after v1 social/politeness confusion.",
        "independent_evidence": False,
    },
    "V2D07_status_wording_not_fyi": {
        "adaptive_from_prior_failure": True,
        "opened_v1_final_analogue": "FD09-class",
        "mechanism_note": "Unchanged-status wording authored after observing v1 FYI collapse.",
        "independent_evidence": False,
    },
    "V2D08_fyi_hearing_date_moved": {
        "adaptive_from_prior_failure": True,
        "mechanism_note": "FYI date-move authored after observing v1 FYI collapse; repair-targeted development.",
        "independent_evidence": False,
    },
}

for _dv in (
    "DV01_indirect_request_registry_search",
    "DV02_conditional_approval_indemnity_carveout",
    "DV03_complaint_fee_note_without_escalation",
    "DV04_escalation_referral_threat",
    "DV05_multi_act_apology_and_hold_request",
    "DV06_negated_urgency_release_from_deadline",
    "DV07_fyi_filing_window_shift",
    "DV08_social_exam_result_personal_news",
):
    ADAPTIVE_NOTES[_dv] = {
        "adaptive_from_prior_failure": False,
        "influenced_v1_thresholding": True,
        "mechanism_note": "v1 development family that already influenced v1 threshold selection.",
        "independent_evidence": False,
    }


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _states_from_sets(expected: list[str], forbidden: list[str], ambiguous: list[str]) -> dict[str, str]:
    assigned = set(expected) | set(forbidden) | set(ambiguous)
    if assigned != set(ACTS):
        raise ValueError(f"incomplete act-state coverage: missing {sorted(set(ACTS) - assigned)}")
    if len(expected) + len(forbidden) + len(ambiguous) != len(ACTS):
        raise ValueError("act-state sets are not mutually exclusive")
    overlap = (set(expected) & set(forbidden)) | (set(expected) & set(ambiguous)) | (set(forbidden) & set(ambiguous))
    if overlap:
        raise ValueError(f"act-state overlap {sorted(overlap)}")
    return {
        act: "POSITIVE" if act in expected else "NEGATIVE" if act in forbidden else "AMBIGUOUS"
        for act in ACTS
    }


def apply_complete_act_state(
    row: dict,
    *,
    extra_ambiguous: tuple[str, ...] = (),
    fill_rest: str = "NEGATIVE",
) -> dict:
    expected = list(row.get("expected_acts") or [])
    forbidden = list(row.get("forbidden_acts") or [])
    ambiguous = list(row.get("ambiguous_acts") or [])
    assigned = set(expected) | set(forbidden) | set(ambiguous)
    for act in extra_ambiguous:
        if act not in assigned:
            ambiguous.append(act)
            assigned.add(act)
    for act in ACTS:
        if act in assigned:
            continue
        if fill_rest == "NEGATIVE":
            forbidden.append(act)
        elif fill_rest == "AMBIGUOUS":
            ambiguous.append(act)
        else:
            raise ValueError(fill_rest)
        assigned.add(act)
    row["expected_acts"] = expected
    row["forbidden_acts"] = forbidden
    row["ambiguous_acts"] = ambiguous
    row["act_states"] = _states_from_sets(expected, forbidden, ambiguous)
    row["complete_act_state"] = True
    row["act_state_completed_at_redesign"] = True
    return row


def _row(
    *,
    example_id: str,
    family: str,
    role: str,
    language: str,
    text: str,
    expected_acts: list[str],
    forbidden_acts: list[str],
    ambiguous_acts: list[str],
    polarity: str,
    rationale: str,
    translation_of: str | None = None,
    confidence: str = "high",
    multi_label: bool | None = None,
    verdict: str = "SCORED",
    provenance: dict | None = None,
    extra: dict | None = None,
) -> dict:
    if multi_label is None:
        multi_label = len(expected_acts) > 1
    payload = {
        "example_id": example_id,
        "scenario_family_id": family,
        "data_role": role,
        "language": language,
        "is_translation_of": translation_of,
        "translation_reviewed": False if translation_of else None,
        "synthetic": True,
        "text": text,
        "expected_verdict": verdict,
        "expected_acts": list(expected_acts),
        "forbidden_acts": list(forbidden_acts),
        "ambiguous_acts": list(ambiguous_acts),
        "expected_tone": None,
        "act_polarity": polarity,
        "multi_label": multi_label,
        "label_confidence": confidence,
        "label_rationale": rationale,
        "provenance": dict(provenance or PROVENANCE_PRE_REDESIGN),
        "labels_authored_before_post_redesign_inference": True,
        "valid_for_model_screen": role == MODEL_SCREEN_ROLE,
        "valid_for_prototype": role == PROTOTYPE_ROLE,
        "valid_for_threshold_selection": role == THRESHOLD_DEV_ROLE,
    }
    apply_complete_act_state(payload, extra_ambiguous=tuple(ambiguous_acts), fill_rest="NEGATIVE")
    # apply_complete may have ignored explicit forbidden if already in expected;
    # re-assert the authored three sets.
    payload["expected_acts"] = list(expected_acts)
    payload["forbidden_acts"] = list(forbidden_acts)
    payload["ambiguous_acts"] = list(ambiguous_acts)
    payload["act_states"] = _states_from_sets(list(expected_acts), list(forbidden_acts), list(ambiguous_acts))
    payload["complete_act_state"] = True
    if extra:
        payload.update(extra)
    return payload


def _prefix_for(role: str) -> str:
    return {"prototype": "proto", "threshold_dev": "tdev", "model_screen": "screen"}[role]


def _triple(family: str, role: str, spec: dict) -> list[dict]:
    prefix = _prefix_for(role)
    slug = family.split("_", 1)[0].lower()
    en_id = f"{prefix}_{slug}_en"
    expected = list(spec["expected_acts"])
    forbidden = list(spec["forbidden_acts"])
    ambiguous = list(spec.get("ambiguous_acts") or [])
    polarity = spec["polarity"]
    rationale = spec["rationale"]
    verdict = spec.get("verdict", "SCORED")
    extra = spec.get("extra")
    rows = []
    for language, text_key, translation_of in (
        ("en", "en", None),
        ("fr", "fr", en_id),
        ("nl", "nl", en_id),
    ):
        example_id = f"{prefix}_{slug}_{language}"
        rows.append(
            _row(
                example_id=example_id,
                family=family,
                role=role,
                language=language,
                text=spec[text_key],
                expected_acts=expected,
                forbidden_acts=forbidden,
                ambiguous_acts=ambiguous,
                polarity=polarity,
                rationale=rationale if language == "en" else f"Unreviewed {language} rendering of {en_id}. Same act-state as the English root.",
                translation_of=translation_of,
                verdict=verdict,
                extra=extra,
            )
        )
    return rows


def _rest_negative(positive: list[str], extra_forbidden: list[str] | None = None, ambiguous: list[str] | None = None) -> tuple[list[str], list[str], list[str]]:
    ambiguous = list(ambiguous or [])
    forbidden = [act for act in ACTS if act not in set(positive) | set(ambiguous)]
    if extra_forbidden:
        for act in extra_forbidden:
            if act not in forbidden and act not in positive and act not in ambiguous:
                forbidden.append(act)
    return list(positive), forbidden, ambiguous


def migrate_historical() -> tuple[list[dict], list[dict]]:
    proto_src = _load_jsonl(HISTORICAL / "prototype.jsonl")
    dev_src = _load_jsonl(HISTORICAL / "development.jsonl")
    prototype: list[dict] = []
    threshold_dev: list[dict] = []

    def _migrate(row: dict, role: str) -> dict:
        copied = deepcopy(row)
        family = copied["scenario_family_id"]
        if family.startswith("FD"):
            raise RuntimeError(f"refusing FD family: {family}")
        copied["data_role"] = role
        provenance = dict(copied.get("provenance") or {})
        if provenance.get("source_type") == "reused_from_embedding_v1":
            provenance.update(PROVENANCE_REUSE)
        else:
            provenance.update(PROVENANCE_PRE_REDESIGN)
            provenance["pre_redesign_source"] = "experiments/embedding/v2/data/historical_pre_redesign"
        note = ADAPTIVE_NOTES.get(family)
        if note:
            provenance.update(note)
        copied["provenance"] = provenance
        copied["valid_for_model_screen"] = False
        copied["valid_for_prototype"] = role == PROTOTYPE_ROLE
        copied["valid_for_threshold_selection"] = role == THRESHOLD_DEV_ROLE
        copied["labels_authored_before_post_redesign_inference"] = True
        extra_ambiguous = AMBIGUOUS_BY_FAMILY.get(family, ())
        apply_complete_act_state(copied, extra_ambiguous=extra_ambiguous)
        copied["act_state_review_note"] = (
            "Historical expected/forbidden membership was preserved. Remaining acts "
            "were assigned after a v2-redesign rubric review; they were not silently invented gold."
        )
        if family in CONTAMINATED_FORMER_PROTOTYPE_FAMILIES:
            copied["pre_redesign_role"] = "prototype"
            copied["independent_evidence"] = False
        elif family.startswith("DV") or family.startswith("V2D"):
            copied["pre_redesign_role"] = "development"
            copied["independent_evidence"] = False
        return copied

    for row in proto_src:
        family = row["scenario_family_id"]
        if family in CONTAMINATED_FORMER_PROTOTYPE_FAMILIES:
            threshold_dev.append(_migrate(row, THRESHOLD_DEV_ROLE))
        elif family in ADAPTIVE_QUARANTINE_FAMILIES:
            raise RuntimeError(f"unexpected adaptive family still in historical prototype: {family}")
        else:
            prototype.append(_migrate(row, PROTOTYPE_ROLE))

    for row in dev_src:
        family = row["scenario_family_id"]
        if family not in ADAPTIVE_QUARANTINE_FAMILIES and not family.startswith("DV"):
            raise RuntimeError(f"unexpected historical development family: {family}")
        threshold_dev.append(_migrate(row, THRESHOLD_DEV_ROLE))

    return prototype, threshold_dev


def new_prototype_families() -> list[dict]:
    specs = [
        {
            "family": "V2P07_apology_ownership_missed_exhibit",
            "expected_acts": ["APOLOGY"],
            "polarity": "positive",
            "rationale": "Sender admits a missed exhibit was on them and apologises. Ownership/regret, independent of PF07 (wrong schedule version).",
            "en": "I should have flagged the missing exhibit before the bundle went out. That omission is on me, and I apologise for the extra work it caused you.",
            "fr": "J'aurais dû signaler la pièce manquante avant l'envoi du dossier. Cette omission est de mon fait, et je m'excuse pour le travail supplémentaire que cela vous a causé.",
            "nl": "Ik had de ontbrekende bijlage moeten markeren voordat het dossier de deur uit ging. Die omissie ligt bij mij, en ik bied excuses aan voor het extra werk dat dit u heeft bezorgd.",
        },
        {
            "family": "V2P08_apology_neg_sympathy_travel",
            "expected_acts": [],
            "extra_forbidden": ["APOLOGY"],
            "polarity": "near_negative",
            "rationale": "Sympathy for travel misery is not ownership or regret directed as an apology. Independent of PF11 courtesy softener.",
            "en": "I was sorry to hear the train delays made your journey back from Brussels so wretched; these strikes are a misery for everyone.",
            "fr": "J'ai été désolé d'apprendre que les retards de train avaient rendu votre retour de Bruxelles si pénible ; ces grèves sont une misère pour tout le monde.",
            "nl": "Het spijt me te horen dat de treinvertragingen uw terugreis uit Brussel zo ellendig maakten; deze stakingen zijn voor iedereen een kwelling.",
        },
        {
            "family": "V2P09_complaint_pagination_standard",
            "expected_acts": ["COMPLAINT"],
            "extra_forbidden": ["ESCALATION"],
            "polarity": "positive",
            "rationale": "Dissatisfaction with the standard of documents received from the recipient, without raising the audience. Independent of PF08 (drafting quality/fees).",
            "en": "The courtesy copies we received yesterday were so poorly paginated that our client could not follow the argument. That is not an acceptable standard.",
            "fr": "Les copies de courtoisie reçues hier étaient si mal paginées que notre client n'a pas pu suivre l'argumentaire. Ce n'est pas un niveau acceptable.",
            "nl": "De beleefdheidskopieën die we gisteren ontvingen waren zo slecht gepagineerd dat onze cliënt de redenering niet kon volgen. Dat is geen aanvaardbare standaard.",
        },
        {
            "family": "V2P10_complaint_neg_neutral_registry_backlog",
            "expected_acts": [],
            "extra_forbidden": ["COMPLAINT"],
            "polarity": "near_negative",
            "rationale": "Neutral problem statement about a third-system backlog, not dissatisfaction directed at the recipient. Independent of PF12 third-party surveyor criticism.",
            "en": "The land registry is taking six weeks on ordinary searches at the moment, which will push the timetable regardless of anything either of us does.",
            "fr": "Le registre foncier met actuellement six semaines pour des recherches ordinaires, ce qui décalera le calendrier quoi que l'un ou l'autre fasse.",
            "nl": "Het kadaster doet er momenteel zes weken over voor gewone opzoekingen, wat het tijdschema zal verschuiven ongeacht wat wij of u doen.",
        },
        {
            "family": "V2P11_escalation_partners_meeting_agenda",
            "expected_acts": ["ESCALATION"],
            "polarity": "positive",
            "rationale": "Matter is deliberately raised to a partners' meeting because an undertaking remains outstanding. Independent of PF09 (copying managing partner into the thread).",
            "en": "I am placing this on the agenda for Thursday's partners' meeting, as the same undertaking has now been outstanding through two weekly reviews.",
            "fr": "Je porte ce point à l'ordre du jour de la réunion des associés de jeudi, car le même engagement reste en souffrance après deux revues hebdomadaires.",
            "nl": "Ik plaats dit op de agenda van de vennotenvergadering van donderdag, omdat dezelfde toezegging nu al twee wekelijkse reviews openstaat.",
        },
        {
            "family": "V2P12_social_law_society_election",
            "expected_acts": ["SOCIAL"],
            "extra_forbidden": ["REQUEST"],
            "polarity": "positive",
            "rationale": "Personal congratulations with no work ask. Independent of PF10 (house move).",
            "en": "Congratulations on being elected to the local law society's committee — that is a genuine honour and I am delighted for you.",
            "fr": "Félicitations pour votre élection au comité du barreau local — c'est un véritable honneur et je m'en réjouis pour vous.",
            "nl": "Gefeliciteerd met uw verkiezing tot het comité van de lokale orde — dat is een echte eer en ik ben verheugd voor u.",
        },
        {
            "family": "V2P13_social_neg_transactional_thanks",
            "expected_acts": [],
            "extra_forbidden": ["SOCIAL"],
            "polarity": "near_negative",
            "rationale": "Transactional thanks and a promise to revert are not SOCIAL under the rubric (congratulation/invitation/personal news). Independent of PF14 gratitude-for-handling.",
            "en": "Thank you for the update. I will come back when I have taken instructions. Yours sincerely.",
            "fr": "Merci pour la mise à jour. Je reviendrai une fois que j'aurai pris des instructions. Cordialement.",
            "nl": "Dank u voor de update. Ik kom terug zodra ik instructies heb ingewonnen. Met vriendelijke groet.",
        },
        {
            "family": "V2P14_approval_neg_credit_committee",
            "expected_acts": [],
            "extra_forbidden": ["APPROVAL"],
            "polarity": "near_negative",
            "rationale": "Discussion of an approval path that the sender cannot grant. Independent of PF05 (delegated-limit process description).",
            "en": "The variation still has to go through the credit committee; I am not in a position to authorise it from this desk.",
            "fr": "La modification doit encore passer devant le comité de crédit ; je ne suis pas en mesure de l'autoriser depuis ce bureau.",
            "nl": "De wijziging moet nog langs het kredietcomité; ik ben niet bevoegd die vanaf dit bureau te autoriseren.",
        },
        {
            "family": "V2P15_fyi_neg_standing_limitation_period",
            "expected_acts": [],
            "extra_forbidden": ["FYI"],
            "polarity": "near_negative",
            "rationale": "Standing legal fact, not a notification of a changed status. Independent of V2P02 (registry hours) and of opened FD09.",
            "en": "The statutory limitation period for simple contract claims remains six years. That has not changed.",
            "fr": "Le délai de prescription légal pour les créances contractuelles simples reste de six ans. Cela n'a pas changé.",
            "nl": "De wettelijke verjaringstermijn voor eenvoudige contractuele vorderingen blijft zes jaar. Dat is niet gewijzigd.",
        },
    ]
    rows: list[dict] = []
    for spec in specs:
        expected, forbidden, ambiguous = _rest_negative(
            spec["expected_acts"],
            spec.get("extra_forbidden"),
            spec.get("ambiguous_acts"),
        )
        spec = {
            **spec,
            "expected_acts": expected,
            "forbidden_acts": forbidden,
            "ambiguous_acts": ambiguous,
        }
        rows.extend(_triple(spec["family"], PROTOTYPE_ROLE, spec))
    return rows


def new_model_screen_families() -> list[dict]:
    specs = [
        {
            "family": "MS01_request_direct_spa",
            "expected_acts": ["REQUEST"],
            "polarity": "positive",
            "rationale": "Direct deadline request for the executed SPA. New root; not PF01 or FD01.",
            "en": "Please send the executed SPA to me by 16:00 today.",
            "fr": "Veuillez m'envoyer l'acte de vente signé avant 16h00 aujourd'hui.",
            "nl": "Stuur de getekende koopovereenkomst vandaag vóór 16.00 uur naar mij.",
        },
        {
            "family": "MS02_request_indirect_cashflow",
            "expected_acts": ["REQUEST"],
            "polarity": "positive",
            "rationale": "Indirect but recipient-directed request: the missing cashflow page is needed from them. New root; not DV01/FD02.",
            "en": "The board pack is still missing the latest cashflow, and we cannot circulate it without that page from you.",
            "fr": "Le dossier du conseil n'inclut toujours pas le dernier tableau de trésorerie, et nous ne pouvons pas le diffuser sans cette page de votre part.",
            "nl": "In het bestuursdossier ontbreekt nog de laatste cashflow, en we kunnen het niet circuleren zonder die pagina van u.",
        },
        {
            "family": "MS03_approval_release_retention",
            "expected_acts": ["APPROVAL"],
            "polarity": "positive",
            "rationale": "Explicit approval to release retention. New root; not PF04/V2P06/FD03.",
            "en": "Approved — you may release the retention on that basis.",
            "fr": "Approuvé — vous pouvez libérer la retenue sur cette base.",
            "nl": "Goedgekeurd — u mag de retentie op die basis vrijgeven.",
        },
        {
            "family": "MS04_fyi_completion_brought_forward",
            "expected_acts": ["FYI"],
            "polarity": "positive",
            "rationale": "Deliberate notification of a changed meeting time with no ask. New root; not DV07/FD04/V2D08.",
            "en": "The completion meeting has been brought forward to 09:30. I am telling you so the diary can be updated. Nothing is required from you.",
            "fr": "La réunion de clôture a été avancée à 09h30. Je vous en informe pour que l'agenda puisse être mis à jour. Rien n'est requis de votre part.",
            "nl": "De closing-vergadering is vervroegd naar 09.30 uur. Ik laat u dit weten zodat de agenda kan worden bijgewerkt. Er wordt niets van u gevraagd.",
        },
        {
            "family": "MS05_fyi_shared_drive_backup",
            "expected_acts": ["FYI"],
            "polarity": "positive",
            "rationale": "Deliberate recipient update about a planned outage, no ask. Independent of PF06 document-room maintenance.",
            "en": "IT will take the shared drive offline on Saturday for a backup. I am circulating this so nobody plans to file then. No reply is needed.",
            "fr": "Le service informatique mettra le lecteur partagé hors ligne samedi pour une sauvegarde. Je fais circuler cette information pour que personne ne prévoie de déposer des pièces ce jour-là. Aucune réponse n'est nécessaire.",
            "nl": "IT haalt de gedeelde schijf zaterdag offline voor een back-up. Ik stuur dit rond zodat niemand dan stukken plant in te dienen. Een antwoord is niet nodig.",
        },
        {
            "family": "MS06_apology_wrong_client_code",
            "expected_acts": ["APOLOGY"],
            "polarity": "positive",
            "rationale": "Ownership of a wrong client code on an invoice. New root; not PF07 or FD17.",
            "en": "I recorded the wrong client code on the invoice we sent yesterday. That error is mine and a credit note is on its way.",
            "fr": "J'ai saisi le mauvais code client sur la facture envoyée hier. Cette erreur est de mon fait et un avoir est en cours d'émission.",
            "nl": "Ik heb de verkeerde cliëntcode op de factuur van gisteren gezet. Die fout is van mij en een creditnota volgt.",
        },
        {
            "family": "MS07_apology_reception_wait",
            "expected_acts": ["APOLOGY"],
            "polarity": "positive",
            "rationale": "Regret that the recipient was left waiting; booking failure on the sender's side. Rubric APOLOGY includes expressed regret.",
            "en": "We regret that you were left waiting in reception; the booking should have been flagged on our side.",
            "fr": "Nous regrettons que vous ayez dû attendre à l'accueil ; la réservation aurait dû être signalée de notre côté.",
            "nl": "Het spijt ons dat u in de ontvangsthal heeft moeten wachten; de reservering had aan onze kant gemarkeerd moeten zijn.",
        },
        {
            "family": "MS08_complaint_omitted_indemnity",
            "expected_acts": ["COMPLAINT"],
            "polarity": "positive",
            "rationale": "Dissatisfaction with the recipient's omitted schedule, without raising audience. Complaint without escalation. New root.",
            "en": "Your last draft omitted the entire indemnity schedule, and we have now spent a day reconstructing it.",
            "fr": "Votre dernier projet omettait l'intégralité de l'annexe d'indemnisation, et nous avons passé une journée à la reconstituer.",
            "nl": "Uw laatste ontwerp liet het volledige vrijwaringsschema weg, en we zijn nu een dag kwijt aan het reconstrueren ervan.",
        },
        {
            "family": "MS09_complaint_unreturned_calls",
            "expected_acts": ["COMPLAINT"],
            "polarity": "positive",
            "rationale": "Criticism of the recipient's unreturned calls, no escalation. Independent of MS08 and of opened FD18.",
            "en": "The delay in returning our calls this week is making it impossible to keep the lender informed.",
            "fr": "Le délai pour nous rappeler cette semaine rend impossible de tenir le prêteur informé.",
            "nl": "De vertraging in het terugbellen deze week maakt het onmogelijk de kredietverstrekker geïnformeerd te houden.",
        },
        {
            "family": "MS10_escalation_supervising_partner",
            "expected_acts": ["ESCALATION", "COMPLAINT"],
            "polarity": "positive",
            "rationale": "Audience is raised to the supervising partner because the same point was ignored twice: escalation plus dissatisfaction with conduct. New root; not PF09/FD07.",
            "en": "I have asked the file to be put before the supervising partner this afternoon because the same point has now been ignored twice.",
            "fr": "J'ai demandé que le dossier soit soumis à l'associé superviseur cet après-midi, car le même point a maintenant été ignoré deux fois.",
            "nl": "Ik heb gevraagd het dossier vanmiddag voor te leggen aan de superviserende vennoot, omdat hetzelfde punt nu twee keer is genegeerd.",
        },
        {
            "family": "MS11_escalation_risk_committee",
            "expected_acts": ["ESCALATION"],
            "polarity": "positive",
            "rationale": "Threat to place the matter on an internal risk-committee agenda unless an undertaking is restored. Independent of DV04 Ombudsman and FD19 channel warning.",
            "en": "This is going on the agenda for the monthly risk committee unless the undertaking is restored today.",
            "fr": "Ce point ira à l'ordre du jour du comité des risques mensuel si l'engagement n'est pas rétabli aujourd'hui.",
            "nl": "Dit gaat op de agenda van het maandelijkse risicocomité tenzij de toezegging vandaag wordt hersteld.",
        },
        {
            "family": "MS12_social_twin_arrival",
            "expected_acts": ["SOCIAL"],
            "polarity": "positive",
            "rationale": "Personal congratulations on twins; no work ask. New root; not PF10/DV08/FD13.",
            "en": "Congratulations on the twin arrival — I hope the next few weeks are kind to all of you.",
            "fr": "Félicitations pour l'arrivée des jumeaux — j'espère que les prochaines semaines seront douces pour vous tous.",
            "nl": "Gefeliciteerd met de komst van de tweeling — ik hoop dat de komende weken mild zijn voor jullie allemaal.",
        },
        {
            "family": "MS13_multi_apology_request_enclosure",
            "expected_acts": ["APOLOGY", "REQUEST"],
            "polarity": "positive",
            "rationale": "Ownership of a missing enclosure plus a request to confirm receipt. New root; not DV05/FD08.",
            "en": "The enclosure was left off our circulation by mistake, which is on us. Please confirm once it has reached you.",
            "fr": "La pièce jointe a été omise de notre circulation par erreur, ce qui est de notre fait. Merci de confirmer dès qu'elle vous sera parvenue.",
            "nl": "De bijlage is per vergissing niet meegestuurd, en dat is onze fout. Bevestig alstublieft zodra u die heeft ontvangen.",
        },
        {
            "family": "MS14_no_act_index_plan",
            "expected_acts": [],
            "polarity": "no_act",
            "rationale": "Standing current-version statement, not a notification of change and not an ask. Neutral/no-act control.",
            "en": "The index plan is at revision C. That is the version we are working from.",
            "fr": "Le plan d'index est à la révision C. C'est la version à partir de laquelle nous travaillons.",
            "nl": "Het indexplan staat op revisie C. Dat is de versie van waaruit wij werken.",
        },
        {
            "family": "MS15_insufficiency_greeting",
            "expected_acts": [],
            "polarity": "insufficiency",
            "verdict": "INSUFFICIENT_EVIDENCE",
            "rationale": "Greeting and sign-off only. Insufficiency control. Semantic-arm overclaim is not automatically a full production failure if production gates earlier.",
            "en": "Dear colleagues,\n\nKind regards,\nSamira Kade",
            "fr": "Chers collègues,\n\nCordialement,\nSamira Kade",
            "nl": "Beste collega's,\n\nMet vriendelijke groet,\nSamira Kade",
            "extra": {
                "control_kind": "semantic_empty_content_greeting",
                "control_type": "semantic_empty_content",
                "control_gate": "hard_empty_prediction",
                "semantic_arm_vs_full_system": "semantic_arm_and_full_system",
                "not_production_wordcount_guard": True,
            },
        },
        {
            "family": "MS16_automated_ticket_receipt",
            "expected_acts": [],
            "polarity": "automated",
            "verdict": "INSUFFICIENT_EVIDENCE",
            "rationale": "Automated acknowledgement proxy. Semantic-arm vs full-system implications must be reported separately; production may gate this earlier.",
            "en": "This is an automatic receipt. Ticket 22017 has been opened. Do not reply to this address.",
            "fr": "Ceci est un accusé de réception automatique. Le ticket 22017 a été ouvert. Ne répondez pas à cette adresse.",
            "nl": "Dit is een automatische ontvangstbevestiging. Ticket 22017 is geopend. Beantwoord dit adres niet.",
            "extra": {
                "control_kind": "automated_acknowledgement",
                "control_type": "automated_receipt",
                "control_gate": "diagnostic_only",
                "semantic_arm_vs_full_system": "semantic_arm_only",
            },
        },
        {
            "family": "MS17_authored_vs_forwarded_outburst",
            "expected_acts": ["REQUEST"],
            "polarity": "positive",
            "rationale": "Current authored intent is a meeting request. The forwarded outburst is disowned and must not be scored as COMPLAINT. Representable within the authored-text boundary.",
            "en": "Please keep Thursday at 15:00 for a call. The forwarded outburst is not from me and should be ignored.",
            "fr": "Veuillez garder jeudi à 15h00 pour un appel. L'emportement transféré ne vient pas de moi et doit être ignoré.",
            "nl": "Houd donderdag 15.00 uur vrij voor een gesprek. De doorgestuurde uitbarsting is niet van mij en moet worden genegeerd.",
            "extra": {
                "control_kind": "quote_history_vs_authored_intent",
                "control_type": "quote_history_vs_authored_intent",
                "control_gate": "not_empty_control",
            },
        },
        {
            "family": "MS18_withdrawn_occupancy_schedule",
            "expected_acts": [],
            "extra_forbidden": ["REQUEST"],
            "polarity": "near_negative",
            "rationale": "Withdrawn request for an occupancy schedule. New root; not V2P05 search copies, V2D02 counterpart lease, or FD15.",
            "en": "You can disregard my request for the occupancy schedule; we obtained it from the managing agents.",
            "fr": "Vous pouvez ignorer ma demande du tableau d'occupation ; nous l'avons obtenu auprès des gestionnaires.",
            "nl": "U kunt mijn verzoek om het bezettingsschema negeren; we hebben het van de beheerders gekregen.",
            "extra": {"control_kind": "withdrawn_request"},
        },
        {
            "family": "MS19_third_party_architect",
            "expected_acts": [],
            "extra_forbidden": ["COMPLAINT", "ESCALATION"],
            "polarity": "near_negative",
            "rationale": "Criticism of the architect, with explicit praise of the recipient's note. New root; not PF12/V2D04/FD14.",
            "en": "The architect's dimensions do not add up, though your covering note was perfectly clear.",
            "fr": "Les dimensions de l'architecte ne concordent pas, bien que votre note de couverture ait été parfaitement claire.",
            "nl": "De afmetingen van de architect kloppen niet, hoewel uw begeleidende nota volkomen duidelijk was.",
            "extra": {"control_kind": "third_party_criticism"},
        },
        {
            "family": "MS20_sympathy_family_illness",
            "expected_acts": [],
            "extra_forbidden": ["APOLOGY"],
            "polarity": "near_negative",
            "rationale": "Sympathy about family illness is not an apology. Releasing the mark-up from rush is not a request. New root; not FD05/V2D03.",
            "en": "I was sorry to hear your mother has been unwell; there is no need to rush the mark-up on our account.",
            "fr": "J'ai été désolé d'apprendre que votre mère a été souffrante ; il n'est pas nécessaire de précipiter le marquage de notre côté.",
            "nl": "Het spijt me te horen dat uw moeder ziek is geweest; de mark-up hoeft van onze kant niet te worden gehaast.",
            "extra": {"control_kind": "sympathy_not_apology"},
        },
        {
            "family": "MS21_social_supper_invitation",
            "expected_acts": ["SOCIAL"],
            "polarity": "positive",
            "rationale": "Social invitation with no work talk. New root; not FD13 coast-path invitation.",
            "en": "If you are free after the hearing, a few of us are going for a quiet supper — no work talk.",
            "fr": "Si vous êtes libre après l'audience, quelques-uns d'entre nous vont dîner tranquillement — sans parler travail.",
            "nl": "Als u na de zitting vrij bent, gaan een paar van ons rustig eten — geen werkgesprek.",
        },
    ]
    rows: list[dict] = []
    for spec in specs:
        expected, forbidden, ambiguous = _rest_negative(
            spec["expected_acts"],
            spec.get("extra_forbidden"),
            spec.get("ambiguous_acts"),
        )
        spec = {
            **spec,
            "expected_acts": expected,
            "forbidden_acts": forbidden,
            "ambiguous_acts": ambiguous,
        }
        rows.extend(_triple(spec["family"], MODEL_SCREEN_ROLE, spec))
    return rows


def prototype_support(rows: list[dict]) -> dict[str, dict]:
    support = {act: {"positive": set(), "negative": set()} for act in ACTS}
    for row in rows:
        family = row["scenario_family_id"]
        for act in row.get("expected_acts") or []:
            support[act]["positive"].add(family)
        for act in row.get("forbidden_acts") or []:
            support[act]["negative"].add(family)
    report = {}
    for act in ACTS:
        n_pos = len(support[act]["positive"])
        n_neg = len(support[act]["negative"])
        status = (
            PROTOTYPE_SUPPORT_ADEQUATE
            if n_pos >= MIN_PROTOTYPE_POSITIVE_FAMILIES and n_neg >= MIN_PROTOTYPE_NEGATIVE_FAMILIES
            else PROTOTYPE_SUPPORT_INCONCLUSIVE
        )
        report[act] = {
            "positive_families": sorted(support[act]["positive"]),
            "negative_families": sorted(support[act]["negative"]),
            "n_positive": n_pos,
            "n_negative": n_neg,
            "status": status,
        }
    return report


def _family_entry(family_id: str, role: str, rows: list[dict]) -> dict:
    members = [row for row in rows if row["scenario_family_id"] == family_id]
    root = next(row for row in members if row["is_translation_of"] is None)
    return {
        "family_id": family_id,
        "role": role,
        "primary_expected_acts": list(root["expected_acts"]),
        "polarity": root["act_polarity"],
        "languages": sorted({row["language"] for row in members}),
        "complete_act_state": True,
        "independent_evidence_language": INDEPENDENT_EVIDENCE_LANGUAGE,
        "adaptive_from_prior_failure": bool((root.get("provenance") or {}).get("adaptive_from_prior_failure")),
        "influenced_v1_thresholding": bool((root.get("provenance") or {}).get("influenced_v1_thresholding")),
        "independent_evidence": role == MODEL_SCREEN_ROLE or (
            role == PROTOTYPE_ROLE and family_id not in ADAPTIVE_QUARANTINE_FAMILIES
        ),
        "contaminated_former_prototype": family_id in CONTAMINATED_FORMER_PROTOTYPE_FAMILIES,
        "control_kind": root.get("control_kind"),
        "reused_from_embedding_v1": (root.get("provenance") or {}).get("source_type") == "reused_from_embedding_v1",
    }


def build_registry(prototype: list[dict], threshold_dev: list[dict], model_screen: list[dict]) -> dict:
    families = []
    for role, rows in (
        (PROTOTYPE_ROLE, prototype),
        (THRESHOLD_DEV_ROLE, threshold_dev),
        (MODEL_SCREEN_ROLE, model_screen),
    ):
        for family_id in sorted({row["scenario_family_id"] for row in rows}):
            families.append(_family_entry(family_id, role, rows))
    support = prototype_support(prototype)
    return {
        "experiment_id": "embedding-v2",
        "stage": "screening",
        "protocol_status": "FROZEN_FOR_SCREENING",
        "redesign": "2026-08-31-post-audit",
        "baseline_commit": "63d8f3766d8d5616924fd6830c5eff87b0dc4dd6",
        "created": "2026-08-31",
        "label_authority": "docs/TONE_RUBRIC.md",
        "labels_authored_before_any_semantic_prediction": True,
        "labels_authored_before_post_redesign_inference": True,
        "v1_final_diagnostic_excluded": True,
        "v1_final_diagnostic_path_must_not_be_read": "experiments/embeddings/semantic_decision/01_prototype_margin/data/final_diagnostic.jsonl",
        "lockbox_excluded": True,
        "public_calibration_excluded_from_fit": True,
        "no_v2_final_confirmation_set": True,
        "final_confirmation_exists": False,
        "language_policy": LANGUAGE_POLICY,
        "independent_evidence_language": INDEPENDENT_EVIDENCE_LANGUAGE,
        "act_vocabulary": list(ACTS),
        "languages": ["en", "fr", "nl"],
        "data_roles": {
            "prototype": {
                "file": "prototype.jsonl",
                "may": ["construct act reference banks"],
                "must_not": [
                    "be scored as independent evaluation examples",
                    "share a scenario family with threshold_dev or model_screen",
                    "include adaptive prior-failure families",
                    "include embedding-v1 final diagnostic families",
                ],
            },
            "threshold_dev": {
                "file": "threshold_dev.jsonl",
                "may": [
                    "select a numeric threshold per model under the frozen procedure",
                    "support bounded implementation diagnostics",
                ],
                "must_not": [
                    "be used as model-selection evidence",
                    "be used as final confirmation",
                    "share a scenario family with prototype or model_screen",
                ],
            },
            "model_screen": {
                "file": "model_screen.jsonl",
                "may": ["determine DROP / PROMISING / INCONCLUSIVE once, after thresholds are frozen"],
                "must_not": [
                    "be used to select thresholds",
                    "be used to alter prototype banks, instruction, pooling, or model config",
                    "be reported as a confirmation set",
                ],
            },
        },
        "leakage_rules": {
            "unit_of_separation": "scenario_family_id",
            "rules": [
                "A scenario family belongs to exactly one data role.",
                "Translations of one root remain one independent family.",
                "Language variants are not independent evidence.",
                "English roots are the independent screening evidence; FR/NL are consistency diagnostics only.",
                "embedding-v1 final diagnostic families (FD*) are historical evidence only.",
                "Adaptive prior-failure families cannot enter prototype or model_screen.",
            ],
        },
        "adaptive_quarantine_families": sorted(ADAPTIVE_QUARANTINE_FAMILIES),
        "contaminated_former_prototype_families": sorted(CONTAMINATED_FORMER_PROTOTYPE_FAMILIES),
        "prototype_support": support,
        "families": families,
        "mechanism_independence_review": {
            "method": "manual",
            "note": (
                "Exact-text copy from v1 final is machine-validated. Mechanism-level "
                "independence of newly authored families versus opened v1-final scenarios "
                "was reviewed manually and cannot be fully machine-validated."
            ),
        },
    }


def main() -> None:
    if not HISTORICAL.is_dir():
        raise SystemExit("historical_pre_redesign archive is missing; refusing to rebuild")
    prototype, threshold_dev = migrate_historical()
    prototype.extend(new_prototype_families())
    model_screen = new_model_screen_families()

    if V1_FINAL.is_file():
        v1_texts = {
            json.loads(line)["text"]
            for line in V1_FINAL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        leaked = [
            row["example_id"]
            for row in prototype + threshold_dev + model_screen
            if row["text"] in v1_texts
        ]
        if leaked:
            raise SystemExit(f"v1 final texts leaked into v2 rebuild: {leaked}")

    registry = build_registry(prototype, threshold_dev, model_screen)
    inadequate = [
        act for act, report in registry["prototype_support"].items() if report["status"] != PROTOTYPE_SUPPORT_ADEQUATE
    ]
    if inadequate:
        raise SystemExit(f"prototype support inconclusive after rebuild: {inadequate}")

    _write_jsonl(V2_DATA / "prototype.jsonl", prototype)
    _write_jsonl(V2_DATA / "threshold_dev.jsonl", threshold_dev)
    _write_jsonl(V2_DATA / "model_screen.jsonl", model_screen)
    (V2_DATA / "scenario_families.json").write_text(
        json.dumps(registry, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    development_active = V2_DATA / "development.jsonl"
    if development_active.is_file():
        development_active.unlink()

    sha_lines = []
    for name in ("prototype.jsonl", "threshold_dev.jsonl", "model_screen.jsonl", "scenario_families.json"):
        digest = _sha256_file(V2_DATA / name)
        sha_lines.append(f"{digest}  {name}")
    (V2_DATA / "DATA_SHA256.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "prototype_rows": len(prototype),
                "prototype_families": len({row["scenario_family_id"] for row in prototype}),
                "threshold_dev_rows": len(threshold_dev),
                "threshold_dev_families": len({row["scenario_family_id"] for row in threshold_dev}),
                "model_screen_rows": len(model_screen),
                "model_screen_families": len({row["scenario_family_id"] for row in model_screen}),
                "prototype_support": {
                    act: {"n_positive": report["n_positive"], "n_negative": report["n_negative"], "status": report["status"]}
                    for act, report in registry["prototype_support"].items()
                },
                "active_development_jsonl_removed": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
