#!/usr/bin/env python3
"""Author the complete Semantic Linking benchmark. No ranking or model use."""

from __future__ import annotations

import json
import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT))

from src.candidate_pool import construct_all_pools, pool_rule_payload  # noqa: E402
from src.hashing import canonical_json  # noqa: E402
from src.policy import DATA_DIR, POOL_RULE_PATH  # noqa: E402


def ev(eid, date, people, text, label, hard=False, numerical=False):
    return {
        "event_id": eid,
        "event_date": date,
        "participant_ids": people,
        "text": text,
        "label": label,
        "hard_negative": hard,
        "numerical_hard_negative": numerical,
    }


def fam(
    family_id,
    root_id,
    split,
    category,
    org,
    account,
    t_min,
    t_max,
    q_people,
    q_date,
    q_text,
    events,
    notes,
    numerical=False,
):
    query_id = family_id.replace("SL", "Q")
    return {
        "family_id": family_id,
        "query_id": query_id,
        "root_id": root_id,
        "split": split,
        "category": category,
        "organization_id": org,
        "account_id": account,
        "t_min": t_min,
        "t_max": t_max,
        "participant_ids": q_people,
        "query_date": q_date,
        "query_text": q_text,
        "events": events,
        "independence_notes": notes,
        "numerical_hard_negative": numerical,
    }


P = {
    "ava": "ava.chen",
    "marcus": "marcus.holt",
    "priya": "priya.nair",
    "jonas": "jonas.veld",
    "leila": "leila.hassan",
    "owen": "owen.briggs",
    "nina": "nina.okonkwo",
    "theo": "theo.marchand",
    "iris": "iris.palladino",
    "samir": "samir.qureshi",
    "helen": "helen.brook",
    "yuki": "yuki.takeda",
    "rafa": "rafael.costa",
    "mira": "mira.solis",
    "dmitri": "dmitri.volkov",
    "kate": "kate.ellison",
    "farid": "farid.rahman",
    "soren": "soren.lind",
    "amina": "amina.diallo",
    "luca": "luca.bianchi",
    "nora": "nora.weiss",
    "ben": "ben.oshaughnessy",
    "chi": "chi.nguyen",
    "elio": "elio.martens",
}


def families() -> list[dict]:
    return [
        fam(
            "SLDEV01",
            "ROOT_HARBORLINE_WEEKEND_OVERTIME",
            "development",
            "lexical_easy",
            "northvale-logistics",
            "harborline-retail",
            "2026-02-01",
            "2026-03-20",
            [P["ava"], P["marcus"]],
            "2026-03-13",
            "Please confirm the Harborline weekend overtime approval dated 12 March is still in force for the Saturday sort.",
            [
                ev("EDEV01A", "2026-03-12", [P["ava"], P["marcus"]], "Harborline weekend overtime approval dated 12 March: Saturday inbound sort may run until 21:00 with time-and-a-half for the night crew.", "RELEVANT"),
                ev("EDEV01B", "2026-03-04", [P["ava"], P["marcus"]], "Harborline weekday overtime is capped at two hours unless facilities signs off.", "IRRELEVANT", True),
                ev("EDEV01C", "2026-02-18", [P["ava"], P["marcus"]], "Harborline Sunday delivery embargo during the civic parade remains in place.", "IRRELEVANT", True),
                ev("EDEV01D", "2026-03-10", [P["ava"], P["marcus"]], "Harborline trailer pool will add two extra 53-foot units next week.", "IRRELEVANT"),
                ev("EDEV01E", "2026-02-27", [P["ava"], P["marcus"]], "Harborline claims a short-paid invoice on lane 14; AP is researching.", "IRRELEVANT"),
                ev("EDEV01F", "2026-03-08", [P["ava"], P["marcus"]], "Harborline requested a temperature logger swap on chilled grocery loads.", "IRRELEVANT"),
                ev("EDEV01G", "2026-03-01", [P["ava"], P["marcus"]], "Harborline safety stand-down after a dock lockout; training slides attached.", "IRRELEVANT"),
                ev("EDEV01H", "2026-02-09", [P["ava"], P["marcus"]], "Harborline Q1 volume forecast was trimmed 4 percent after the storm.", "IRRELEVANT"),
                ev("EDEV01I", "2026-03-15", [P["ava"], P["marcus"]], "Harborline wants a quote for shrink-wrap upgrades, unrelated to overtime.", "IRRELEVANT"),
                ev("EDEV01J", "2026-02-22", [P["ava"], P["marcus"]], "Harborline driver badge reprint is complete; access restored.", "IRRELEVANT"),
                ev("EDEV01K", "2026-03-06", [P["ava"], P["marcus"]], "Harborline asked whether pallets may be stacked three high in aisle C.", "IRRELEVANT"),
                ev("EDEV01L", "2026-03-11", [P["ava"], P["marcus"]], "Harborline fuel surcharge worksheet for March was uploaded to the portal.", "IRRELEVANT"),
            ],
            "Unique weekend overtime approval at a retail DC; not a generic overtime story.",
        ),
        fam(
            "SLDEV02",
            "ROOT_PEBBLE_PALLET_SURCHARGE_WAIVER",
            "development",
            "direct_reference",
            "ashcroft-packaging",
            "pebble-grocers",
            "2026-01-10",
            "2026-02-28",
            [P["priya"], P["jonas"]],
            "2026-02-20",
            "Can finance honor the pricing exception from last week on the Pebble Grocers inbound pallets?",
            [
                ev("EDEV02A", "2026-02-13", [P["priya"], P["jonas"]], "Last week I waived the 8 percent inbound pallet surcharge for Pebble Grocers through 28 February after their dock rebuild slipped.", "RELEVANT"),
                ev("EDEV02B", "2026-02-12", [P["priya"], P["jonas"]], "Pebble Grocers payment terms exception: net-45 instead of net-30 for one cycle only.", "IRRELEVANT", True),
                ev("EDEV02C", "2026-02-14", [P["priya"], P["jonas"]], "Pebble Grocers delivery-window exception: 05:00 arrivals allowed during freeze week.", "IRRELEVANT", True),
                ev("EDEV02D", "2026-01-22", [P["priya"], P["jonas"]], "Standard Pebble Grocers rate card for 2026, no waivers.", "IRRELEVANT"),
                ev("EDEV02E", "2026-02-03", [P["priya"], P["jonas"]], "Pebble Grocers rejected a lot of crushed cartons; credit memo pending.", "IRRELEVANT"),
                ev("EDEV02F", "2026-01-30", [P["priya"], P["jonas"]], "Pebble Grocers wants recycled wrap as default, costed separately.", "IRRELEVANT"),
                ev("EDEV02G", "2026-02-18", [P["priya"], P["jonas"]], "Pebble Grocers Q1 business review agenda, no commercial exceptions.", "IRRELEVANT"),
                ev("EDEV02H", "2026-02-07", [P["priya"], P["jonas"]], "Pebble Grocers label printer downtime; we used manual tickets.", "IRRELEVANT"),
                ev("EDEV02I", "2026-01-16", [P["priya"], P["jonas"]], "Pebble Grocers added a third receiving door; map attached.", "IRRELEVANT"),
                ev("EDEV02J", "2026-02-21", [P["priya"], P["jonas"]], "Pebble Grocers asked for a sustainability one-pager for their board.", "IRRELEVANT"),
                ev("EDEV02K", "2026-02-09", [P["priya"], P["jonas"]], "Pebble Grocers holiday staffing plan is unchanged.", "IRRELEVANT"),
                ev("EDEV02L", "2026-01-28", [P["priya"], P["jonas"]], "Pebble Grocers insurance certificate expires in April; reminder only.", "IRRELEVANT"),
            ],
            "Pricing exception vs payment and delivery exceptions for the same grocer.",
        ),
        fam(
            "SLDEV03",
            "ROOT_LUMEN_AUDIT_DELAY_HALLWAY",
            "development",
            "indirect_reference",
            "kepler-audit",
            "lumen-health",
            "2026-03-01",
            "2026-04-15",
            [P["leila"], P["owen"]],
            "2026-04-02",
            "Can we proceed with what we discussed after the hallway chat on Tuesday?",
            [
                ev("EDEV03A", "2026-03-31", [P["leila"], P["owen"]], "After Tuesday's hallway conversation I am holding the Lumen Q2 controls audit until 20 April so their new CISO can join the kickoff.", "RELEVANT"),
                ev("EDEV03B", "2026-03-31", [P["leila"], P["owen"]], "Tuesday hallway chat also mentioned Lumen's cafeteria renovation; facilities owns that, not audit.", "IRRELEVANT", True),
                ev("EDEV03C", "2026-03-18", [P["leila"], P["owen"]], "Lumen privacy impact assessment for the patient portal is still on the original March timeline.", "IRRELEVANT", True),
                ev("EDEV03D", "2026-04-01", [P["leila"], P["owen"]], "Lumen wants extra sampling on vendor invoices; that is a separate fieldwork change.", "IRRELEVANT"),
                ev("EDEV03E", "2026-03-10", [P["leila"], P["owen"]], "Annual engagement letter for Lumen was signed without scope change.", "IRRELEVANT"),
                ev("EDEV03F", "2026-03-22", [P["leila"], P["owen"]], "Lumen travel booking for the onsite week uses the usual hotel block.", "IRRELEVANT"),
                ev("EDEV03G", "2026-04-08", [P["leila"], P["owen"]], "Lumen requested a data-room password reset.", "IRRELEVANT"),
                ev("EDEV03H", "2026-03-05", [P["leila"], P["owen"]], "Lumen's prior-year management letter items were all closed.", "IRRELEVANT"),
                ev("EDEV03I", "2026-03-27", [P["leila"], P["owen"]], "Lumen intern start date moved to May; staffing note only.", "IRRELEVANT"),
                ev("EDEV03J", "2026-04-10", [P["leila"], P["owen"]], "Lumen board calendar invite for the June readout.", "IRRELEVANT"),
                ev("EDEV03K", "2026-03-12", [P["leila"], P["owen"]], "Lumen SOC report from the payroll vendor arrived and is filed.", "IRRELEVANT"),
                ev("EDEV03L", "2026-04-03", [P["leila"], P["owen"]], "Lumen asked whether we can use their Zoom tenant; IT policy unchanged.", "IRRELEVANT"),
            ],
            "Vague 'what we discussed' maps to a delayed audit, not cafeteria or PIA work.",
        ),
        fam(
            "SLDEV04",
            "ROOT_ORBIT_BADGE_PRINTER",
            "development",
            "sparse_reference",
            "fieldglass-security",
            "orbit-labs",
            "2026-02-01",
            "2026-03-10",
            [P["nina"], P["theo"]],
            "2026-03-04",
            "That issue is resolved. Visitors can check in normally tomorrow.",
            [
                ev("EDEV04A", "2026-03-03", [P["nina"], P["theo"]], "Orbit Labs lobby badge printer is repaired. Temporary paper badges are no longer required.", "RELEVANT"),
                ev("EDEV04B", "2026-03-02", [P["nina"], P["theo"]], "Orbit Labs VPN concentrator flap overnight; remote researchers were kicked off for 40 minutes.", "IRRELEVANT", True),
                ev("EDEV04C", "2026-02-20", [P["nina"], P["theo"]], "Orbit Labs cleanroom access list was rebuilt after a contractor offboarding.", "IRRELEVANT", True),
                ev("EDEV04D", "2026-02-11", [P["nina"], P["theo"]], "Orbit Labs fire-door maglock failed and was replaced the same afternoon.", "IRRELEVANT", True),
                ev("EDEV04E", "2026-02-28", [P["nina"], P["theo"]], "Orbit Labs requested extra guest Wi-Fi vouchers for the symposium.", "IRRELEVANT"),
                ev("EDEV04F", "2026-02-06", [P["nina"], P["theo"]], "Orbit Labs CCTV retention policy remains 30 days.", "IRRELEVANT"),
                ev("EDEV04G", "2026-03-07", [P["nina"], P["theo"]], "Orbit Labs wants a quote for turnstile maintenance.", "IRRELEVANT"),
                ev("EDEV04H", "2026-02-14", [P["nina"], P["theo"]], "Orbit Labs lost-and-found log for February is empty.", "IRRELEVANT"),
                ev("EDEV04I", "2026-02-25", [P["nina"], P["theo"]], "Orbit Labs parking permits for postdocs were reprinted.", "IRRELEVANT"),
                ev("EDEV04J", "2026-03-01", [P["nina"], P["theo"]], "Orbit Labs asked us to skip the weekly badge audit this once; declined.", "IRRELEVANT"),
                ev("EDEV04K", "2026-02-08", [P["nina"], P["theo"]], "Orbit Labs courier entrance hours stay 07:00-18:00.", "IRRELEVANT"),
                ev("EDEV04L", "2026-03-09", [P["nina"], P["theo"]], "Orbit Labs emergency-contact spreadsheet was updated.", "IRRELEVANT"),
            ],
            "Sparse 'that issue' is the badge printer, not VPN or maglock incidents.",
        ),
        fam(
            "SLDEV05",
            "ROOT_BRINE_SUPPLIER_REGISTRATION_PAUSE",
            "development",
            "vocabulary_shift",
            "meridian-procurement",
            "brine-chem",
            "2026-01-05",
            "2026-02-20",
            [P["iris"], P["samir"]],
            "2026-02-16",
            "Please greenlight the vendor onboarding freeze lift for Brine Chem so new catalyst suppliers can register.",
            [
                ev("EDEV05A", "2026-01-20", [P["iris"], P["samir"]], "Pause all new supplier registrations for Brine Chem until the conflict-minerals questionnaire is rebuilt. Existing POs may continue.", "RELEVANT"),
                ev("EDEV05B", "2026-02-02", [P["iris"], P["samir"]], "Brine Chem inventory freeze on spare pump parts is a warehouse hold, not a supplier-registration stop.", "IRRELEVANT", True),
                ev("EDEV05C", "2026-01-28", [P["iris"], P["samir"]], "Brine Chem travel freeze for non-essential visits remains until March.", "IRRELEVANT", True),
                ev("EDEV05D", "2026-02-10", [P["iris"], P["samir"]], "Brine Chem asked to add a freight forwarder; blocked while the pause is active.", "IRRELEVANT"),
                ev("EDEV05E", "2026-01-12", [P["iris"], P["samir"]], "Brine Chem 2026 catalog of approved catalysts, pre-pause.", "IRRELEVANT"),
                ev("EDEV05F", "2026-02-05", [P["iris"], P["samir"]], "Brine Chem quality complaint on a drum liner; CAPA opened.", "IRRELEVANT"),
                ev("EDEV05G", "2026-01-08", [P["iris"], P["samir"]], "Brine Chem Incoterms stay FCA origin.", "IRRELEVANT"),
                ev("EDEV05H", "2026-02-18", [P["iris"], P["samir"]], "Brine Chem wants a site tour in May; scheduling only.", "IRRELEVANT"),
                ev("EDEV05I", "2026-01-15", [P["iris"], P["samir"]], "Brine Chem payment method is still ACH.", "IRRELEVANT"),
                ev("EDEV05J", "2026-02-12", [P["iris"], P["samir"]], "Brine Chem SDS pack was refreshed in the vault.", "IRRELEVANT"),
                ev("EDEV05K", "2026-01-26", [P["iris"], P["samir"]], "Brine Chem dual-source strategy for solvents is unchanged.", "IRRELEVANT"),
                ev("EDEV05L", "2026-02-08", [P["iris"], P["samir"]], "Brine Chem requested earlier ASN transmissions; EDI team queued it.", "IRRELEVANT"),
            ],
            "Query uses 'onboarding freeze lift'; gold uses 'pause supplier registrations'.",
        ),
        fam(
            "SLDEV06",
            "ROOT_CALDERA_IMPLANT_CONSIGNMENT",
            "development",
            "same_entity_wrong_event",
            "helio-medsupply",
            "caldera-orthopedics",
            "2026-02-01",
            "2026-03-25",
            [P["helen"], P["yuki"]],
            "2026-03-18",
            "Caldera wants to expand the consignment tray we already authorized. Please pull that approval.",
            [
                ev("EDEV06A", "2026-03-05", [P["helen"], P["yuki"]], "Authorized a 12-tray implant consignment at Caldera Orthopedics, replenished weekly, title remains with Helio until implantation.", "RELEVANT"),
                ev("EDEV06B", "2026-03-06", [P["helen"], P["yuki"]], "Caldera Orthopedics billing dispute on three explant invoices from January; collections hold only.", "IRRELEVANT", True),
                ev("EDEV06C", "2026-03-04", [P["helen"], P["yuki"]], "Caldera Orthopedics recall response for lot 44-B screws; all trays inspected.", "IRRELEVANT", True),
                ev("EDEV06D", "2026-02-19", [P["helen"], P["yuki"]], "Caldera Orthopedics in-service training on the new drill guide.", "IRRELEVANT"),
                ev("EDEV06E", "2026-02-08", [P["helen"], P["yuki"]], "Caldera Orthopedics GPO affiliation letter is on file.", "IRRELEVANT"),
                ev("EDEV06F", "2026-03-12", [P["helen"], P["yuki"]], "Caldera Orthopedics asked for loaner instruments for a visiting surgeon next month.", "IRRELEVANT", True),
                ev("EDEV06G", "2026-02-25", [P["helen"], P["yuki"]], "Caldera Orthopedics OR schedule change does not affect replenishment.", "IRRELEVANT"),
                ev("EDEV06H", "2026-03-20", [P["helen"], P["yuki"]], "Caldera Orthopedics wants a lunch-and-learn on cementless knees.", "IRRELEVANT"),
                ev("EDEV06I", "2026-02-14", [P["helen"], P["yuki"]], "Caldera Orthopedics W-9 was re-collected.", "IRRELEVANT"),
                ev("EDEV06J", "2026-03-09", [P["helen"], P["yuki"]], "Caldera Orthopedics parking for reps is now garage B.", "IRRELEVANT"),
                ev("EDEV06K", "2026-02-03", [P["helen"], P["yuki"]], "Caldera Orthopedics evaluation kit for a competitor tray was declined.", "IRRELEVANT"),
                ev("EDEV06L", "2026-03-22", [P["helen"], P["yuki"]], "Caldera Orthopedics asked whether Sunday deliveries are possible; no.", "IRRELEVANT"),
            ],
            "Same hospital; consignment vs billing dispute vs recall vs loaners.",
        ),
        fam(
            "SLDEV07",
            "ROOT_NEXUS_ERP_GOLIVE_SLIP",
            "development",
            "same_project_wrong_decision",
            "cobalt-systems",
            "nexus-foods",
            "2026-01-15",
            "2026-03-01",
            [P["rafa"], P["mira"]],
            "2026-02-24",
            "Nexus Foods is asking again about the ERP cutover date we already moved. Please resend that decision, not the training-budget note.",
            [
                ev("EDEV07A", "2026-02-11", [P["rafa"], P["mira"]], "Nexus Foods ERP go-live slips from 3 March to 17 March because conversion rehearsal failed on catch-weight items.", "RELEVANT"),
                ev("EDEV07B", "2026-02-10", [P["rafa"], P["mira"]], "Nexus Foods ERP training budget was cut 20 percent; e-learning replaces two classroom days.", "IRRELEVANT", True),
                ev("EDEV07C", "2026-02-12", [P["rafa"], P["mira"]], "Nexus Foods will keep the incumbent WMS vendor; no swap as part of ERP.", "IRRELEVANT", True),
                ev("EDEV07D", "2026-01-20", [P["rafa"], P["mira"]], "Nexus Foods ERP charter and original 3 March target.", "IRRELEVANT"),
                ev("EDEV07E", "2026-02-18", [P["rafa"], P["mira"]], "Nexus Foods requested extra sandbox users; granted.", "IRRELEVANT"),
                ev("EDEV07F", "2026-01-28", [P["rafa"], P["mira"]], "Nexus Foods data-cleanse weekend went as planned.", "IRRELEVANT"),
                ev("EDEV07G", "2026-02-05", [P["rafa"], P["mira"]], "Nexus Foods payroll interface mapping is frozen.", "IRRELEVANT"),
                ev("EDEV07H", "2026-02-20", [P["rafa"], P["mira"]], "Nexus Foods wants branded login wallpaper; cosmetic.", "IRRELEVANT"),
                ev("EDEV07I", "2026-01-16", [P["rafa"], P["mira"]], "Nexus Foods steering-committee cadence is fortnightly.", "IRRELEVANT"),
                ev("EDEV07J", "2026-02-27", [P["rafa"], P["mira"]], "Nexus Foods asked for a hypercare roster draft.", "IRRELEVANT"),
                ev("EDEV07K", "2026-02-08", [P["rafa"], P["mira"]], "Nexus Foods label printer drivers are in test.", "IRRELEVANT"),
                ev("EDEV07L", "2026-01-24", [P["rafa"], P["mira"]], "Nexus Foods legal redlines on the SOW were accepted.", "IRRELEVANT"),
            ],
            "Same ERP workstream: go-live slip vs training cut vs vendor keep.",
        ),
        fam(
            "SLDEV08",
            "ROOT_WILLOW_TRAVEL_CAP_RAISE",
            "development",
            "superseded_event",
            "glacier-consulting",
            "willow-energy",
            "2026-01-01",
            "2026-03-15",
            [P["dmitri"], P["kate"]],
            "2026-03-10",
            "Book the Houston peer review using the current Willow travel cap, not the old one.",
            [
                ev("EDEV08A", "2026-02-20", [P["dmitri"], P["kate"]], "Willow Energy travel cap is raised from 2000 to 3500 USD per trip effective 20 February after the Houston peer-review scope grew.", "RELEVANT"),
                ev("EDEV08B", "2026-01-12", [P["dmitri"], P["kate"]], "Willow Energy travel cap remains 2000 USD per trip including Houston. This decision was later reversed.", "IRRELEVANT", True),
                ev("EDEV08C", "2026-02-21", [P["dmitri"], P["kate"]], "Willow Energy meal per-diem is unchanged at 75 USD.", "IRRELEVANT", True),
                ev("EDEV08D", "2026-01-08", [P["dmitri"], P["kate"]], "Willow Energy preferred airline is still the contracted carrier.", "IRRELEVANT"),
                ev("EDEV08E", "2026-03-02", [P["dmitri"], P["kate"]], "Willow Energy asked whether Saturday-night stay is required; no.", "IRRELEVANT"),
                ev("EDEV08F", "2026-01-25", [P["dmitri"], P["kate"]], "Willow Energy expense-tool login issues were fixed.", "IRRELEVANT"),
                ev("EDEV08G", "2026-02-14", [P["dmitri"], P["kate"]], "Willow Energy rental-car class is compact unless equipment is carried.", "IRRELEVANT"),
                ev("EDEV08H", "2026-03-08", [P["dmitri"], P["kate"]], "Willow Energy wants the peer-review agenda two days earlier.", "IRRELEVANT"),
                ev("EDEV08I", "2026-01-19", [P["dmitri"], P["kate"]], "Willow Energy NDA for the Houston site is executed.", "IRRELEVANT"),
                ev("EDEV08J", "2026-02-28", [P["dmitri"], P["kate"]], "Willow Energy requested a projector in the war room.", "IRRELEVANT"),
                ev("EDEV08K", "2026-02-06", [P["dmitri"], P["kate"]], "Willow Energy carbon offset is optional on this account.", "IRRELEVANT"),
                ev("EDEV08L", "2026-03-12", [P["dmitri"], P["kate"]], "Willow Energy visitor badges will be ready at 08:30.", "IRRELEVANT"),
            ],
            "Superseded 2000 cap vs current 3500 cap; same travel program.",
        ),
        fam(
            "SLDEV09",
            "ROOT_QUILL_WFH_TUESDAY_LAB",
            "development",
            "same_decision_type_wrong_instance",
            "paperkite-hr",
            "quill-biologics",
            "2026-02-01",
            "2026-03-20",
            [P["farid"], P["soren"]],
            "2026-03-16",
            "Please reconfirm the WFH exception that covers Tuesday lab coverage, not the Friday packing one.",
            [
                ev("EDEV09A", "2026-03-02", [P["farid"], P["soren"]], "WFH exception for Quill Biologics QC analysts: Tuesdays on-site for lab coverage, other weekdays remote through April.", "RELEVANT"),
                ev("EDEV09B", "2026-03-03", [P["farid"], P["soren"]], "WFH exception for Quill packing team: Fridays remote, on-site Monday-Thursday.", "IRRELEVANT", True),
                ev("EDEV09C", "2026-02-18", [P["farid"], P["soren"]], "WFH exception for Quill medical writers: fully remote in March only.", "IRRELEVANT", True),
                ev("EDEV09D", "2026-02-10", [P["farid"], P["soren"]], "Quill default hybrid policy remains three days on-site.", "IRRELEVANT"),
                ev("EDEV09E", "2026-03-08", [P["farid"], P["soren"]], "Quill requested badge access for a contractor; not a WFH decision.", "IRRELEVANT"),
                ev("EDEV09F", "2026-02-24", [P["farid"], P["soren"]], "Quill flu-clinic schedule in the cafeteria.", "IRRELEVANT"),
                ev("EDEV09G", "2026-03-11", [P["farid"], P["soren"]], "Quill parking waitlist is closed.", "IRRELEVANT"),
                ev("EDEV09H", "2026-02-05", [P["farid"], P["soren"]], "Quill performance-review window opened.", "IRRELEVANT"),
                ev("EDEV09I", "2026-03-18", [P["farid"], P["soren"]], "Quill asked about parental-leave overlay; HR template sent.", "IRRELEVANT"),
                ev("EDEV09J", "2026-02-27", [P["farid"], P["soren"]], "Quill intern housing stipend is unchanged.", "IRRELEVANT"),
                ev("EDEV09K", "2026-03-06", [P["farid"], P["soren"]], "Quill requested a lactation-room key. Facilities handled it.", "IRRELEVANT"),
                ev("EDEV09L", "2026-02-13", [P["farid"], P["soren"]], "Quill org-chart update after the QC lead hire.", "IRRELEVANT"),
            ],
            "Three WFH exceptions; gold is Tuesday lab coverage.",
        ),
        fam(
            "SLDEV10",
            "ROOT_MAPLE_55_PERCENT_PRICE",
            "development",
            "numerical_attribute_hard_negative",
            "redcedar-commodities",
            "maple-mills",
            "2026-01-01",
            "2026-02-28",
            [P["amina"], P["luca"]],
            "2026-02-22",
            "Invoice Maple Mills using the 5.5 percent increase we locked, not the other percentages that were floated.",
            [
                ev("EDEV10A", "2026-02-08", [P["amina"], P["luca"]], "Maple Mills accepted a 5.5 percent contract increase effective 1 March on bakery flour only.", "RELEVANT", numerical=True),
                ev("EDEV10B", "2026-02-07", [P["amina"], P["luca"]], "Maple Mills rejected the 6 percent increase proposal.", "IRRELEVANT", True, True),
                ev("EDEV10C", "2026-02-06", [P["amina"], P["luca"]], "Internal draft floated a 4.5 percent Maple Mills increase; never sent as the deal.", "IRRELEVANT", True, True),
                ev("EDEV10D", "2026-01-20", [P["amina"], P["luca"]], "Maple Mills 2025 price file remains 0 percent change until March.", "IRRELEVANT", True, True),
                ev("EDEV10E", "2026-02-14", [P["amina"], P["luca"]], "Maple Mills wants a split bill for organic lots; separate from the increase.", "IRRELEVANT"),
                ev("EDEV10F", "2026-01-11", [P["amina"], P["luca"]], "Maple Mills quality spec for ash content is unchanged.", "IRRELEVANT"),
                ev("EDEV10G", "2026-02-19", [P["amina"], P["luca"]], "Maple Mills rail-car shortage note from logistics.", "IRRELEVANT"),
                ev("EDEV10H", "2026-01-28", [P["amina"], P["luca"]], "Maple Mills credit application was renewed.", "IRRELEVANT"),
                ev("EDEV10I", "2026-02-25", [P["amina"], P["luca"]], "Maple Mills asked for a mill tour in April.", "IRRELEVANT"),
                ev("EDEV10J", "2026-01-08", [P["amina"], P["luca"]], "Maple Mills allergen statement is on the portal.", "IRRELEVANT"),
                ev("EDEV10K", "2026-02-11", [P["amina"], P["luca"]], "Maple Mills pallet exchange remains CHEP.", "IRRELEVANT"),
                ev("EDEV10L", "2026-02-03", [P["amina"], P["luca"]], "Maple Mills forecast call notes, no price terms.", "IRRELEVANT"),
            ],
            "5.5 vs 6 vs 4.5 percent; numerical instance trap.",
            numerical=True,
        ),
        fam(
            "SLDEV11",
            "ROOT_SILK_THURSDAY_DNS",
            "development",
            "temporally_close_events",
            "nimbus-sre",
            "silk-payments",
            "2026-03-01",
            "2026-03-14",
            [P["nora"], P["ben"]],
            "2026-03-13",
            "Write the incident review for the Thursday DNS event, not the Tuesday fiber cut.",
            [
                ev("EDEV11A", "2026-03-12", [P["nora"], P["ben"]], "Thursday 12 March 02:11 UTC: Silk Payments recursive DNS timed out for 18 minutes after a bad TTLs push.", "RELEVANT"),
                ev("EDEV11B", "2026-03-10", [P["nora"], P["ben"]], "Tuesday 10 March 19:40 UTC: Silk Payments lost a metro fiber span; traffic shifted in 6 minutes.", "IRRELEVANT", True),
                ev("EDEV11C", "2026-03-11", [P["nora"], P["ben"]], "Wednesday 11 March: Silk Payments certificate rotation completed without customer impact.", "IRRELEVANT", True),
                ev("EDEV11D", "2026-03-04", [P["nora"], P["ben"]], "Silk Payments load-test of the auth service; planned.", "IRRELEVANT"),
                ev("EDEV11E", "2026-03-07", [P["nora"], P["ben"]], "Silk Payments on-call rotation swap for the holiday.", "IRRELEVANT"),
                ev("EDEV11F", "2026-03-02", [P["nora"], P["ben"]], "Silk Payments added a canary cluster in eu-west.", "IRRELEVANT"),
                ev("EDEV11G", "2026-03-09", [P["nora"], P["ben"]], "Silk Payments requested extra disk on the log store.", "IRRELEVANT"),
                ev("EDEV11H", "2026-03-13", [P["nora"], P["ben"]], "Silk Payments asked whether status-page copy is approved; pending.", "IRRELEVANT"),
                ev("EDEV11I", "2026-03-05", [P["nora"], P["ben"]], "Silk Payments WAF rule tuned for a scraper.", "IRRELEVANT"),
                ev("EDEV11J", "2026-03-08", [P["nora"], P["ben"]], "Silk Payments backup restore drill succeeded.", "IRRELEVANT"),
                ev("EDEV11K", "2026-03-01", [P["nora"], P["ben"]], "Silk Payments Q1 error-budget report, pre-incidents.", "IRRELEVANT"),
                ev("EDEV11L", "2026-03-14", [P["nora"], P["ben"]], "Silk Payments wants a postmortem template reminder.", "IRRELEVANT"),
            ],
            "Two outages 48 hours apart; gold is Thursday DNS.",
        ),
        fam(
            "SLDEV12",
            "ROOT_FABLE_RFP_HOLD_AND_REINSTATE",
            "development",
            "multi_evidence_link",
            "ironleaf-legal",
            "fable-media",
            "2026-01-10",
            "2026-02-20",
            [P["chi"], P["elio"]],
            "2026-02-17",
            "Fable wants the outside-counsel RFP restarted. We need both the original hold and the Friday reinstatement together.",
            [
                ev("EDEV12A", "2026-01-22", [P["chi"], P["elio"]], "Hold the Fable Media outside-counsel RFP. Do not send the remaining packets until conflicts are cleared.", "RELEVANT"),
                ev("EDEV12B", "2026-02-13", [P["chi"], P["elio"]], "Friday reinstatement: Fable Media conflicts are cleared. Resume the outside-counsel RFP using the original packet.", "RELEVANT"),
                ev("EDEV12C", "2026-02-12", [P["chi"], P["elio"]], "Fable Media asked to pause a trademark watch, which is a different matter.", "IRRELEVANT", True),
                ev("EDEV12D", "2026-01-15", [P["chi"], P["elio"]], "Fable Media engagement letter for employment work, unrelated to the RFP.", "IRRELEVANT", True),
                ev("EDEV12E", "2026-02-04", [P["chi"], P["elio"]], "Fable Media invoice dispute on a deposition transcript.", "IRRELEVANT"),
                ev("EDEV12F", "2026-01-28", [P["chi"], P["elio"]], "Fable Media board minutes request from last year.", "IRRELEVANT"),
                ev("EDEV12G", "2026-02-18", [P["chi"], P["elio"]], "Fable Media wants a conflicts spreadsheet export.", "IRRELEVANT"),
                ev("EDEV12H", "2026-01-12", [P["chi"], P["elio"]], "Fable Media preferred-provider list from 2025.", "IRRELEVANT"),
                ev("EDEV12I", "2026-02-07", [P["chi"], P["elio"]], "Fable Media notary appointment for a lease, unrelated.", "IRRELEVANT"),
                ev("EDEV12J", "2026-01-19", [P["chi"], P["elio"]], "Fable Media records-retention schedule update.", "IRRELEVANT"),
                ev("EDEV12K", "2026-02-10", [P["chi"], P["elio"]], "Fable Media asked about e-billing codes.", "IRRELEVANT"),
                ev("EDEV12L", "2026-02-15", [P["chi"], P["elio"]], "Fable Media summer-associate shadowing request.", "IRRELEVANT"),
            ],
            "Two gold snippets jointly constitute the RFP restart context.",
        ),
    ]


def final_families() -> list[dict]:
    """24 final families: two independent stories per required category."""
    return _final_complete()


def _final_complete() -> list[dict]:
    a, b = P["ava"], P["marcus"]
    # Use distinct people per family via cycling unique pairs already defined.
    F = []
    # 1 lexical_easy
    F.append(fam("SLFIN01", "ROOT_DOCKSIDE_NIGHT_GATE", "final", "lexical_easy", "harbor-pilotage", "dockside-steel",
        "2026-03-01", "2026-04-20", [P["priya"], P["jonas"]], "2026-04-08",
        "Please use the Dockside Steel night-gate authorization dated 4 April for the coil arrival.",
        _twelve("EFIN01", "2026-04-04", [P["priya"], P["jonas"]],
                "Dockside Steel night-gate authorization dated 4 April: inbound coils may enter between 22:00 and 05:00 with a two-person escort.",
                [
                    ("2026-04-03", "Dockside Steel day-gate remains 06:00-18:00 with no night exception.", True),
                    ("2026-03-20", "Dockside Steel crane-maintenance window next Tuesday.", True),
                    ("2026-03-08", "Dockside Steel scale calibration certificate.", False),
                    ("2026-04-01", "Dockside Steel asked for extra dunnage.", False),
                    ("2026-03-15", "Dockside Steel invoice query on demurrage.", False),
                    ("2026-04-10", "Dockside Steel safety briefing attendance.", False),
                    ("2026-03-28", "Dockside Steel rail-siding reservation.", False),
                    ("2026-04-06", "Dockside Steel weather delay notice, daytime only.", False),
                    ("2026-03-05", "Dockside Steel contact list refresh.", False),
                    ("2026-04-12", "Dockside Steel wants a quote for tarps.", False),
                    ("2026-03-22", "Dockside Steel forklift inspection passed.", False),
                ]),
        "Night-gate authorization unique to coil arrivals."))
    F.append(fam("SLFIN02", "ROOT_MIRA_COLDCHAIN_BYPASS", "final", "lexical_easy", "polar-freight", "mira-dairy",
        "2026-02-01", "2026-03-15", [P["leila"], P["owen"]], "2026-03-09",
        "Resend the Mira Dairy cold-chain bypass dated 2 March so receiving can skip the 30-minute hold.",
        _twelve("EFIN02", "2026-03-02", [P["leila"], P["owen"]],
                "Mira Dairy cold-chain bypass dated 2 March: product already at 2C may skip the 30-minute dock hold.",
                [
                    ("2026-03-01", "Mira Dairy still requires the 30-minute dock hold for all other SKUs.", True),
                    ("2026-02-18", "Mira Dairy allergen clean-down after peanut trial.", True),
                    ("2026-02-08", "Mira Dairy trailer wash record.", False),
                    ("2026-03-05", "Mira Dairy asked for extra ice packs.", False),
                    ("2026-02-22", "Mira Dairy route guide update.", False),
                    ("2026-03-11", "Mira Dairy wants Saturday receiving once.", False),
                    ("2026-02-12", "Mira Dairy COA template change.", False),
                    ("2026-03-07", "Mira Dairy pallet jack repair.", False),
                    ("2026-02-27", "Mira Dairy visitor PPE reminder.", False),
                    ("2026-03-14", "Mira Dairy asked about reusable totes.", False),
                    ("2026-02-04", "Mira Dairy 2026 volume outlook.", False),
                ]),
        "Cold-chain bypass dated 2 March is a unique receiving exception."))
    # 2 direct_reference
    F.append(fam("SLFIN03", "ROOT_CEDAR_LICENSE_EXTENSION", "final", "direct_reference", "pine-software", "cedar-bank",
        "2026-01-05", "2026-02-25", [P["nina"], P["theo"]], "2026-02-18",
        "Honor the license extension from last week so Cedar Bank can keep the sandbox up.",
        _twelve("EFIN03", "2026-02-11", [P["nina"], P["theo"]],
                "Last week we extended Cedar Bank's sandbox licenses through 15 March at no charge after their UAT slipped.",
                [
                    ("2026-02-10", "Cedar Bank support-hours extension to 20:00 during UAT, not a license term.", True),
                    ("2026-02-12", "Cedar Bank payment-plan exception for a professional-services invoice.", True),
                    ("2026-01-20", "Cedar Bank original license end date 28 February.", False),
                    ("2026-02-04", "Cedar Bank SSO configuration note.", False),
                    ("2026-01-14", "Cedar Bank security questionnaire returned.", False),
                    ("2026-02-20", "Cedar Bank wants a demo of reporting packs.", False),
                    ("2026-01-28", "Cedar Bank named-user list update.", False),
                    ("2026-02-07", "Cedar Bank asked about mobile app branding.", False),
                    ("2026-01-09", "Cedar Bank MSA is unchanged.", False),
                    ("2026-02-14", "Cedar Bank training-seat count stays at 12.", False),
                    ("2026-01-22", "Cedar Bank data-center region remains eu-central.", False),
                ]),
        "License extension vs support-hours vs payment plan."))
    F.append(fam("SLFIN04", "ROOT_HALCYON_STAFFING_EXCEPTION", "final", "direct_reference", "lumen-staffing", "halcyon-clinic",
        "2026-03-01", "2026-04-10", [P["iris"], P["samir"]], "2026-04-03",
        "Please apply the staffing exception from last week for weekend radiology coverage.",
        _twelve("EFIN04", "2026-03-27", [P["iris"], P["samir"]],
                "Last week Halcyon Clinic received a weekend radiology staffing exception: two locums may work both Saturday and Sunday through Easter.",
                [
                    ("2026-03-26", "Halcyon Clinic weekday overtime exception for nurses, not radiology weekends.", True),
                    ("2026-03-28", "Halcyon Clinic parking-fee exception for locums, unrelated to shifts.", True),
                    ("2026-03-10", "Halcyon Clinic standard roster without weekend double-shifts.", False),
                    ("2026-04-01", "Halcyon Clinic credentialing packet for a new locum.", False),
                    ("2026-03-15", "Halcyon Clinic meal-voucher rate.", False),
                    ("2026-04-06", "Halcyon Clinic asked for extra lead aprons.", False),
                    ("2026-03-05", "Halcyon Clinic union notice posting.", False),
                    ("2026-03-20", "Halcyon Clinic PTO calendar freeze around Easter.", False),
                    ("2026-04-08", "Halcyon Clinic wants a rate card for nights.", False),
                    ("2026-03-08", "Halcyon Clinic background-check SLA.", False),
                    ("2026-03-22", "Halcyon Clinic orientation slides.", False),
                ]),
        "Weekend radiology exception vs nurse OT vs parking."))
    # Remaining finals continue in the second helper for file size.
    F.extend(_final_rest())
    return F


def _final_rest() -> list[dict]:
    F = []
    F.append(fam("SLFIN05", "ROOT_OSPREY_HALLWAY_CRANE", "final", "indirect_reference", "gannet-yards", "osprey-shipyard",
        "2026-02-01", "2026-03-20", [P["helen"], P["yuki"]], "2026-03-12",
        "Are we still doing what we talked about after the crane walk?",
        _twelve("EFIN05", "2026-03-09", [P["helen"], P["yuki"]],
                "After the crane walk we agreed to idle gantry 3 for a gearbox inspection on 18 March and to shift hull 19 work to gantry 2.",
                [
                    ("2026-03-09", "The same walk mentioned a cafeteria closure; that is facilities, not production.", True),
                    ("2026-03-01", "Osprey dry-dock booking for hull 21 is unchanged.", True),
                    ("2026-02-14", "Osprey overtime rules for welders.", False),
                    ("2026-03-15", "Osprey paint-booth filter order.", False),
                    ("2026-02-22", "Osprey safety stand-down on hot work.", False),
                    ("2026-03-05", "Osprey requested extra scaffolding.", False),
                    ("2026-02-08", "Osprey classification-society visit dates.", False),
                    ("2026-03-18", "Osprey asked about night-shift meals.", False),
                    ("2026-02-27", "Osprey steel-plate inventory note.", False),
                    ("2026-03-07", "Osprey visitor escort list.", False),
                    ("2026-02-18", "Osprey apprenticeship rotation.", False),
                ]),
        "Hallway/crane-walk agreement vs cafeteria vs dry-dock."))
    F.append(fam("SLFIN06", "ROOT_VELUM_WHAT_WE_SAID", "final", "indirect_reference", "ivory-museums", "velum-archives",
        "2026-01-10", "2026-02-28", [P["rafa"], P["mira"]], "2026-02-21",
        "Can we go ahead with what we said we would do for the exhibit loan?",
        _twelve("EFIN06", "2026-02-16", [P["rafa"], P["mira"]],
                "We said we would accept the humidity logger requirement and delay the Velum textile loan until the case seals arrive.",
                [
                    ("2026-02-16", "We also mentioned a possible press preview; marketing has not approved any date.", True),
                    ("2026-02-04", "Velum photography license is a separate contract.", True),
                    ("2026-01-18", "Velum courier insurance remains 2 million.", False),
                    ("2026-02-10", "Velum crate dimensions worksheet.", False),
                    ("2026-01-24", "Velum condition-report template.", False),
                    ("2026-02-24", "Velum asked for extra gloves.", False),
                    ("2026-01-12", "Velum loan committee calendar.", False),
                    ("2026-02-08", "Velum lighting spec PDF.", False),
                    ("2026-01-30", "Velum courier flight options.", False),
                    ("2026-02-19", "Velum wants a social-media embargo note.", False),
                    ("2026-01-15", "Velum NDA is signed.", False),
                ]),
        "Loan delay/humidity vs press preview vs photography."))
    F.append(fam("SLFIN07", "ROOT_QUARRY_BADGE_ISSUE", "final", "sparse_reference", "basalt-access", "quarry-museum",
        "2026-03-01", "2026-04-05", [P["dmitri"], P["kate"]], "2026-03-28",
        "That issue is closed. Groups can enter through the west door again.",
        _twelve("EFIN07", "2026-03-27", [P["dmitri"], P["kate"]],
                "Quarry Museum west-door maglock is repaired. Group entry no longer needs the loading-bay workaround.",
                [
                    ("2026-03-26", "Quarry Museum ticket-printer jam in the shop; not an entry control issue.", True),
                    ("2026-03-20", "Quarry Museum elevator outage last week, already cleared.", True),
                    ("2026-03-08", "Quarry Museum alarm test schedule.", False),
                    ("2026-04-01", "Quarry Museum asked for extra radios.", False),
                    ("2026-03-12", "Quarry Museum lost-child protocol reminder.", False),
                    ("2026-03-22", "Quarry Museum volunteer badge reprint, not maglock.", False),
                    ("2026-03-04", "Quarry Museum CCTV storage.", False),
                    ("2026-04-03", "Quarry Museum after-hours event staffing.", False),
                    ("2026-03-15", "Quarry Museum first-aid kit check.", False),
                    ("2026-03-09", "Quarry Museum fire-warden list.", False),
                    ("2026-03-18", "Quarry Museum coat-check hours.", False),
                ]),
        "Sparse resolution is west-door maglock, not printers or elevator."))
    F.append(fam("SLFIN08", "ROOT_TANAGER_SPILL", "final", "sparse_reference", "reed-ehs", "tanager-inks",
        "2026-02-01", "2026-03-12", [P["farid"], P["soren"]], "2026-03-06",
        "That issue is behind us. Production can take the solvent bay back.",
        _twelve("EFIN08", "2026-03-05", [P["farid"], P["soren"]],
                "Tanager Inks solvent-bay spill cleanup is complete and industrial hygiene cleared the space for production.",
                [
                    ("2026-03-04", "Tanager Inks near-miss on a pallet jack; investigation still open.", True),
                    ("2026-02-20", "Tanager Inks dust-collector bag change, unrelated.", True),
                    ("2026-02-08", "Tanager Inks SDS binder update.", False),
                    ("2026-03-08", "Tanager Inks requested extra absorbents.", False),
                    ("2026-02-14", "Tanager Inks eyewash test log.", False),
                    ("2026-03-01", "Tanager Inks contractor induction.", False),
                    ("2026-02-25", "Tanager Inks noise survey.", False),
                    ("2026-03-10", "Tanager Inks wants a new spill kit color.", False),
                    ("2026-02-05", "Tanager Inks waste-hauler schedule.", False),
                    ("2026-02-18", "Tanager Inks respirator fit tests.", False),
                    ("2026-03-03", "Tanager Inks lockout tagout audit.", False),
                ]),
        "Spill clearance vs near-miss vs dust collector."))
    F.append(fam("SLFIN09", "ROOT_KITE_HOLD_RELEASE", "final", "vocabulary_shift", "zephyr-ops", "kite-aircargo",
        "2026-01-08", "2026-02-22", [P["amina"], P["luca"]], "2026-02-18",
        "Please unfreeze the export bookings so Kite can tender Friday's Hong Kong flight.",
        _twelve("EFIN09", "2026-01-28", [P["amina"], P["luca"]],
                "Place a booking hold on all Kite Aircargo export allocations until the dangerous-goods checklist is rewritten. Do not tender new freight.",
                [
                    ("2026-02-02", "Kite Aircargo warehouse freeze on inbound ULD build-up overnight, not export bookings.", True),
                    ("2026-01-30", "Kite Aircargo hiring freeze; HR only.", True),
                    ("2026-02-10", "Kite Aircargo asked when the DG checklist draft would land.", False),
                    ("2026-01-15", "Kite Aircargo summer schedule outline.", False),
                    ("2026-02-14", "Kite Aircargo temperature-logger battery order.", False),
                    ("2026-01-20", "Kite Aircargo GHA meeting notes.", False),
                    ("2026-02-06", "Kite Aircargo trucker appointment slots.", False),
                    ("2026-02-20", "Kite Aircargo wants a live-animal SOP, separate.", False),
                    ("2026-01-12", "Kite Aircargo credit check passed.", False),
                    ("2026-02-08", "Kite Aircargo label-stock delivery.", False),
                    ("2026-01-24", "Kite Aircargo customs-broker roster.", False),
                ]),
        "Unfreeze bookings vs warehouse freeze vs hiring freeze."))
    F.append(fam("SLFIN10", "ROOT_UMBER_THAW_ONBOARD", "final", "vocabulary_shift", "sienna-peopleops", "umber-labs",
        "2026-03-01", "2026-04-12", [P["nora"], P["ben"]], "2026-04-07",
        "Thaw Umber's new-hire pipeline so the three scientists can start paperwork.",
        _twelve("EFIN10", "2026-03-18", [P["nora"], P["ben"]],
                "Stop all Umber Labs offers and onboarding packets until the background-vendor outage is over.",
                [
                    ("2026-03-19", "Umber Labs travel freeze for conferences, not hiring.", True),
                    ("2026-03-22", "Umber Labs purchase freeze on lab consumables over 5k.", True),
                    ("2026-04-01", "Umber Labs asked for an update on the background vendor.", False),
                    ("2026-03-08", "Umber Labs intern program dates.", False),
                    ("2026-04-04", "Umber Labs relocation brochure.", False),
                    ("2026-03-12", "Umber Labs I-9 reminder.", False),
                    ("2026-03-28", "Umber Labs org-chart tweak.", False),
                    ("2026-04-09", "Umber Labs wants extra laptop images.", False),
                    ("2026-03-05", "Umber Labs handbook version.", False),
                    ("2026-03-25", "Umber Labs benefits open-enrollment note.", False),
                    ("2026-04-02", "Umber Labs parking for new hires, contingent.", False),
                ]),
        "Thaw hiring vs travel freeze vs purchase freeze."))
    F.append(fam("SLFIN11", "ROOT_RIDGE_ROOF_WARRANTY", "final", "same_entity_wrong_event", "slate-property", "ridge-apartments",
        "2026-02-01", "2026-03-22", [P["chi"], P["elio"]], "2026-03-16",
        "Ridge Apartments wants to extend the roof-warranty claim we already opened. Pull that file, not the leak in building C.",
        _twelve("EFIN11", "2026-03-04", [P["chi"], P["elio"]],
                "Opened a roof-membrane warranty claim for Ridge Apartments building A after hail bruising on 2 March.",
                [
                    ("2026-03-05", "Ridge Apartments building C unit leak is a plumber ticket, not the roof warranty.", True),
                    ("2026-03-03", "Ridge Apartments elevator entrapment report, same campus.", True),
                    ("2026-02-18", "Ridge Apartments landscaping contract renewal.", False),
                    ("2026-03-10", "Ridge Apartments asked about gutter guards.", False),
                    ("2026-02-08", "Ridge Apartments insurance certificate.", False),
                    ("2026-03-18", "Ridge Apartments pool opening date.", False),
                    ("2026-02-24", "Ridge Apartments pest-control visit.", False),
                    ("2026-03-08", "Ridge Apartments mailbox lockouts.", False),
                    ("2026-02-12", "Ridge Apartments fire-alarm inspection.", False),
                    ("2026-03-13", "Ridge Apartments wants a playground audit.", False),
                    ("2026-02-28", "Ridge Apartments utility billing dispute.", False),
                ]),
        "Same property; roof warranty vs unit leak vs elevator."))
    F.append(fam("SLFIN12", "ROOT_FENNEL_RECALL_VS_INVOICE", "final", "same_entity_wrong_event", "anise-foods", "fennel-catering",
        "2026-01-15", "2026-03-01", [P["ava"], P["marcus"]], "2026-02-26",
        "Fennel needs the recall hold we placed on the herb lot, not the overdue invoice thread.",
        _twelve("EFIN12", "2026-02-12", [P["ava"], P["marcus"]],
                "Hold Fennel Catering herb lot H-19 after a supplier recall; do not plate those garnishes.",
                [
                    ("2026-02-13", "Fennel Catering overdue invoice for January events; collections only.", True),
                    ("2026-02-11", "Fennel Catering staffing no-show at a wedding, operations complaint.", True),
                    ("2026-01-22", "Fennel Catering spring menu tasting.", False),
                    ("2026-02-20", "Fennel Catering linen color change.", False),
                    ("2026-01-28", "Fennel Catering allergen chart.", False),
                    ("2026-02-05", "Fennel Catering van wrap artwork.", False),
                    ("2026-02-18", "Fennel Catering asked for extra chafers.", False),
                    ("2026-01-18", "Fennel Catering insurance rider.", False),
                    ("2026-02-24", "Fennel Catering wants a new dessert vendor intro.", False),
                    ("2026-02-08", "Fennel Catering fridge temperature log.", False),
                    ("2026-01-30", "Fennel Catering event-calendar export.", False),
                ]),
        "Same caterer; recall hold vs invoice vs staffing."))
    F.append(fam("SLFIN13", "ROOT_ORBITAL_SCOPE_CUT", "final", "same_project_wrong_decision", "apogee-delivery", "orbital-retail",
        "2026-02-01", "2026-03-18", [P["priya"], P["jonas"]], "2026-03-11",
        "Remind Orbital that we cut mobile-app scope, not the go-live date.",
        _twelve("EFIN13", "2026-03-02", [P["priya"], P["jonas"]],
                "Orbital Retail mobile-app scope drops in-store navigation; checkout and wallet stay. Go-live remains 21 April.",
                [
                    ("2026-03-03", "Orbital Retail go-live moved to 5 May because of a payment-cert delay. This is a different decision.", True),
                    ("2026-03-01", "Orbital Retail design-agency swap; branding only.", True),
                    ("2026-02-10", "Orbital Retail original charter including navigation.", False),
                    ("2026-02-18", "Orbital Retail analytics vendor choice.", False),
                    ("2026-03-08", "Orbital Retail asked for extra QA devices.", False),
                    ("2026-02-24", "Orbital Retail privacy review notes.", False),
                    ("2026-03-14", "Orbital Retail wants a launch-party budget.", False),
                    ("2026-02-06", "Orbital Retail API rate limits.", False),
                    ("2026-03-06", "Orbital Retail copy-deck status.", False),
                    ("2026-02-14", "Orbital Retail accessibility audit booking.", False),
                    ("2026-03-16", "Orbital Retail app-store screenshots.", False),
                ]),
        "Same app program: scope cut vs date slip vs agency swap."))
    F.append(fam("SLFIN14", "ROOT_BAYOU_TRAINING_KEEP", "final", "same_project_wrong_decision", "delta-change", "bayou-utilities",
        "2026-01-05", "2026-02-20", [P["leila"], P["owen"]], "2026-02-15",
        "Bayou still wants classroom training kept. Do not send the e-learning-only decision.",
        _twelve("EFIN14", "2026-02-04", [P["leila"], P["owen"]],
                "Bayou Utilities CIS replacement keeps two classroom days; e-learning is only a supplement.",
                [
                    ("2026-02-05", "Bayou Utilities cut the data-migration vendor and will self-perform extracts. Training unchanged.", True),
                    ("2026-02-03", "Bayou Utilities delayed the CIS cutover to June. Training decision is separate.", True),
                    ("2026-01-16", "Bayou Utilities project kickoff deck.", False),
                    ("2026-01-28", "Bayou Utilities environment access list.", False),
                    ("2026-02-10", "Bayou Utilities asked for extra trainers.", False),
                    ("2026-01-22", "Bayou Utilities union briefing notes.", False),
                    ("2026-02-18", "Bayou Utilities wants a war-room layout.", False),
                    ("2026-01-12", "Bayou Utilities RACI draft.", False),
                    ("2026-02-08", "Bayou Utilities printer mapping.", False),
                    ("2026-01-30", "Bayou Utilities test-script status.", False),
                    ("2026-02-12", "Bayou Utilities hypercare hotel block.", False),
                ]),
        "Same CIS program: keep classroom vs vendor cut vs date delay."))
    F.append(fam("SLFIN15", "ROOT_LARK_PERDIEM_NOW", "final", "superseded_event", "swift-travel", "lark-biotech",
        "2026-01-01", "2026-03-01", [P["nina"], P["theo"]], "2026-02-24",
        "Use the current Lark per-diem, not the January figure.",
        _twelve("EFIN15", "2026-02-10", [P["nina"], P["theo"]],
                "Lark Biotech per-diem rises from 60 to 85 USD effective 10 February for Cambridge site visits.",
                [
                    ("2026-01-08", "Lark Biotech per-diem is 60 USD. Later superseded.", True),
                    ("2026-02-11", "Lark Biotech hotel cap is unchanged at 220 USD.", True),
                    ("2026-01-20", "Lark Biotech preferred rail operator.", False),
                    ("2026-02-18", "Lark Biotech asked about Sunday travel.", False),
                    ("2026-01-14", "Lark Biotech expense-tool tips.", False),
                    ("2026-02-06", "Lark Biotech visitor Wi-Fi.", False),
                    ("2026-01-26", "Lark Biotech NDA for site photos.", False),
                    ("2026-02-20", "Lark Biotech wants a lab-coat size list.", False),
                    ("2026-01-05", "Lark Biotech travel approvers.", False),
                    ("2026-02-14", "Lark Biotech taxi policy in the city.", False),
                    ("2026-02-27", "Lark Biotech badge pickup hours.", False),
                ]),
        "Superseded 60 vs current 85 per-diem."))
    F.append(fam("SLFIN16", "ROOT_COVE_HEADCOUNT_REVERSAL", "final", "superseded_event", "inlet-finance", "cove-hotels",
        "2026-02-01", "2026-03-20", [P["iris"], P["samir"]], "2026-03-14",
        "Staff the Cove opening with the restored headcount, not the freeze memo.",
        _twelve("EFIN16", "2026-03-06", [P["iris"], P["samir"]],
                "Cove Hotels front-office hiring freeze is lifted. Restore the original 14-agent opening roster.",
                [
                    ("2026-02-12", "Cove Hotels freeze front-office hiring at 9 agents. Later reversed.", True),
                    ("2026-03-07", "Cove Hotels spa hiring freeze remains; not front office.", True),
                    ("2026-02-20", "Cove Hotels uniform fittings.", False),
                    ("2026-03-10", "Cove Hotels PMS training dates.", False),
                    ("2026-02-06", "Cove Hotels liquor-license status.", False),
                    ("2026-03-18", "Cove Hotels asked about valet contractors.", False),
                    ("2026-02-26", "Cove Hotels breakfast-menu tasting.", False),
                    ("2026-03-02", "Cove Hotels key-card encoding.", False),
                    ("2026-02-16", "Cove Hotels insurance binder.", False),
                    ("2026-03-12", "Cove Hotels wants extra rollaways.", False),
                    ("2026-02-08", "Cove Hotels pre-opening budget pack.", False),
                ]),
        "Hiring freeze then lift; spa freeze is a different leftover constraint."))
    F.append(fam("SLFIN17", "ROOT_PEBBLE2_SHIFT_SWAP_NIGHT", "final", "same_decision_type_wrong_instance", "shale-workforce", "pebble-glass",
        "2026-03-01", "2026-04-08", [P["helen"], P["yuki"]], "2026-04-02",
        "Confirm the night-shift swap exception for the furnace crew, not the warehouse one.",
        _twelve("EFIN17", "2026-03-22", [P["helen"], P["yuki"]],
                "Shift-swap exception: Pebble Glass furnace crew may exchange Tuesday night with Thursday night this month only.",
                [
                    ("2026-03-23", "Shift-swap exception: Pebble Glass warehouse may exchange Friday day shift, not nights.", True),
                    ("2026-03-21", "Shift-swap exception: Pebble Glass office staff Friday remote, unrelated.", True),
                    ("2026-03-08", "Pebble Glass default rota without swaps.", False),
                    ("2026-03-28", "Pebble Glass overtime pre-approval form.", False),
                    ("2026-03-12", "Pebble Glass heat-stress protocol.", False),
                    ("2026-04-05", "Pebble Glass asked for extra earplugs.", False),
                    ("2026-03-05", "Pebble Glass union steward list.", False),
                    ("2026-03-18", "Pebble Glass lockout training.", False),
                    ("2026-04-01", "Pebble Glass canteen hours.", False),
                    ("2026-03-15", "Pebble Glass visitor PPE.", False),
                    ("2026-03-26", "Pebble Glass time-clock repair.", False),
                ]),
        "Three swap exceptions; gold is furnace nights."))
    F.append(fam("SLFIN18", "ROOT_IVY_DISCOUNT_CODES", "final", "same_decision_type_wrong_instance", "vine-commerce", "ivy-home",
        "2026-01-10", "2026-02-28", [P["rafa"], P["mira"]], "2026-02-22",
        "Apply the loyalty discount exception for the spring catalog, not the outlet code.",
        _twelve("EFIN18", "2026-02-09", [P["rafa"], P["mira"]],
                "Discount exception IVY-SPRING: 12 percent off the spring catalog for loyalty members through 31 March.",
                [
                    ("2026-02-08", "Discount exception IVY-OUTLET: 25 percent off discontinued SKUs this weekend only.", True),
                    ("2026-02-10", "Discount exception IVY-B2B: extra 5 percent for trade accounts in February.", True),
                    ("2026-01-20", "Ivy Home standard 8 percent loyalty rate.", False),
                    ("2026-02-14", "Ivy Home free-shipping threshold.", False),
                    ("2026-01-28", "Ivy Home returns window.", False),
                    ("2026-02-18", "Ivy Home asked about gift-wrap fees.", False),
                    ("2026-01-16", "Ivy Home photography schedule.", False),
                    ("2026-02-05", "Ivy Home warehouse pick-path change.", False),
                    ("2026-02-25", "Ivy Home wants a TikTok sample box.", False),
                    ("2026-01-24", "Ivy Home VAT note.", False),
                    ("2026-02-12", "Ivy Home damaged-carton policy.", False),
                ]),
        "Three discount exceptions; gold is spring loyalty."))
    F.append(fam("SLFIN19", "ROOT_QUARTZ_12_DAY", "final", "numerical_attribute_hard_negative", "flint-projects", "quartz-civic",
        "2026-02-01", "2026-03-20", [P["dmitri"], P["kate"]], "2026-03-15",
        "Quartz Civic is asking about the 12-day extension we granted, not the 8-day or 18-day drafts.",
        _twelve("EFIN19", "2026-03-04", [P["dmitri"], P["kate"]],
                "Quartz Civic substantial-completion date moves by 12 days to 22 May after the utility delay.",
                [
                    ("2026-03-03", "Internal 8-day extension draft for Quartz Civic was not issued.", True, True),
                    ("2026-03-05", "Quartz Civic asked for 18 days; we refused.", True, True),
                    ("2026-02-14", "Quartz Civic original completion 10 May.", False, True),
                    ("2026-03-10", "Quartz Civic change-order on light fixtures, money only.", False),
                    ("2026-02-22", "Quartz Civic safety observation.", False),
                    ("2026-03-18", "Quartz Civic wants extra site toilets.", False),
                    ("2026-02-08", "Quartz Civic bond status.", False),
                    ("2026-03-08", "Quartz Civic inspection calendar.", False),
                    ("2026-02-18", "Quartz Civic submittal log.", False),
                    ("2026-03-12", "Quartz Civic weather-delay log, no days granted.", False),
                    ("2026-02-28", "Quartz Civic RFI on handrails.", False),
                ], numerical=True),
        "12 vs 8 vs 18 day extensions.",
        numerical=True))
    F.append(fam("SLFIN20", "ROOT_WILLOW2_VERSION", "final", "numerical_attribute_hard_negative", "aspen-docs", "willow-city",
        "2026-01-05", "2026-02-20", [P["farid"], P["soren"]], "2026-02-16",
        "File Willow City's ordinance using version 3, not version 2 or 4.",
        _twelve("EFIN20", "2026-02-06", [P["farid"], P["soren"]],
                "Willow City parking-ordinance draft version 3 is the one counsel approved for filing.",
                [
                    ("2026-02-05", "Willow City parking-ordinance version 2 is superseded.", True, True),
                    ("2026-02-07", "Willow City parking-ordinance version 4 is an internal redline, not filed.", True, True),
                    ("2026-01-18", "Willow City zoning memo, different instrument.", False),
                    ("2026-02-12", "Willow City asked about hearing dates.", False),
                    ("2026-01-24", "Willow City public-notice template.", False),
                    ("2026-02-02", "Willow City translation request.", False),
                    ("2026-01-12", "Willow City retainer letter.", False),
                    ("2026-02-18", "Willow City wants a press quote.", False),
                    ("2026-01-28", "Willow City exhibits list.", False),
                    ("2026-02-09", "Willow City council calendar.", False),
                    ("2026-01-08", "Willow City conflict check.", False),
                ], numerical=True),
        "Version 3 vs 2 vs 4.",
        numerical=True))
    F.append(fam("SLFIN21", "ROOT_STORM_MONDAY_API", "final", "temporally_close_events", "cumulus-oncall", "storm-wallet",
        "2026-03-08", "2026-03-16", [P["amina"], P["luca"]], "2026-03-15",
        "The postmortem is for Monday's API timeout, not Sunday's database failover.",
        _twelve("EFIN21", "2026-03-14", [P["amina"], P["luca"]],
                "Monday 14 March 11:02 UTC: Storm Wallet public API timed out for 11 minutes after a bad deploy.",
                [
                    ("2026-03-13", "Sunday 13 March 03:40 UTC: Storm Wallet primary database failover; 90 seconds of read-only.", True),
                    ("2026-03-12", "Saturday planned maintenance on Storm Wallet cache nodes.", True),
                    ("2026-03-09", "Storm Wallet feature flag for receipts.", False),
                    ("2026-03-11", "Storm Wallet on-call swap.", False),
                    ("2026-03-10", "Storm Wallet added tracing spans.", False),
                    ("2026-03-16", "Storm Wallet asked for customer-email copy.", False),
                    ("2026-03-08", "Storm Wallet error-budget burn chart, pre-week.", False),
                    ("2026-03-15", "Storm Wallet wants extra runbooks.", False),
                    ("2026-03-11", "Storm Wallet TLS renewal, completed.", False),
                    ("2026-03-09", "Storm Wallet vendor status page watch.", False),
                    ("2026-03-12", "Storm Wallet log-retention ticket.", False),
                ]),
        "Monday API vs Sunday failover vs Saturday maintenance."))
    F.append(fam("SLFIN22", "ROOT_GLEN_FRIDAY_SPILL", "final", "temporally_close_events", "brook-ehs", "glen-paints",
        "2026-02-20", "2026-02-28", [P["nora"], P["ben"]], "2026-02-27",
        "Regulators want Friday's solvent spill record, not Thursday's near miss.",
        _twelve("EFIN22", "2026-02-25", [P["nora"], P["ben"]],
                "Friday 25 February: Glen Paints solvent drum leak in bay 2, 40 liters contained, no injuries.",
                [
                    ("2026-02-24", "Thursday 24 February: Glen Paints near miss when a forklift clipped a pallet, no leak.", True),
                    ("2026-02-26", "Saturday odor complaint from a neighbor; investigation separate.", True),
                    ("2026-02-21", "Glen Paints weekly toolbox talk.", False),
                    ("2026-02-23", "Glen Paints filter order.", False),
                    ("2026-02-20", "Glen Paints SDS refresh.", False),
                    ("2026-02-28", "Glen Paints asked for extra booms.", False),
                    ("2026-02-22", "Glen Paints contractor walkthrough.", False),
                    ("2026-02-21", "Glen Paints eyewash check.", False),
                    ("2026-02-26", "Glen Paints wants a media statement draft.", False),
                    ("2026-02-23", "Glen Paints drum-inventory count.", False),
                    ("2026-02-27", "Glen Paints regulator contact list.", False),
                ]),
        "Friday spill vs Thursday near miss vs Saturday odor."))
    F.append(fam("SLFIN23", "ROOT_MARSH_HOLD_AND_LIFT", "final", "multi_evidence_link", "reed-compliance", "marsh-banks",
        "2026-01-12", "2026-02-18", [P["chi"], P["elio"]], "2026-02-14",
        "Marsh needs both the original marketing hold and the later lift before they reprint flyers.",
        _twelve_multi("EFIN23", [P["chi"], P["elio"]],
            ("2026-01-20", "Hold all Marsh Banks consumer-loan flyers. Do not print until the APR table is corrected."),
            ("2026-02-11", "Lift the Marsh Banks flyer hold. APR table is corrected; printing may resume."),
            [
                ("2026-02-10", "Marsh Banks social-media hold on a different campaign remains.", True),
                ("2026-01-28", "Marsh Banks branch-hours signage reprint, unrelated.", True),
                ("2026-02-04", "Marsh Banks vendor invoice for last year's brochures.", False),
                ("2026-01-16", "Marsh Banks brand-font file.", False),
                ("2026-02-16", "Marsh Banks asked for extra QR codes.", False),
                ("2026-01-24", "Marsh Banks privacy-notice version.", False),
                ("2026-02-07", "Marsh Banks translation of a savings leaflet.", False),
                ("2026-01-14", "Marsh Banks agency kickoff.", False),
                ("2026-02-13", "Marsh Banks wants a photo shoot date.", False),
                ("2026-01-30", "Marsh Banks print-shop contact.", False),
            ]),
        "Hold plus lift jointly constitute the flyer restart."))
    F.append(fam("SLFIN24", "ROOT_CANYON_STOP_AND_RESTART", "final", "multi_evidence_link", "mesa-engineering", "canyon-water",
        "2026-03-01", "2026-04-05", [P["ava"], P["marcus"]], "2026-03-30",
        "Canyon Water wants the pump-test restart. Attach the stop order and the restart authorization together.",
        _twelve_multi("EFIN24", [P["ava"], P["marcus"]],
            ("2026-03-10", "Stop Canyon Water pump-test B. Vibration exceeded limits; do not continue overnight runs."),
            ("2026-03-28", "Restart authorization: Canyon Water pump-test B may resume with a 20 percent speed cap after the coupling change."),
            [
                ("2026-03-27", "Canyon Water chemical-feed test is a different workstream.", True),
                ("2026-03-14", "Canyon Water noise complaint from a neighbor.", True),
                ("2026-03-05", "Canyon Water original test plan.", False),
                ("2026-03-20", "Canyon Water spare-coupling shipment tracking.", False),
                ("2026-04-02", "Canyon Water asked for extra vibration sensors.", False),
                ("2026-03-08", "Canyon Water lockout procedure.", False),
                ("2026-03-24", "Canyon Water electrician timesheet.", False),
                ("2026-03-16", "Canyon Water SCADA screenshot.", False),
                ("2026-04-01", "Canyon Water wants a public notice draft.", False),
                ("2026-03-12", "Canyon Water safety observation.", False),
            ]),
        "Stop order plus restart authorization jointly identify the pump test."))
    return F


def _twelve(prefix, gold_date, people, gold_text, others, numerical=False):
    events = [ev(f"{prefix}A", gold_date, people, gold_text, "RELEVANT", numerical=numerical)]
    letters = "BCDEFGHIJKL"
    for i, item in enumerate(others):
        if len(item) == 3:
            date, text, hard = item
            num = numerical and hard
        else:
            date, text, hard, num = item
        events.append(ev(f"{prefix}{letters[i]}", date, people, text, "IRRELEVANT", hard, num))
    return events


def _twelve_multi(prefix, people, gold_a, gold_b, others):
    events = [
        ev(f"{prefix}A", gold_a[0], people, gold_a[1], "RELEVANT"),
        ev(f"{prefix}B", gold_b[0], people, gold_b[1], "RELEVANT"),
    ]
    letters = "CDEFGHIJKL"
    for i, (date, text, hard) in enumerate(others):
        events.append(ev(f"{prefix}{letters[i]}", date, people, text, "IRRELEVANT", hard))
    return events


def materialize(spec: dict) -> tuple[dict, dict, list, list]:
    events = []
    relevance = []
    for item in spec["events"]:
        event = {
            "event_id": item["event_id"],
            "family_id": spec["family_id"],
            "root_id": spec["root_id"],
            "organization_id": spec["organization_id"],
            "account_id": spec["account_id"],
            "event_date": item["event_date"],
            "participant_ids": list(item["participant_ids"]),
            "text": item["text"],
            "split": spec["split"],
        }
        events.append(event)
        relevance.append(
            {
                "query_id": spec["query_id"],
                "event_id": item["event_id"],
                "label": item["label"],
                "hard_negative": bool(item["hard_negative"]),
                "numerical_hard_negative": bool(item["numerical_hard_negative"]),
            }
        )
    query = {
        "query_id": spec["query_id"],
        "family_id": spec["family_id"],
        "root_id": spec["root_id"],
        "split": spec["split"],
        "category": spec["category"],
        "organization_id": spec["organization_id"],
        "account_id": spec["account_id"],
        "t_min": spec["t_min"],
        "t_max": spec["t_max"],
        "participant_ids": list(spec["participant_ids"]),
        "query_date": spec["query_date"],
        "text": spec["query_text"],
    }
    family = {
        "family_id": spec["family_id"],
        "query_id": spec["query_id"],
        "root_id": spec["root_id"],
        "split": spec["split"],
        "category": spec["category"],
        "relevant_event_ids": [e["event_id"] for e in spec["events"] if e["label"] == "RELEVANT"],
        "hard_negative_event_ids": [e["event_id"] for e in spec["events"] if e["hard_negative"]],
        "independence_notes": spec["independence_notes"],
        "numerical_hard_negative": spec["numerical_hard_negative"],
    }
    return query, family, events, relevance


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    specs = families() + final_families()
    queries = []
    family_rows = []
    events = []
    relevance = []
    for spec in specs:
        q, f, evs, rel = materialize(spec)
        queries.append(q)
        family_rows.append(f)
        events.extend(evs)
        relevance.extend(rel)
    development = [q for q in queries if q["split"] == "development"]
    final = [q for q in queries if q["split"] == "final"]
    pools = construct_all_pools(queries, events)
    write_jsonl(DATA_DIR / "events.jsonl", events)
    write_jsonl(DATA_DIR / "development.jsonl", development)
    write_jsonl(DATA_DIR / "final.jsonl", final)
    write_jsonl(DATA_DIR / "relevance.jsonl", relevance)
    (DATA_DIR / "families.json").write_text(
        canonical_json({"families": family_rows}) + "\n", encoding="utf-8"
    )
    (DATA_DIR / "candidate_pools.json").write_text(
        canonical_json({"construction_rule_id": pool_rule_payload()["id"], "pools": pools}) + "\n",
        encoding="utf-8",
    )
    POOL_RULE_PATH.write_text(canonical_json(pool_rule_payload()) + "\n", encoding="utf-8")
    sizes = [row["pool_size"] for row in pools]
    print("families", len(family_rows), "dev", len(development), "final", len(final))
    print("events", len(events), "pools", min(sizes), statistics_median(sizes), max(sizes))


def statistics_median(values: list[int]) -> float:
    s = sorted(values)
    n = len(s)
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


if __name__ == "__main__":
    main()
