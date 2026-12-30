#!/usr/bin/env python3
"""Author the Evidence Retrieval v1 benchmark.

This file is the authorship record. JSONL outputs are the frozen artifacts.
Run before any BM25 or embedding scoring.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from hashing import canonical_json  # noqa: E402

# (doc_id, root_id, text)
CORPUS: list[tuple[str, str, str]] = []
QUERIES: list[dict[str, str]] = []
RELEVANCE: list[dict[str, object]] = []
FAMILIES: list[dict[str, object]] = []


def doc(doc_id: str, root_id: str, text: str) -> str:
    CORPUS.append((doc_id, root_id, text))
    return doc_id


def family(
    *,
    query_id: str,
    family_id: str,
    root_id: str,
    split: str,
    category: str,
    text: str,
    relevant: list[str],
    hard_negatives: list[str],
    ambiguous: list[str] | None = None,
    independence_notes: str,
    hard_negative_pattern: str,
) -> None:
    QUERIES.append(
        {
            "query_id": query_id,
            "family_id": family_id,
            "root_id": root_id,
            "split": split,
            "category": category,
            "text": text,
            "authored_before_scoring": True,
        }
    )
    FAMILIES.append(
        {
            "family_id": family_id,
            "query_id": query_id,
            "root_id": root_id,
            "split": split,
            "category": category,
            "relevant_doc_ids": relevant,
            "hard_negative_doc_ids": hard_negatives,
            "ambiguous_doc_ids": ambiguous or [],
            "hard_negative_pattern": hard_negative_pattern,
            "independence_notes": independence_notes,
        }
    )
    for doc_id in relevant:
        RELEVANCE.append(
            {
                "query_id": query_id,
                "doc_id": doc_id,
                "label": "RELEVANT",
                "hard_negative": False,
            }
        )
    for doc_id in hard_negatives:
        RELEVANCE.append(
            {
                "query_id": query_id,
                "doc_id": doc_id,
                "label": "IRRELEVANT",
                "hard_negative": True,
            }
        )
    for doc_id in ambiguous or []:
        RELEVANCE.append(
            {
                "query_id": query_id,
                "doc_id": doc_id,
                "label": "AMBIGUOUS",
                "hard_negative": False,
            }
        )


def build() -> None:
    # ----- DEVELOPMENT -----
    # ERD01 lexical_easy
    c001 = doc("C001", "ROOT_NORTHWIND_PO4412", "Northwind invoice INV-8821 against PO-4412 remains unpaid at $18,400. I asked AP to escalate yesterday.")
    c002 = doc("C002", "ROOT_NORTHWIND_PO4412", "Northwind PO-3381 for the March bearings was paid last week. That file is closed.")
    c003 = doc("C003", "ROOT_NORTHWIND_PO4412", "Helix Labs invoice HL-904 is 45 days past due at $12,200. Different vendor from Northwind.")
    c004 = doc("C004", "ROOT_NORTHWIND_PO4412", "Reminder: Friday close is 16:00 because of the board pre-read. Unrelated to collections.")
    family(
        query_id="QDEV01",
        family_id="ERD01_northwind_po4412_arrears",
        root_id="ROOT_NORTHWIND_PO4412",
        split="development",
        category="lexical_easy",
        text="Priya, Northwind still hasn't paid PO-4412. Please chase the $18,400 arrears before Friday close.",
        relevant=[c001],
        hard_negatives=[c002, c003, c004],
        independence_notes="Collections on a named PO/amount. Not reused elsewhere.",
        hard_negative_pattern="same vendor different PO; different vendor arrears; shared Friday-close vocabulary",
    )

    # ERD02 paraphrase
    c005 = doc("C005", "ROOT_14TH_STREET_LEASE", "The 14th Street workspace agreement expires 30 September. Please confirm whether we renew for another 24 months at the current rent.")
    c006 = doc("C006", "ROOT_14TH_STREET_LEASE", "The Newark warehouse lease is up in November. Operations wants two more years there.")
    c007 = doc("C007", "ROOT_14TH_STREET_LEASE", "Echo Booth asked to extend their recording-equipment rental through the holiday season.")
    c008 = doc("C008", "ROOT_14TH_STREET_LEASE", "The landlord insurance certificate for the parking lot is due next week. Not a term decision.")
    family(
        query_id="QDEV02",
        family_id="ERD02_downtown_studio_lease",
        root_id="ROOT_14TH_STREET_LEASE",
        split="development",
        category="paraphrase",
        text="We need to extend the downtown studio lease. The current term ends in September and the landlord wants a decision.",
        relevant=[c005],
        hard_negatives=[c006, c007, c008],
        independence_notes="Commercial real-estate renewal phrased without the street name in the query.",
        hard_negative_pattern="different site lease; studio-as-vendor rental; landlord paperwork",
    )

    # ERD03 vocabulary_shift
    c009 = doc("C009", "ROOT_HELIOS_BALTIC_VENDOR", "Legal signed off on Helios Baltic as the approved vendor for the Q4 component buy. Purchasing may issue the first PO.")
    c010 = doc("C010", "ROOT_HELIOS_BALTIC_VENDOR", "Marketing got a greenlight to run the autumn campaign in the Baltic states. This is advertising, not a supplier.")
    c011 = doc("C011", "ROOT_HELIOS_BALTIC_VENDOR", "The Baltic ferry strike is delaying inbound cartons. Logistics only; no vendor decision.")
    c012 = doc("C012", "ROOT_HELIOS_BALTIC_VENDOR", "Legal signed the NDA with Polar Light GmbH. Different European party, not Helios Baltic.")
    family(
        query_id="QDEV03",
        family_id="ERD03_baltic_supplier_greenlight",
        root_id="ROOT_HELIOS_BALTIC_VENDOR",
        split="development",
        category="vocabulary_shift",
        text="Greenlight arrived from legal on the Baltic supplier. We can start onboarding.",
        relevant=[c009],
        hard_negatives=[c010, c011, c012],
        independence_notes="Vendor approval expressed as greenlight/onboarding vs signed-off/approved vendor.",
        hard_negative_pattern="same greenlight language for a campaign; Baltic logistics; different legal sign-off",
    )

    # ERD04 indirect_reference
    c013 = doc("C013", "ROOT_KILN_CAPEX_BOARD", "After we spoke by the elevator Thursday, here is the $2.1M capex range we said we would take to the board for the kiln replacement.")
    c014 = doc("C014", "ROOT_KILN_CAPEX_BOARD", "Notes from Thursday's all-hands: the headcount freeze remains. No capex discussion.")
    c015 = doc("C015", "ROOT_KILN_CAPEX_BOARD", "Board pre-read for Q3 revenue is attached. Different numbers, different topic.")
    c016 = doc("C016", "ROOT_KILN_CAPEX_BOARD", "Hallway conversation Thursday was about visitor parking during facade work. Not the kiln.")
    family(
        query_id="QDEV04",
        family_id="ERD04_thursday_hallway_board_numbers",
        root_id="ROOT_KILN_CAPEX_BOARD",
        split="development",
        category="indirect_reference",
        text="Following Thursday's hallway chat — can you send me the numbers we agreed to send the board?",
        relevant=[c013],
        hard_negatives=[c014, c015, c016],
        independence_notes="Query omits kiln/capex and relies on the Thursday hallway cue.",
        hard_negative_pattern="other Thursday events; other board numbers; other hallway chat",
    )

    # ERD05 same_entity_wrong_event
    c017 = doc("C017", "ROOT_MERIDIAN_GATEWAY_OUTAGE", "Meridian's payment gateway was down fourteen hours last Tuesday. They still owe us the root-cause analysis and the service-credit calculation.")
    c018 = doc("C018", "ROOT_MERIDIAN_GATEWAY_OUTAGE", "Meridian contract renewal is on the October agenda. Pricing discussion only; not an incident.")
    c019 = doc("C019", "ROOT_MERIDIAN_GATEWAY_OUTAGE", "FastArc CDN had a forty-minute outage Friday. Different provider.")
    c020 = doc("C020", "ROOT_MERIDIAN_GATEWAY_OUTAGE", "Meridian is moving their support desk to Austin next month. Facilities announcement, not last week's incident.")
    c021a = doc("C021A", "ROOT_MERIDIAN_GATEWAY_OUTAGE", "Meridian's account manager said they will call you Monday with an update.")
    family(
        query_id="QDEV05",
        family_id="ERD05_meridian_outage_followup",
        root_id="ROOT_MERIDIAN_GATEWAY_OUTAGE",
        split="development",
        category="same_entity_wrong_event",
        text="Has anyone heard back from Meridian about last week's outage?",
        relevant=[c017],
        hard_negatives=[c018, c019, c020],
        ambiguous=["C021A"],
        independence_notes="Same vendor, distinct operational incident versus renewal/move.",
        hard_negative_pattern="same entity different event; different vendor outage",
    )

    # ERD06 same_topic_wrong_decision
    c021 = doc("C021", "ROOT_STBRIGID_LIST_PRICE", "We held list at $42/kit for the St. Brigid hospital GPO. No discount was authorized. Pricing committee minutes are attached.")
    c022 = doc("C022", "ROOT_STBRIGID_LIST_PRICE", "The university consortium deal was approved at $36/kit. Different buyer, different decision.")
    c023 = doc("C023", "ROOT_STBRIGID_LIST_PRICE", "We authorized a 12% volume discount for the Redwood clinic chain. Not St. Brigid.")
    c024 = doc("C024", "ROOT_STBRIGID_LIST_PRICE", "St. Brigid SLA: four-hour device swap remains unchanged. Service terms, not list price.")
    family(
        query_id="QDEV06",
        family_id="ERD06_hospital_list_price",
        root_id="ROOT_STBRIGID_LIST_PRICE",
        split="development",
        category="same_topic_wrong_decision",
        text="What's the latest on the list price for the hospital group?",
        relevant=[c021],
        hard_negatives=[c022, c023, c024],
        independence_notes="Pricing topic with a specific GPO decision; other price decisions are traps.",
        hard_negative_pattern="same topic different buyer/decision; same entity wrong decision type",
    )

    # ERD07 same_act_wrong_subject
    c025 = doc("C025", "ROOT_ALDER_INVENTORY_OT", "Finance approved the overtime budget for the Alder Count inventory this Saturday and Sunday. Timekeeping may load the codes.")
    c026 = doc("C026", "ROOT_ALDER_INVENTORY_OT", "Overtime for the product-launch event crew was approved separately by marketing.")
    c027 = doc("C027", "ROOT_ALDER_INVENTORY_OT", "Capital purchase of the floor scanner was authorized Tuesday. Approval, not overtime.")
    c028 = doc("C028", "ROOT_ALDER_INVENTORY_OT", "Security approved weekend building access for the cleaners. Access, not OT pay.")
    family(
        query_id="QDEV07",
        family_id="ERD07_weekend_count_overtime",
        root_id="ROOT_ALDER_INVENTORY_OT",
        split="development",
        category="same_act_wrong_subject",
        text="Checking whether the weekend count overtime was authorized.",
        relevant=[c025],
        hard_negatives=[c026, c027, c028],
        independence_notes="Approval-like act; only the inventory-count OT is the subject.",
        hard_negative_pattern="same act (approval) different subject",
    )

    # ERD08 semantically_close_hard_negative
    c029 = doc("C029", "ROOT_BERGEN_SALMON_SPOILAGE", "The frozen salmon lot from Bergen arrived thawed. We issued a $31,000 credit and promised replacement by 6 May. QA hold remains on the rest of that vessel.")
    c030 = doc("C030", "ROOT_BERGEN_SALMON_SPOILAGE", "Customers are furious about the billing-portal outage last week. Credits were for access, not spoiled food.")
    c031 = doc("C031", "ROOT_BERGEN_SALMON_SPOILAGE", "Cosmetic sample kits arrived with leaking bottles. Different product, different incident.")
    c032 = doc("C032", "ROOT_BERGEN_SALMON_SPOILAGE", "The dry-goods container from Bergen is delayed five days. Product is intact, not spoiled.")
    family(
        query_id="QDEV08",
        family_id="ERD08_spoiled_shipment_remediation",
        root_id="ROOT_BERGEN_SALMON_SPOILAGE",
        split="development",
        category="semantically_close_hard_negative",
        text="Customers are still furious about the spoiled shipment. What's the remediation plan?",
        relevant=[c029],
        hard_negatives=[c030, c031, c032],
        independence_notes="Spoilage incident vs angry customers / other damaged goods / delayed intact cargo.",
        hard_negative_pattern="shared complaint vocabulary; adjacent food logistics",
    )

    # ERD09 multi_relevance
    c033 = doc("C033", "ROOT_HELSINKI_OFFICE_OPENING", "Facilities: the fire-code inspection failed because the second egress is still being used as a storage closet. Occupancy certificate withheld.")
    c034 = doc("C034", "ROOT_HELSINKI_OFFICE_OPENING", "HR: we cannot staff Helsinki until the Finnish entity is registered. The notary filing is still incomplete.")
    c035 = doc("C035", "ROOT_HELSINKI_OFFICE_OPENING", "The Helsinki vendor conference in October is on track. Not the office opening.")
    c036 = doc("C036", "ROOT_HELSINKI_OFFICE_OPENING", "Lisbon office opening is waiting on furniture. Different city.")
    c037 = doc("C037", "ROOT_HELSINKI_OFFICE_OPENING", "Fire-code findings at the Dublin warehouse concern sprinkler heads. Different site.")
    family(
        query_id="QDEV09",
        family_id="ERD09_helsinki_opening_blockers",
        root_id="ROOT_HELSINKI_OFFICE_OPENING",
        split="development",
        category="multi_relevance",
        text="Can you recap what is still blocking the Helsinki office opening?",
        relevant=[c033, c034],
        hard_negatives=[c035, c036, c037],
        independence_notes="Two independent blockers (fire egress and legal entity) for one opening.",
        hard_negative_pattern="same city wrong event; other office opening; other fire-code site",
    )

    # ERD10 sparse_context
    c038 = doc("C038", "ROOT_PELLAM_VISITOR_BADGES", "Visitor badges for the Pellam audit team on 12 May must be requested 48 hours ahead. Lobby will refuse walk-ups after the March incident.")
    c039 = doc("C039", "ROOT_PELLAM_VISITOR_BADGES", "The employee badge printer on floor 3 is jammed again. Different badge issue.")
    c040 = doc("C040", "ROOT_PELLAM_VISITOR_BADGES", "Conference speaker badges for the June summit are at the printer. Not visitor lobby badges.")
    c041 = doc("C041", "ROOT_PELLAM_VISITOR_BADGES", "Laptop asset stickers must be applied before the audit. Adjacent security, different object.")
    family(
        query_id="QDEV10",
        family_id="ERD10_that_thing_about_badges",
        root_id="ROOT_PELLAM_VISITOR_BADGES",
        split="development",
        category="sparse_context",
        text="That thing about the badges?",
        relevant=[c038],
        hard_negatives=[c039, c040, c041],
        independence_notes="Underspecified query; only the Pellam visitor-badge lead time is the prior commitment.",
        hard_negative_pattern="other badge/sticker objects",
    )

    # ----- FINAL (authored, sealed, unscored) -----
    c042 = doc("C042", "ROOT_CRATE_ZX19_DALLAS", "Crate ZX-19 left Memphis yesterday. Carrier tracking 1Z88219 is destined for the Dallas DC, ETA Thursday.")
    c043 = doc("C043", "ROOT_CRATE_ZX19_DALLAS", "Crate ZX-07 is on a truck to Atlanta, not Dallas.")
    c044 = doc("C044", "ROOT_CRATE_ZX19_DALLAS", "Dallas DC is hiring two night leads. Staffing, not freight.")
    c045 = doc("C045", "ROOT_CRATE_ZX19_DALLAS", "Tracking for a replacement laptop going to Dallas HQ, not the distribution center.")
    family(
        query_id="QFIN01",
        family_id="ERF01_crate_zx19_dallas",
        root_id="ROOT_CRATE_ZX19_DALLAS",
        split="final",
        category="lexical_easy",
        text="Please resend the tracking for crate ZX-19 to the Dallas DC.",
        relevant=[c042],
        hard_negatives=[c043, c044, c045],
        independence_notes="Named crate and destination; no shared root with development.",
        hard_negative_pattern="same crate family different ID; same city wrong node",
    )

    c046 = doc("C046", "ROOT_COPPER_FORWARD_COVER", "Treasury locked the copper forward cover through 30 June at $4.12. No further lots were added.")
    c047 = doc("C047", "ROOT_COPPER_FORWARD_COVER", "Aluminum forwards were rolled into Q4. Different metal.")
    c048 = doc("C048", "ROOT_COPPER_FORWARD_COVER", "We sold leftover copper scrap from the mill cleanup. Not a hedge.")
    c049 = doc("C049", "ROOT_COPPER_FORWARD_COVER", "June property-insurance renewal is with the broker. Unrelated June item.")
    family(
        query_id="QFIN02",
        family_id="ERF02_copper_hedge_june",
        root_id="ROOT_COPPER_FORWARD_COVER",
        split="final",
        category="paraphrase",
        text="Is the copper hedge still in place through June?",
        relevant=[c046],
        hard_negatives=[c047, c048, c049],
        independence_notes="Treasury hedge paraphrased as hedge vs forward cover.",
        hard_negative_pattern="other metal; scrap sale; coincidental June item",
    )

    c050 = doc("C050", "ROOT_NORTHSTAR_MILLWORK_PENALTY", "We told Northstar we will not waive the delay penalty in the millwork contract. Commercial remains unchanged.")
    c051 = doc("C051", "ROOT_NORTHSTAR_MILLWORK_PENALTY", "Brand asked us to walk back a social-media claim about recycled content. Different walk-back.")
    c052 = doc("C052", "ROOT_NORTHSTAR_MILLWORK_PENALTY", "We waived the delay penalty in the Lumenore software MSA last spring. Different contract.")
    c053 = doc("C053", "ROOT_NORTHSTAR_MILLWORK_PENALTY", "Northstar requested a stain-color change on the reception desk. Scope, not the penalty.")
    family(
        query_id="QFIN03",
        family_id="ERF03_walk_back_penalty_clause",
        root_id="ROOT_NORTHSTAR_MILLWORK_PENALTY",
        split="final",
        category="vocabulary_shift",
        text="The client wants us to walk back the penalty clause. What's our current posture?",
        relevant=[c050],
        hard_negatives=[c051, c052, c053],
        independence_notes="Walk back vs will not waive; millwork penalty vs other clauses.",
        hard_negative_pattern="same walk-back language; same penalty type different contract; same client wrong issue",
    )

    c054 = doc("C054", "ROOT_KEELPOINT_NIGHT_SHIFT", "Night shift at Keel Point mill is suspended until the new guards complete training. Safety committee recorded the pause on 3 April.")
    c055 = doc("C055", "ROOT_KEELPOINT_NIGHT_SHIFT", "We paused the warehouse WMS rollout until the vendor patches the scan bug. Software pause, not labor.")
    c056 = doc("C056", "ROOT_KEELPOINT_NIGHT_SHIFT", "Night-shift overtime rates were updated in the handbook. Rates, not a pause.")
    c057 = doc("C057", "ROOT_KEELPOINT_NIGHT_SHIFT", "Keel Point day-shift headcount is increasing in May. Different shift.")
    family(
        query_id="QFIN04",
        family_id="ERF04_paused_night_shift_writeup",
        root_id="ROOT_KEELPOINT_NIGHT_SHIFT",
        split="final",
        category="indirect_reference",
        text="Need the write-up on why we paused the night shift.",
        relevant=[c054],
        hard_negatives=[c055, c056, c057],
        independence_notes="Query names the pause but not the mill or the guard-training reason.",
        hard_negative_pattern="other pauses; same shift different decision",
    )

    c058 = doc("C058", "ROOT_ORTEGA_CLEANROOM_MOLD", "Ortega Labs confirmed Aspergillus in the east cleanroom HEPA. They recommend a full recertification before we resume filling.")
    c059 = doc("C059", "ROOT_ORTEGA_CLEANROOM_MOLD", "Ortega's Q1 assay invoice is unpaid. Commercial with the same lab, not the mold findings.")
    c060 = doc("C060", "ROOT_ORTEGA_CLEANROOM_MOLD", "Facilities found mold in the staff kitchen grout. Different finding, not Ortega.")
    c061 = doc("C061", "ROOT_ORTEGA_CLEANROOM_MOLD", "Pinnacle Analytics reported elevated particulates in the west suite. Different lab.")
    family(
        query_id="QFIN05",
        family_id="ERF05_ortega_mold_findings",
        root_id="ROOT_ORTEGA_CLEANROOM_MOLD",
        split="final",
        category="same_entity_wrong_event",
        text="Any word from Ortega on the mold findings?",
        relevant=[c058],
        hard_negatives=[c059, c060, c061],
        independence_notes="Same lab, mold recertification vs invoice; other mold/lab traps.",
        hard_negative_pattern="same participant different issue; same vocabulary different incident",
    )

    c062 = doc("C062", "ROOT_NORDIC_PATTERN_ROYALTY", "Licensing refused to go above 8% royalty on the Nordic pattern catalog. That offer stands.")
    c063 = doc("C063", "ROOT_NORDIC_PATTERN_ROYALTY", "Finance set the staff profit-share at 8% this year. Same number, different decision.")
    c064 = doc("C064", "ROOT_NORDIC_PATTERN_ROYALTY", "The Alpine catalog was licensed at 12%. Different catalog, different royalty.")
    c065 = doc("C065", "ROOT_NORDIC_PATTERN_ROYALTY", "We agreed 8% on an audio library with Harbor Tunes. Similar term, wrong subject.")
    family(
        query_id="QFIN06",
        family_id="ERF06_eight_percent_royalty",
        root_id="ROOT_NORDIC_PATTERN_ROYALTY",
        split="final",
        category="same_topic_wrong_decision",
        text="Are we still holding the 8% royalty?",
        relevant=[c062],
        hard_negatives=[c063, c064, c065],
        independence_notes="Royalty rate decision for one catalog vs other 8% figures.",
        hard_negative_pattern="same topic different catalog; same number wrong decision",
    )

    c066 = doc("C066", "ROOT_SCHOOL_EXAM_APOLOGY", "Customer success drafted and queued the apology to the fourteen schools whose exam windows were cut short on Tuesday.")
    c067 = doc("C067", "ROOT_SCHOOL_EXAM_APOLOGY", "We sent an apology to a single VIP whose login failed. Different incident.")
    c068 = doc("C068", "ROOT_SCHOOL_EXAM_APOLOGY", "Legal approved the revised privacy notice. Approval, not the apology.")
    c069 = doc("C069", "ROOT_SCHOOL_EXAM_APOLOGY", "Schools asked us to extend next week's exam window. A request, not the apology already owed.")
    family(
        query_id="QFIN07",
        family_id="ERF07_has_the_apology_gone_out",
        root_id="ROOT_SCHOOL_EXAM_APOLOGY",
        split="final",
        category="same_act_wrong_subject",
        text="Has the apology gone out?",
        relevant=[c066],
        hard_negatives=[c067, c068, c069],
        independence_notes="Apology act; only the school exam-window incident is in scope.",
        hard_negative_pattern="same act different subject",
    )

    c070 = doc("C070", "ROOT_GRANTHALE_11AM_WALKTHROUGH", "I sent the Q1 control binder to Grant & Hale yesterday for tomorrow's 11:00 walkthrough.")
    c071 = doc("C071", "ROOT_GRANTHALE_11AM_WALKTHROUGH", "Product sent the demo pack for the 11:00 customer webinar. Same clock time, wrong event.")
    c072 = doc("C072", "ROOT_GRANTHALE_11AM_WALKTHROUGH", "The ISO 27001 auditors from Vantage Cert visit in June. Their request list is a different pack.")
    c073 = doc("C073", "ROOT_GRANTHALE_11AM_WALKTHROUGH", "Grant & Hale's engagement letter was countersigned last month. Same firm, not the pack.")
    family(
        query_id="QFIN08",
        family_id="ERF08_auditor_eleven_pack",
        root_id="ROOT_GRANTHALE_11AM_WALKTHROUGH",
        split="final",
        category="semantically_close_hard_negative",
        text="The 11:00 with the auditors — did we already send them the pack?",
        relevant=[c070],
        hard_negatives=[c071, c072, c073],
        independence_notes="Specific auditor walkthrough pack vs other 11:00 packs and other auditors.",
        hard_negative_pattern="same meeting-time language; same firm wrong artifact",
    )

    c074 = doc("C074", "ROOT_HARBOR_CRANE4_OUTAGE", "Port operations: crane 4 is down after the gearbox failure. Berth 7 cannot take the Thursday grain ship.")
    c075 = doc("C075", "ROOT_HARBOR_CRANE4_OUTAGE", "Insurance filed a notice of claim for the crane 4 gearbox. The adjuster is on site Friday.")
    c076 = doc("C076", "ROOT_HARBOR_CRANE4_OUTAGE", "The harbor parking-garage lift is out of service. Harbor location, not the crane.")
    c077 = doc("C077", "ROOT_HARBOR_CRANE4_OUTAGE", "Inland depot crane 2 needs a cable replacement. Different crane.")
    c078 = doc("C078", "ROOT_HARBOR_CRANE4_OUTAGE", "Thursday grain futures moved 3%. Commodity comment, not the outage.")
    family(
        query_id="QFIN09",
        family_id="ERF09_harbor_crane_outage_bundle",
        root_id="ROOT_HARBOR_CRANE4_OUTAGE",
        split="final",
        category="multi_relevance",
        text="Can you pull together everything that still sits on the harbor crane outage?",
        relevant=[c074, c075],
        hard_negatives=[c076, c077, c078],
        independence_notes="Operations blocker plus insurance claim are both useful evidence.",
        hard_negative_pattern="same harbor wrong asset; different crane; commodity coincidence",
    )

    c079 = doc("C079", "ROOT_MASTER_KEY_ROTATION", "After the March break-in, facilities rotated every master key. The old set is void as of 4 April.")
    c080 = doc("C080", "ROOT_MASTER_KEY_ROTATION", "Engineering rotated the production API keys last month. Different keys.")
    c081 = doc("C081", "ROOT_MASTER_KEY_ROTATION", "The lobby piano was retuned last month. Nothing about building keys.")
    c082 = doc("C082", "ROOT_MASTER_KEY_ROTATION", "Locker combinations on floor 2 were reset. Adjacent physical security, different object.")
    family(
        query_id="QFIN10",
        family_id="ERF10_note_about_the_keys",
        root_id="ROOT_MASTER_KEY_ROTATION",
        split="final",
        category="sparse_context",
        text="That note from last month about the keys?",
        relevant=[c079],
        hard_negatives=[c080, c081, c082],
        independence_notes="Sparse 'keys' cue; master-key rotation after break-in is the commitment.",
        hard_negative_pattern="API keys; unrelated keys; locker combos",
    )

    c083 = doc("C083", "ROOT_RIVERBEND_STORE_CLOSURE", "Riverbend closes 15 August. Inventory transfer to Oak Hills starts next week. The lease will not be renewed.")
    c084 = doc("C084", "ROOT_RIVERBEND_STORE_CLOSURE", "Riverbend's rooftop HVAC is being replaced this weekend. Same store, a repair, not the closure.")
    c085 = doc("C085", "ROOT_RIVERBEND_STORE_CLOSURE", "Oak Hills is opening a garden concession. Different store, expansion not closure.")
    c086 = doc("C086", "ROOT_RIVERBEND_STORE_CLOSURE", "Lakeside store is closing in November. Different location, similar action.")
    family(
        query_id="QFIN11",
        family_id="ERF11_riverbend_store_status",
        root_id="ROOT_RIVERBEND_STORE_CLOSURE",
        split="final",
        category="same_entity_wrong_event",
        text="What's happening with the Riverbend store?",
        relevant=[c083],
        hard_negatives=[c084, c085, c086],
        independence_notes="Same store closure vs HVAC work; other store events.",
        hard_negative_pattern="same entity different event; same action different site",
    )

    c087 = doc("C087", "ROOT_ANNUAL_REPORT_FOIL_DELAY", "We granted the printer one extra week on the annual report because the foil stamp shipment was delayed.")
    c088 = doc("C088", "ROOT_ANNUAL_REPORT_FOIL_DELAY", "We refused any extra time on the holiday packaging job with the same printer. Opposite decision.")
    c089 = doc("C089", "ROOT_ANNUAL_REPORT_FOIL_DELAY", "HR granted an extra week of unpaid leave to a designer. Different extra week.")
    c090 = doc("C090", "ROOT_ANNUAL_REPORT_FOIL_DELAY", "Software UAT was extended one week for the billing module. Different project.")
    family(
        query_id="QFIN12",
        family_id="ERF12_extra_week_agreement",
        root_id="ROOT_ANNUAL_REPORT_FOIL_DELAY",
        split="final",
        category="same_topic_wrong_decision",
        text="Did we agree to the extra week?",
        relevant=[c087],
        hard_negatives=[c088, c089, c090],
        independence_notes="Schedule concession on one print job vs other extra-week decisions.",
        hard_negative_pattern="same vendor opposite decision; other extra-week grants",
    )

    c091 = doc("C091", "ROOT_HARVEST_DINNER_REFUND", "Finance authorized a full refund of the $6,800 deposit for the cancelled harvest dinner. Treasury can release it.")
    c092 = doc("C092", "ROOT_HARVEST_DINNER_REFUND", "Please proceed with PO-2201 for the tent rental. Proceed, not a refund.")
    c093 = doc("C093", "ROOT_HARVEST_DINNER_REFUND", "Subscription refund for the analytics add-on was denied. Refund language, different product.")
    c094 = doc("C094", "ROOT_HARVEST_DINNER_REFUND", "Harvest dinner menu is locked with the chef. Same event, not the refund.")
    family(
        query_id="QFIN13",
        family_id="ERF13_proceed_with_the_refund",
        root_id="ROOT_HARVEST_DINNER_REFUND",
        split="final",
        category="same_act_wrong_subject",
        text="Please confirm we can proceed with the refund.",
        relevant=[c091],
        hard_negatives=[c092, c093, c094],
        independence_notes="Refund authorization for one cancelled event vs other proceed/refund language.",
        hard_negative_pattern="same act different subject; same event wrong artifact",
    )

    c095 = doc("C095", "ROOT_LOADING_BAY_MURAL", "We told the arts commission the loading-bay mural would be finished before the June street festival. That is still the commitment.")
    c096 = doc("C096", "ROOT_LOADING_BAY_MURAL", "City HVAC permit for the roof units was promised by Friday. City, not mural.")
    c097 = doc("C097", "ROOT_LOADING_BAY_MURAL", "The suburban store commissioned a different mural with a local school. Wrong mural.")
    c098 = doc("C098", "ROOT_LOADING_BAY_MURAL", "We promised the city the lot would stay open until 21:00 on market days. Different city promise.")
    family(
        query_id="QFIN14",
        family_id="ERF14_promised_the_city_mural",
        root_id="ROOT_LOADING_BAY_MURAL",
        split="final",
        category="indirect_reference",
        text="Whatever we promised the city about the mural — can you remind me?",
        relevant=[c095],
        hard_negatives=[c096, c097, c098],
        independence_notes="Indirect city/mural cue; festival deadline is the commitment.",
        hard_negative_pattern="other city promises; other mural",
    )

    c099 = doc("C099", "ROOT_CHEF_MARIN_NONSOLICIT", "We asked legal whether the non-solicit in Chef Marin's contract survives the restaurant sale. Their memo is still outstanding.")
    c100 = doc("C100", "ROOT_CHEF_MARIN_NONSOLICIT", "Legal reviewed the clickwrap limitation-of-liability for the ordering app. Different clause.")
    c101 = doc("C101", "ROOT_CHEF_MARIN_NONSOLICIT", "Chef Marin's recipe-book IP assignment was already signed. Different clause, same person.")
    c102 = doc("C102", "ROOT_CHEF_MARIN_NONSOLICIT", "The restaurant sale timeline slipped a week. Transaction, not the clause.")
    family(
        query_id="QFIN15",
        family_id="ERF15_legal_still_silent_on_clause",
        root_id="ROOT_CHEF_MARIN_NONSOLICIT",
        split="final",
        category="vocabulary_shift",
        text="Legal still hasn't answered about the clause.",
        relevant=[c099],
        hard_negatives=[c100, c101, c102],
        independence_notes="Underspecified 'clause' maps to outstanding non-solicit memo.",
        hard_negative_pattern="other legal clauses; same person different clause",
    )

    c103 = doc("C103", "ROOT_UNION_COLDROOM_OFFER", "Bargaining: we offered a $1.25/hour differential for the cold-room crew and nothing on the pension multiplier. That is the current package.")
    c104 = doc("C104", "ROOT_UNION_COLDROOM_OFFER", "The union asked about reserved parking. Different issue.")
    c105 = doc("C105", "ROOT_UNION_COLDROOM_OFFER", "Shipping added a $1.25 fuel surcharge. Same number, unrelated.")
    c106 = doc("C106", "ROOT_UNION_COLDROOM_OFFER", "Non-union staff pension memo from HR. Similar topic, wrong population.")
    family(
        query_id="QFIN16",
        family_id="ERF16_union_asking_again",
        root_id="ROOT_UNION_COLDROOM_OFFER",
        split="final",
        category="semantically_close_hard_negative",
        text="The union is asking again. What did we actually offer?",
        relevant=[c103],
        hard_negatives=[c104, c105, c106],
        independence_notes="Specific bargaining package vs other union/pension/$1.25 items.",
        hard_negative_pattern="same participant different issue; same number; adjacent pension topic",
    )

    c107 = doc("C107", "ROOT_CFO_TRAVEL_FREEZE", "The CFO froze all non-billable travel until the Q3 forecast is reopened. Billable client trips are exempt.")
    c108 = doc("C108", "ROOT_CFO_TRAVEL_FREEZE", "Hiring freeze remains in engineering. Different freeze.")
    c109 = doc("C109", "ROOT_CFO_TRAVEL_FREEZE", "Product froze the mobile app feature list for 6.2. Different freeze.")
    c110 = doc("C110", "ROOT_CFO_TRAVEL_FREEZE", "The walk-in freezer in the test kitchen is still on. Facilities checked the compressor.")
    family(
        query_id="QFIN17",
        family_id="ERF17_is_the_freeze_still_on",
        root_id="ROOT_CFO_TRAVEL_FREEZE",
        split="final",
        category="paraphrase",
        text="Is the freeze still on?",
        relevant=[c107],
        hard_negatives=[c108, c109, c110],
        independence_notes="Travel freeze paraphrased as 'the freeze'; other freezes are traps.",
        hard_negative_pattern="hiring freeze; feature freeze; literal freezer",
    )

    c111 = doc("C111", "ROOT_ALMOND_PASTE_HOLD_22B", "QA hold 22-B: do not ship lot 22-B of the almond paste until the aflatoxin retest clears. This is not the 2025 pistachio recall.")
    c112 = doc("C112", "ROOT_ALMOND_PASTE_HOLD_22B", "2025 pistachio recall closeout: all lots were destroyed. The file is closed.")
    c113 = doc("C113", "ROOT_ALMOND_PASTE_HOLD_22B", "Almond paste specification sheet covering fat and grind. Product, not the hold.")
    c114 = doc("C114", "ROOT_ALMOND_PASTE_HOLD_22B", "QA hold 18-C on chocolate liquor for viscosity. Different hold.")
    family(
        query_id="QFIN18",
        family_id="ERF18_current_hold_not_last_year_recall",
        root_id="ROOT_ALMOND_PASTE_HOLD_22B",
        split="final",
        category="semantically_close_hard_negative",
        text="People keep mixing this up with last year's recall. I need the current hold.",
        relevant=[c111],
        hard_negatives=[c112, c113, c114],
        independence_notes="Current QA hold vs closed recall and other holds.",
        hard_negative_pattern="prior recall; same product spec; different QA hold",
    )

    # Shared unrelated fillers (no family root).
    fillers = [
        ("C115", "FILLER_CAFETERIA", "Cafeteria menu next week is lentil soup, grilled cheese, and a pear crumble."),
        ("C116", "FILLER_PASSWORD", "IT: password reset links expire after twenty minutes. Call the service desk if the mail is delayed."),
        ("C117", "FILLER_BIKE", "Bike-to-work day signup closes Friday. Helmets will be at reception."),
        ("C118", "FILLER_HOLIDAY", "The office is closed 24–26 December. Emergency facilities number is on the intranet."),
        ("C119", "FILLER_LOSTFOUND", "Lost-and-found has a black umbrella and a red water bottle. Claim at reception."),
        ("C120", "FILLER_COFFEE", "New coffee vendor tasting is in the 4th-floor kitchen at 15:00 Wednesday."),
        ("C121", "FILLER_STRIPING", "Parking garage overnight closure Friday for striping. Use the side lot."),
        ("C122", "FILLER_BLOOD", "Blood drive next Tuesday in the atrium. Appointments via the HR portal."),
        ("C123", "FILLER_ERGONOMICS", "Ergonomics assessments for new joiners are booked through facilities, not IT."),
        ("C124", "FILLER_CHARITY", "Charity raffle tickets for the literacy fund are $5. Prize is a weekend cabin."),
    ]
    for doc_id, root_id, text in fillers:
        doc(doc_id, root_id, text)


def write() -> dict[str, int]:
    build()
    corpus_rows = [
        {
            "doc_id": doc_id,
            "root_id": root_id,
            "text": text,
            "kind": "prior_email",
            "authored_before_scoring": True,
        }
        for doc_id, root_id, text in CORPUS
    ]
    (HERE / "corpus.jsonl").write_text(
        "".join(canonical_json(row) + "\n" for row in corpus_rows), encoding="utf-8"
    )
    split_rows = {"development": [], "final": []}
    for row in QUERIES:
        split_rows[row["split"]].append(row)
    for split, rows in split_rows.items():
        (HERE / f"{split}.jsonl").write_text(
            "".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8"
        )
    (HERE / "relevance.jsonl").write_text(
        "".join(canonical_json(row) + "\n" for row in RELEVANCE), encoding="utf-8"
    )
    payload = {
        "audit": {
            "no_dev_final_root_overlap": True,
            "no_templated_duplicates": True,
            "no_name_swap_pairs": True,
            "no_translation_pairs": True,
            "shared_corpus": True,
            "relevance_means_same_underlying_issue_not_same_act_or_topic": True,
            "notes": [
                "Development and final use disjoint root_id values and disjoint organizations, sites, and events.",
                "No family is a renamed, synonym-swapped, or translated copy of another.",
                "Hard negatives are mandatory in every family and are designed so topic matching is insufficient.",
            ],
        },
        "families": FAMILIES,
    }
    (HERE / "families.json").write_text(canonical_json(payload) + "\n", encoding="utf-8")
    return {
        "corpus": len(corpus_rows),
        "development": len(split_rows["development"]),
        "final": len(split_rows["final"]),
        "relevance": len(RELEVANCE),
        "families": len(FAMILIES),
    }


if __name__ == "__main__":
    print(write())
