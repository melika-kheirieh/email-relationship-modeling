from collections import defaultdict

from submission.src.identity import (
    classify_party_kind,
    extract_signature_name,
    identity_pair_decision,
    resolve_on_behalf_of,
)


def profile(address, *, kind="PERSON", displays=(), signatures=None):
    signatures = signatures or {}
    return {
        "org_id": "org_test",
        "address": address,
        "party_kind": kind,
        "display_names": set(displays),
        "display_occurrence_ids": defaultdict(
            set,
            {
                name: {f"occ_display_{i}"}
                for i, name in enumerate(displays, 1)
            },
        ),
        "signature_names": set(signatures),
        "signature_occurrence_ids": defaultdict(
            set,
            {name: set(ids) for name, ids in signatures.items()},
        ),
        "occurrence_ids": ["occ_any_1", "occ_any_2"],
    }


def test_same_domain_independent_stable_signatures_hard_merge():
    left = profile(
        "e.martin@example.test",
        displays={"elodie martin"},
        signatures={"elodie martin": {"occ_sig_left"}},
    )
    right = profile(
        "elodie.martin@example.test",
        displays={"elodie martin"},
        signatures={"elodie martin": {"occ_sig_right"}},
    )

    label, _, reasons, evidence = identity_pair_decision(left, right)

    assert label == "SAME_PARTY"
    assert "MATCHED_STABLE_SIGNATURES" in reasons
    assert set(evidence) == {"occ_sig_left", "occ_sig_right"}


def test_same_name_across_domains_is_not_hard_merged():
    left = profile(
        "john.smith@firm-a.test",
        displays={"john smith"},
        signatures={"john smith": {"occ_sig_left"}},
    )
    right = profile(
        "john.smith@firm-b.test",
        displays={"john smith"},
        signatures={"john smith": {"occ_sig_right"}},
    )

    assert identity_pair_decision(left, right)[0] == "DIFFERENT_PARTY"


def test_highly_similar_local_parts_across_domains_are_not_hard_merged():
    left = profile(
        "alex.martin@firm-a.test",
        displays={"alex martin"},
        signatures={"alex martin": {"occ_sig_left"}},
    )
    right = profile(
        "alex_martin@firm-b.test",
        displays={"alex martin"},
        signatures={"alex martin": {"occ_sig_right"}},
    )

    label, _, reasons, _ = identity_pair_decision(left, right)

    assert label == "DIFFERENT_PARTY"
    assert reasons == ["CROSS_DOMAIN_WITHOUT_STRONG_LINK"]


def test_cross_domain_similar_signers_remain_separate_identity_facts():
    left = profile(
        "a.martin@north.test",
        displays={"alex martin"},
        signatures={"alex martin": {"occ_sig_left"}},
    )
    right = profile(
        "alex.martin@south.test",
        displays={"alex martin"},
        signatures={"alex martin": {"occ_sig_right"}},
    )

    assert identity_pair_decision(left, right)[0] == "DIFFERENT_PARTY"


def test_unstable_multi_signer_surface_is_never_hard_merged():
    left = profile(
        "person@example.test",
        displays={"john smith"},
        signatures={
            "john smith": {"occ_sig_1"},
            "jane smith": {"occ_sig_2"},
        },
    )
    right = profile(
        "j.smith@example.test",
        displays={"john smith"},
        signatures={"john smith": {"occ_sig_3"}},
    )

    assert identity_pair_decision(left, right)[0] == "DIFFERENT_PARTY"


def test_compatible_same_domain_alias_without_two_signatures_is_possible():
    left = profile(
        "a.stone@example.test",
        displays={"alice stone"},
        signatures={"alice stone": {"occ_sig_left"}},
    )
    right = profile(
        "alice.stone@example.test",
        displays={"alice stone"},
    )

    assert identity_pair_decision(left, right)[0] == "POSSIBLE_SAME_PARTY"


def test_conflicting_signatures_override_alias_similarity():
    left = profile(
        "j.smith@example.test",
        displays={"john smith"},
        signatures={"john smith": {"occ_sig_left"}},
    )
    right = profile(
        "john.smith@example.test",
        displays={"john smith"},
        signatures={"jane smith": {"occ_sig_right"}},
    )

    assert identity_pair_decision(left, right)[0] == "DIFFERENT_PARTY"


def test_role_mailbox_stays_distinct_even_when_signed_by_person():
    role = profile(
        "secretariat@example.test",
        kind="ROLE_MAILBOX",
        displays={"secretariat"},
        signatures={"alice stone": {"occ_role_sig"}},
    )
    person = profile(
        "alice.stone@example.test",
        displays={"alice stone"},
        signatures={"alice stone": {"occ_person_sig"}},
    )

    assert identity_pair_decision(role, person)[0] == "DIFFERENT_PARTY"


def test_quoted_signature_is_not_current_sender_evidence():
    text = (
        "Thanks, I will review.\n\n"
        "-----Original Message-----\n"
        "Older content\n-- \nElodie Martin\nPartner\n"
    )

    assert extract_signature_name(text) is None


def test_current_signature_is_extracted():
    text = "Thanks, I will review.\n\n-- \nÉlodie Martin\nPartner\n"

    assert extract_signature_name(text) == "elodie martin"


def test_generic_role_mailbox_terms():
    assert classify_party_kind("billing@example.test") == "ROLE_MAILBOX"
    assert classify_party_kind("secretariat@example.test") == "ROLE_MAILBOX"
    assert classify_party_kind("griffie@example.test") == "ROLE_MAILBOX"
    assert classify_party_kind("alice@example.test") == "PERSON"


def _profiles_for_on_behalf(*items):
    return {("org_test", p["address"]): p for p in items}


def test_on_behalf_prefers_unique_stable_signature_person():
    role = profile("secretariat@example.test", kind="ROLE_MAILBOX", displays={"secretariat"}, signatures={"alice stone": {"occ_role"}})
    strong = profile("a.stone@example.test", displays={"alice stone"}, signatures={"alice stone": {"occ_person"}})
    display_only = profile("alice.stone@example.test", displays={"alice stone"})
    profiles = _profiles_for_on_behalf(role, strong, display_only)
    party_for_addr = {("org_test", role["address"]): "party_role", ("org_test", strong["address"]): "party_strong", ("org_test", display_only["address"]): "party_soft"}
    body = "Handled for you.\n\n-- \nAlice Stone\nSecretariat\n"
    assert resolve_on_behalf_of(org_id="org_test", from_address=role["address"], body=body, profiles=profiles, party_for_addr=party_for_addr) == "party_strong"


def test_on_behalf_uses_unique_display_address_fallback():
    role = profile("secretariat@example.test", kind="ROLE_MAILBOX", displays={"secretariat"}, signatures={"jordan lee": {"occ_role"}})
    person = profile("j.lee@example.test", displays={"jordan lee"})
    profiles = _profiles_for_on_behalf(role, person)
    party_for_addr = {("org_test", role["address"]): "party_role", ("org_test", person["address"]): "party_jordan"}
    body = "Done.\n\n-- \nJordan Lee\nSecretariat\n"
    assert resolve_on_behalf_of(org_id="org_test", from_address=role["address"], body=body, profiles=profiles, party_for_addr=party_for_addr) == "party_jordan"


def test_on_behalf_abstains_for_unsigned_role_mailbox():
    role = profile("secretariat@example.test", kind="ROLE_MAILBOX")
    person = profile("a.stone@example.test", displays={"alice stone"})
    profiles = _profiles_for_on_behalf(role, person)
    party_for_addr = {("org_test", role["address"]): "party_role", ("org_test", person["address"]): "party_person"}
    assert resolve_on_behalf_of(org_id="org_test", from_address=role["address"], body="Handled for you.", profiles=profiles, party_for_addr=party_for_addr) is None


def test_on_behalf_abstains_when_display_fallback_is_ambiguous():
    role = profile("secretariat@example.test", kind="ROLE_MAILBOX")
    p1 = profile("j.smith@example.test", displays={"john smith"})
    p2 = profile("john.smith@example.test", displays={"john smith"})
    profiles = _profiles_for_on_behalf(role, p1, p2)
    party_for_addr = {("org_test", role["address"]): "party_role", ("org_test", p1["address"]): "party_1", ("org_test", p2["address"]): "party_2"}
    body = "Done.\n\n-- \nJohn Smith\nSecretariat\n"
    assert resolve_on_behalf_of(org_id="org_test", from_address=role["address"], body=body, profiles=profiles, party_for_addr=party_for_addr) is None


def test_on_behalf_abstains_when_multiple_strong_signature_person_candidates_exist():
    role = profile(
        "legal@example.test",
        kind="ROLE_MAILBOX",
        displays={"legal"},
        signatures={"jordan lee": {"occ_role"}},
    )
    p1 = profile(
        "j.lee@example.test",
        displays={"jordan lee"},
        signatures={"jordan lee": {"occ_sig_1"}},
    )
    p2 = profile(
        "jordan.lee@example.test",
        displays={"jordan lee"},
        signatures={"jordan lee": {"occ_sig_2"}},
    )
    profiles = _profiles_for_on_behalf(role, p1, p2)
    party_for_addr = {
        ("org_test", role["address"]): "party_role",
        ("org_test", p1["address"]): "party_1",
        ("org_test", p2["address"]): "party_2",
    }
    body = "Done.\n\n-- \nJordan Lee\nLegal\n"
    assert (
        resolve_on_behalf_of(
            org_id="org_test",
            from_address=role["address"],
            body=body,
            profiles=profiles,
            party_for_addr=party_for_addr,
        )
        is None
    )


def test_on_behalf_never_applies_to_person_sender():
    sender = profile("alice@example.test", displays={"alice smith"}, signatures={"alice smith": {"occ_sender"}})
    profiles = _profiles_for_on_behalf(sender)
    party_for_addr = {("org_test", sender["address"]): "party_alice"}
    assert resolve_on_behalf_of(org_id="org_test", from_address=sender["address"], body="Done.\n\n-- \nAlice Smith\n", profiles=profiles, party_for_addr=party_for_addr) is None
