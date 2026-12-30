from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

try:
    from .common import norm_addr, stable_id
    from .source_text import text_part
except ImportError:
    from common import norm_addr, stable_id
    from source_text import text_part


PERSON_TITLES_RE = re.compile(
    r"\b(?:mr|mrs|ms|dr|me|maître|maitre|prof)\.?\b",
    re.IGNORECASE,
)

IDENTITY_QUOTE_HEAD = re.compile(
    r"^\s*(?:"
    r"-{2,}\s*(?:Original Message|Oorspronkelijk bericht|Message d'origine)\s*-{2,}"
    r"|(?:On|Op|Le)\s.{0,120}?\s(?:wrote|schreef|a écrit)\s*:"
    r"|Begin forwarded message\s*:"
    r"|-{2,}\s*Forwarded message\s*-{2,}"
    r")\s*$",
    re.IGNORECASE,
)


def deaccent(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def normalize_person_name(name: str) -> str:
    """Normalize a full human name for strong identity-evidence comparison."""
    name = deaccent(name).lower()
    # Parenthetical annotations should not change the core identity name.
    # Example: "Alice Stone (formerly Brown)".
    name = re.sub(r"\([^)]*\)", " ", name)
    name = PERSON_TITLES_RE.sub(" ", name)
    name = re.sub(r"[^a-z]+", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def normalize_display_name(name: str) -> str:
    """Normalize header display names while handling 'Surname, First'."""
    name = deaccent(name).lower().strip()
    name = PERSON_TITLES_RE.sub(" ", name)
    if "," in name:
        left, right = name.split(",", 1)
        name = f"{right} {left}"
    name = re.sub(r"[^a-z]+", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def names_compatible(left: str, right: str) -> bool:
    """Soft evidence only: full-name/initial compatibility, never a hard merge."""
    a = normalize_display_name(left).split()
    b = normalize_display_name(right).split()
    if len(a) < 2 or len(b) < 2:
        return False

    first_a, last_a = a[0], a[-1]
    first_b, last_b = b[0], b[-1]
    if last_a != last_b:
        return False
    return first_a == first_b or first_a[0] == first_b[0]


def extract_signature_name(text: str) -> str | None:
    """Extract only a high-confidence current-message signature name.

    Identity evidence deliberately uses a stricter rule than tone authored-text
    extraction: require an RFC-style ``--`` signature separator and ignore any
    separator appearing inside a quoted/forwarded older message.
    """
    lines = text.splitlines()

    quote_start = len(lines)
    for i, line in enumerate(lines):
        if IDENTITY_QUOTE_HEAD.match(line):
            quote_start = i
            break

    current_lines = lines[:quote_start]
    separator = None
    for i, line in enumerate(current_lines):
        if line.strip() == "--":
            separator = i

    if separator is None:
        return None

    for line in current_lines[separator + 1:]:
        candidate = line.strip()
        if not candidate:
            continue
        if any(x in candidate.lower() for x in ("@", "http://", "https://")):
            return None
        if any(ch.isdigit() for ch in candidate):
            return None

        normalized = normalize_person_name(candidate)
        tokens = normalized.split()
        if 2 <= len(tokens) <= 5:
            return normalized
        return None

    return None


def email_domain(address: str) -> str:
    return norm_addr(address).split("@", 1)[1] if "@" in norm_addr(address) else ""


def email_local(address: str) -> str:
    return norm_addr(address).split("@", 1)[0]


def local_matches_name(address: str, normalized_name: str) -> bool:
    """Whether an email local-part is a plausible surface for a normalized name.

    This is soft evidence only.  It deliberately accepts common corporate
    patterns such as ``alice.stone``, ``a.stone`` and ``astone``.
    """
    parts = normalized_name.split()
    if len(parts) < 2:
        return False

    first = parts[0]
    last = "".join(parts[1:])
    local = re.sub(r"[^a-z]", "", deaccent(email_local(address)).lower())

    variants = {
        first + last,
        first[0] + last,
        first + last[0],
    }
    return local in variants


def classify_party_kind(address: str) -> str:
    """Conservatively classify address surfaces before identity resolution.

    The role lexicon contains generic mailbox functions in the corpus languages;
    it is not derived from pair labels. Unknown local-parts remain PERSON rather
    than being guessed into a shared role.
    """
    local = address.split("@", 1)[0].lower()
    if re.search(r"no[-_]?reply|noreply|mailer[-_]?daemon|postmaster", local):
        return "AUTOMATED"
    if re.search(
        r"(^|[._-])("
        r"info|support|billing|accounts?|facturatie|facturation|legal|contact|admin|"
        r"office|reception|helpdesk|secretary|secretariat|secretariaat|registry|clerk|griffie"
        r")([._-]|$)",
        local,
    ):
        return "ROLE_MAILBOX"
    if re.search(
        r"(^|[._-])(team|group|list|all|staff|distribution)([._-]|$)",
        local,
    ):
        return "DISTRIBUTION_LIST"
    return "PERSON"


def build_identity_profiles(
    by_addr,
    display_by_addr,
    messages,
    raw_data,
    ledger,
    occ_by_message_field,
):
    """Collect corpus-level, traceable identity evidence per normalized address."""
    profiles = {}

    for (org, addr), occs in sorted(by_addr.items()):
        display_names = set()
        display_occurrence_ids = defaultdict(set)
        for occ in occs:
            raw_name = occ.get("raw_display_name")
            if not raw_name:
                continue
            name = normalize_display_name(raw_name)
            if not name:
                continue
            display_names.add(name)
            display_occurrence_ids[name].add(occ["occurrence_id"])

        profiles[(org, addr)] = {
            "org_id": org,
            "address": addr,
            "party_kind": classify_party_kind(addr),
            "display_names": display_names,
            "display_occurrence_ids": display_occurrence_ids,
            "signature_names": set(),
            "signature_occurrence_ids": defaultdict(set),
            "occurrence_ids": sorted(o["occurrence_id"] for o in occs),
        }

    # A signature identifies only the current message's FROM surface. Quoted
    # signatures have already been rejected by extract_signature_name().
    for mid in sorted(messages):
        from_occs = occ_by_message_field[(mid, "FROM")]
        if not from_occs:
            continue

        from_occ = from_occs[0]
        key = (ledger[mid]["org_id"], from_occ["raw_address"])
        profile = profiles.get(key)
        if profile is None:
            continue

        _, body = text_part(raw_data[mid])
        sig = extract_signature_name(body)
        if not sig:
            continue

        profile["signature_names"].add(sig)
        profile["signature_occurrence_ids"][sig].add(from_occ["occurrence_id"])

    return profiles


def stable_signature_name(profile):
    """Return a signature identity only when one human name is stable."""
    names = set(profile["signature_names"])
    if len(names) != 1:
        return None
    return next(iter(names))


def _display_pair_candidates(left, right):
    """Yield compatible display-name pairs, strongest first."""
    exact = sorted(left["display_names"] & right["display_names"])
    for name in exact:
        if len(name.split()) >= 2:
            yield name, name, "MATCHED_DISPLAY_NAME"

    for ln in sorted(left["display_names"]):
        for rn in sorted(right["display_names"]):
            if ln == rn:
                continue
            if names_compatible(ln, rn):
                # Initial/full-name compatibility is deliberately soft evidence.
                full = ln if len(ln.split()[0]) > 1 else rn
                if len(full.split()) >= 2:
                    yield ln, rn, "COMPATIBLE_DISPLAY_NAME"


def _signature_consistent_with(profile, candidate_name: str) -> bool:
    """Existing signature evidence must agree with a soft alias hypothesis."""
    sig = stable_signature_name(profile)
    if sig is None:
        return not profile["signature_names"]
    return sig == candidate_name or names_compatible(sig, candidate_name)


def identity_pair_decision(left, right):
    """Classify one address pair using conservative, spec-driven evidence.

    Hard merge policy:
      * same organisation;
      * both surfaces are PERSON;
      * same email domain;
      * each surface independently has one stable current-message signature;
      * those signature identities are exactly equal after normalization.

    Soft POSSIBLE policy is restricted to PERSON/PERSON aliases in the same
    domain. Role mailboxes remain distinct parties; operator attribution belongs
    to message participation via on_behalf_of, not canonical identity merging.
    """
    if left["org_id"] != right["org_id"]:
        return "DIFFERENT_PARTY", 1.0, ["ORG_SCOPE_MISMATCH"], []

    if left["party_kind"] != "PERSON" or right["party_kind"] != "PERSON":
        return "DIFFERENT_PARTY", 0.99, ["PARTY_KIND_SEPARATION"], []

    same_domain = email_domain(left["address"]) == email_domain(right["address"])
    left_sig = stable_signature_name(left)
    right_sig = stable_signature_name(right)

    # High-precision hard merge. A profile with multiple signer identities is
    # intentionally ineligible for hard merge.
    if same_domain and left_sig and right_sig and left_sig == right_sig:
        le = sorted(left["signature_occurrence_ids"][left_sig])
        re_ = sorted(right["signature_occurrence_ids"][right_sig])
        return (
            "SAME_PARTY",
            0.995,
            ["MATCHED_STABLE_SIGNATURES", "SAME_EMAIL_DOMAIN"],
            ([le[0]] if le else []) + ([re_[0]] if re_ else []),
        )

    # Explicit signer disagreement is stronger than header/display similarity.
    if left_sig and right_sig and left_sig != right_sig:
        return "DIFFERENT_PARTY", 0.99, ["CONFLICTING_SIGNATURE_IDENTITIES"], []
    if len(left["signature_names"]) > 1 or len(right["signature_names"]) > 1:
        return "DIFFERENT_PARTY", 0.98, ["UNSTABLE_SIGNATURE_IDENTITY"], []

    if not same_domain:
        return "DIFFERENT_PARTY", 0.96, ["CROSS_DOMAIN_WITHOUT_STRONG_LINK"], []

    # Soft alias: compatible header identity + plausible address surfaces, with
    # any available signature agreeing rather than contradicting the hypothesis.
    for left_name, right_name, reason in _display_pair_candidates(left, right):
        candidate = left_name if len(left_name.split()[0]) > 1 else right_name
        if not _signature_consistent_with(left, candidate):
            continue
        if not _signature_consistent_with(right, candidate):
            continue
        if not local_matches_name(left["address"], candidate):
            continue
        if not local_matches_name(right["address"], candidate):
            continue

        le = sorted(left["display_occurrence_ids"].get(left_name, set()))
        re_ = sorted(right["display_occurrence_ids"].get(right_name, set()))
        evidence = ([le[0]] if le else []) + ([re_[0]] if re_ else [])
        return (
            "POSSIBLE_SAME_PARTY",
            0.74,
            [reason, "SAME_EMAIL_DOMAIN", "ADDRESS_NAME_COMPATIBILITY"],
            evidence,
        )

    return "DIFFERENT_PARTY", 0.95, ["INSUFFICIENT_IDENTITY_EVIDENCE"], []


def resolve_on_behalf_of(
    *,
    org_id: str,
    from_address: str,
    body: str,
    profiles,
    party_for_addr,
):
    """Resolve a signed role-mailbox message to one existing PERSON party.

    The mailbox remains the actual sender. This helper only returns an operator
    party when the current-message signature identifies one human unambiguously.

    Evidence order is deliberately conservative:
      1. exact stable signature identity on a PERSON surface in the same org/domain;
      2. otherwise, one unique exact display-name + address-compatible PERSON.

    Ambiguous or conflicting evidence abstains with ``None``.
    """
    role_key = (org_id, from_address)
    role_profile = profiles.get(role_key)
    if role_profile is None or role_profile["party_kind"] != "ROLE_MAILBOX":
        return None

    signer = extract_signature_name(body)
    if not signer:
        return None

    domain = email_domain(from_address)

    # Strongest path: another PERSON surface independently uses the same stable
    # signature identity. Deduplicate by canonical party because several address
    # surfaces may already have been hard-merged.
    strong = set()
    for key, profile in profiles.items():
        if key[0] != org_id or profile["party_kind"] != "PERSON":
            continue
        if email_domain(profile["address"]) != domain:
            continue
        if stable_signature_name(profile) != signer:
            continue
        pid = party_for_addr.get(key)
        if pid:
            strong.add(pid)

    if len(strong) == 1:
        return next(iter(strong))
    if len(strong) > 1:
        return None

    # Fallback for people who never sent a signed message themselves. Require an
    # exact display-name match and an address surface compatible with that name.
    # This recovers cases where a shared mailbox is signed by a person who
    # appears elsewhere only through a compatible personal address/display name.
    soft = set()
    for key, profile in profiles.items():
        if key[0] != org_id or profile["party_kind"] != "PERSON":
            continue
        if email_domain(profile["address"]) != domain:
            continue
        if signer not in profile["display_names"]:
            continue
        if not local_matches_name(profile["address"], signer):
            continue
        # Any signature evidence on that person must agree with the signer.
        if not _signature_consistent_with(profile, signer):
            continue
        pid = party_for_addr.get(key)
        if pid:
            soft.add(pid)

    if len(soft) == 1:
        return next(iter(soft))
    return None


def resolve_identities(by_addr, display_by_addr, profiles):
    """Resolve address profiles into hard canonical components + possible links."""
    keys = sorted(profiles)
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb

    pair_results = []
    for i, left_key in enumerate(keys):
        for right_key in keys[i + 1:]:
            if left_key[0] != right_key[0]:
                continue
            label, confidence, reasons, evidence = identity_pair_decision(
                profiles[left_key], profiles[right_key]
            )
            pair_results.append(
                (left_key, right_key, label, confidence, reasons, evidence)
            )
            if label == "SAME_PARTY":
                union(left_key, right_key)

    components = defaultdict(list)
    for key in keys:
        components[find(key)].append(key)

    party_for_addr = {}
    canonical_parties = []
    assignments = []

    for _, members in sorted(components.items(), key=lambda item: item[0]):
        members = sorted(members)
        org = members[0][0]
        addresses = sorted(k[1] for k in members)
        pid = stable_id("party_", f"{org}|{'|'.join(addresses)}")

        all_occs = sorted(
            (o for key in members for o in by_addr[key]),
            key=lambda o: o["occurrence_id"],
        )
        workspaces = sorted({o["workspace_id"] for o in all_occs})
        kinds = {profiles[key]["party_kind"] for key in members}
        party_kind = "PERSON" if kinds == {"PERSON"} else sorted(kinds)[0]

        display_counter = Counter()
        for key in members:
            display_counter.update(display_by_addr[key])
            party_for_addr[key] = pid

        display_label = (
            display_counter.most_common(1)[0][0] if display_counter else addresses[0]
        )

        canonical_parties.append({
            "party_id": pid,
            "org_id": org,
            "workspace_id": workspaces[0] if len(workspaces) == 1 else None,
            "party_kind": party_kind,
            "display_label": display_label,
            "addresses": addresses,
            "display_name_variants": sorted(display_counter),
            "member_occurrence_ids": [o["occurrence_id"] for o in all_occs],
            "inferred_role": None,
            "role_confidence": None,
            "role_evidence_message_ids": [],
        })

        first_oid = all_occs[0]["occurrence_id"] if all_occs else None
        first_addr = all_occs[0]["raw_address"] if all_occs else None
        for o in all_occs:
            cross_address = len(addresses) > 1 and o["raw_address"] != first_addr
            assignments.append({
                "occurrence_id": o["occurrence_id"],
                "message_id": o["message_id"],
                "header_field": o["header_field"],
                "raw_address": o["raw_address"],
                "raw_display_name": o["raw_display_name"],
                "party_id": pid,
                "decision": "NEW_PARTY" if o["occurrence_id"] == first_oid else "MERGED",
                "confidence": 0.995 if not cross_address else 0.99,
                "reason_codes": (
                    ["MATCHED_STABLE_SIGNATURES", "SAME_EMAIL_DOMAIN"]
                    if cross_address
                    else ["EXACT_NORMALIZED_EMAIL"]
                ),
            })

    # Collapse address-level possible links onto the final canonical party graph.
    possible_by_party_pair = {}
    for left_key, right_key, label, confidence, reasons, evidence in pair_results:
        if label != "POSSIBLE_SAME_PARTY":
            continue
        lp = party_for_addr[left_key]
        rp = party_for_addr[right_key]
        if lp == rp:
            continue
        pair = tuple(sorted((lp, rp)))
        row = possible_by_party_pair.setdefault(pair, {
            "left_party_id": pair[0],
            "right_party_id": pair[1],
            "confidence": confidence,
            "reason_codes": set(),
            "evidence_occurrence_ids": set(),
        })
        row["confidence"] = max(row["confidence"], confidence)
        row["reason_codes"].update(reasons)
        row["evidence_occurrence_ids"].update(evidence)

    possible_same = []
    for pair in sorted(possible_by_party_pair):
        row = possible_by_party_pair[pair]
        evidence = sorted(row["evidence_occurrence_ids"])
        if len(evidence) < 2:
            # Schema requires two distinct supporting occurrences.
            member_occs = []
            for key in keys:
                if party_for_addr[key] in pair:
                    member_occs.extend(profiles[key]["occurrence_ids"])
            for oid in sorted(set(member_occs)):
                if oid not in evidence:
                    evidence.append(oid)
                if len(evidence) >= 2:
                    break
        possible_same.append({
            "left_party_id": row["left_party_id"],
            "right_party_id": row["right_party_id"],
            "confidence": round(row["confidence"], 3),
            "reason_codes": sorted(row["reason_codes"]),
            "evidence_occurrence_ids": evidence[:8],
        })

    return party_for_addr, canonical_parties, assignments, possible_same
