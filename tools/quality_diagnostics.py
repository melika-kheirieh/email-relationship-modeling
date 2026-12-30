"""Pure development diagnostics used to assemble the quality report."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict


def histogram(values):
    counts = Counter(values)
    return {str(key): counts[key] for key in sorted(counts)}


def party_diagnostics(parties, possible_same, address_profiles):
    by_kind = Counter(p.get("party_kind") or "UNKNOWN" for p in parties)
    by_org = Counter(p.get("org_id") or "UNKNOWN" for p in parties)
    addresses_per_party = [len(p.get("addresses") or []) for p in parties]
    occurrences_per_party = [
        len(p.get("member_occurrence_ids") or []) for p in parties
    ]

    profiles_per_org = Counter(p.get("org_id") for p in address_profiles)
    candidate_pairs = sum(n * (n - 1) // 2 for n in profiles_per_org.values())
    unresolved = len(possible_same)

    return {
        "canonical_party_count": len(parties),
        "canonical_party_count_by_kind": dict(sorted(by_kind.items())),
        "canonical_party_count_by_org": dict(sorted(by_org.items())),
        "addresses_per_party": {
            "histogram": histogram(addresses_per_party),
            "min": min(addresses_per_party) if addresses_per_party else 0,
            "max": max(addresses_per_party) if addresses_per_party else 0,
            "mean": (
                statistics.mean(addresses_per_party)
                if addresses_per_party
                else 0.0
            ),
        },
        "occurrences_per_party": {
            "histogram": histogram(occurrences_per_party),
            "min": min(occurrences_per_party) if occurrences_per_party else 0,
            "max": max(occurrences_per_party) if occurrences_per_party else 0,
            "mean": (
                statistics.mean(occurrences_per_party)
                if occurrences_per_party
                else 0.0
            ),
        },
        "unresolved_pairs": {
            "count": unresolved,
            "denominator": candidate_pairs,
            "rate": unresolved / candidate_pairs if candidate_pairs else 0.0,
            "denominator_definition": (
                "all same-organisation address-profile pairs evaluated by the resolver"
            ),
        },
    }


def thread_diagnostics(participants):
    sizes = Counter(row.get("thread_id") for row in participants)
    values = list(sizes.values())
    return {
        "thread_count": len(sizes),
        "thread_size_distribution": {
            "histogram": histogram(values),
            "min": min(values) if values else 0,
            "max": max(values) if values else 0,
            "mean": statistics.mean(values) if values else 0.0,
            "median": statistics.median(values) if values else 0.0,
        },
    }


def subgroup_prediction_diagnostics(tones, field):
    grouped = defaultdict(list)
    for row in tones:
        grouped[str(row.get(field) or "UNKNOWN")].append(row)

    result = {}
    for key, rows in sorted(grouped.items()):
        scored = [row for row in rows if row.get("verdict") == "SCORED"]
        result[key] = {
            "messages": len(rows),
            "scored": len(scored),
            "insufficient_evidence": len(rows) - len(scored),
            "coverage": len(scored) / len(rows) if rows else 0.0,
        }
    return result


def dyad_symmetrisation(profiles):
    by_key = {
        (
            profile.get("org_id"),
            profile.get("workspace_id"),
            profile.get("from_party_id"),
            profile.get("to_party_id"),
        ): profile
        for profile in profiles
    }
    both = identical = 0
    seen = set()
    for key, profile in by_key.items():
        org, workspace, from_party, to_party = key
        pair_key = (org, workspace, *sorted((from_party, to_party)))
        if pair_key in seen:
            continue
        seen.add(pair_key)
        reverse = by_key.get((org, workspace, to_party, from_party))
        if reverse is None:
            continue
        if (profile.get("n_scored_messages") or 0) >= 3 and (
            reverse.get("n_scored_messages") or 0
        ) >= 3:
            both += 1
            if (
                profile.get("tone") is not None
                and profile.get("tone") == reverse.get("tone")
            ):
                identical += 1
    return {
        "numerator": identical,
        "denominator": both,
        "rate": identical / both if both else 0.0,
    }
