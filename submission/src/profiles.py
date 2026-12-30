from __future__ import annotations

import statistics
from datetime import datetime, timezone
from typing import Mapping, Sequence

AXES = ("formality", "warmth", "directness", "urgency", "deference")
ACTS = ("REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL")


def parse_timestamp(value: str | None) -> float | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, OverflowError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    try:
        return dt.timestamp()
    except (OSError, OverflowError, ValueError):
        return None


def timestamp_bounds(
    message_ids: Sequence[str],
    date_by_mid: Mapping[str, str | None],
) -> tuple[str | None, str | None]:
    """Return original ISO values at the chronological, timezone-aware bounds."""
    valid = []
    for mid in message_ids:
        value = date_by_mid.get(mid)
        timestamp = parse_timestamp(value)
        if value and timestamp is not None:
            valid.append((timestamp, value, mid))
    if not valid:
        return None, None
    valid.sort()
    return valid[0][1], valid[-1][1]


def recency_weights(
    message_ids: Sequence[str],
    date_by_mid: Mapping[str, str | None],
) -> tuple[dict[str, float], str]:
    """Return deterministic bounded timestamp-based recency weights.

    Recency is applied only when every scored observation has a valid timestamp
    and the dyad spans more than one instant. Otherwise all observations receive
    weight 1.0 rather than inventing an ordering for missing/ambiguous dates.

    When active, weights vary linearly from 0.5 for the oldest observation to
    1.0 for the newest. This makes recent messages matter more without allowing
    the latest message to dominate the relationship profile.
    """
    mids = list(message_ids)
    parsed = {mid: parse_timestamp(date_by_mid.get(mid)) for mid in mids}

    if not mids or any(parsed[mid] is None for mid in mids):
        return {mid: 1.0 for mid in mids}, "uniform_fallback_missing_timestamp"

    values = [parsed[mid] for mid in mids]
    oldest = min(values)
    newest = max(values)

    if newest <= oldest:
        return {mid: 1.0 for mid in mids}, "uniform_fallback_zero_timespan"

    span = newest - oldest
    weights = {
        mid: 0.5 + 0.5 * ((parsed[mid] - oldest) / span)
        for mid in mids
    }
    return weights, "linear_timestamp_recency_0.5_to_1.0"


def aggregate_directional_profile(
    scored_message_ids: Sequence[str],
    tone_by_mid: Mapping[str, dict],
    date_by_mid: Mapping[str, str | None],
):
    """Aggregate one ordered dyad.

    Tone and communicative-act prevalence use the same bounded recency weights.
    Stability deliberately remains the unweighted population standard deviation:
    it describes historical variability rather than only recent variability.
    """
    scored = list(scored_message_ids)
    if len(scored) < 3:
        raise ValueError("a scored relationship profile needs at least 3 observations")

    weights, weighting_method = recency_weights(scored, date_by_mid)
    weight_sum = sum(weights.values())

    tone = {}
    per_axis_stddev = {}
    for axis in AXES:
        values = [tone_by_mid[mid]["tone"][axis] for mid in scored]
        weighted_sum = sum(
            weights[mid] * tone_by_mid[mid]["tone"][axis]
            for mid in scored
        )
        tone[axis] = round(weighted_sum / weight_sum, 3)
        per_axis_stddev[axis] = (
            round(statistics.pstdev(values), 3)
            if len(values) > 1
            else 0.0
        )

    acts_distribution = {}
    for act in ACTS:
        weighted_presence = sum(
            weights[mid]
            for mid in scored
            if act in (tone_by_mid[mid].get("acts") or [])
        )
        if weighted_presence:
            acts_distribution[act] = round(weighted_presence / weight_sum, 4)

    stability = {
        "per_axis_stddev": per_axis_stddev,
        "trend": None,
        "method": "unweighted_population_stddev",
        "recency_weighting": {
            "method": weighting_method,
            "oldest_weight": 0.5 if weighting_method.startswith("linear_") else 1.0,
            "newest_weight": 1.0,
            "fallback": "uniform_if_any_timestamp_missing_or_timespan_is_zero",
        },
    }

    return tone, acts_distribution, stability
