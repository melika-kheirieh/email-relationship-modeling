"""Development-only temporal diagnostics for relationship-tone profiles."""

from __future__ import annotations

import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Mapping, Sequence

from submission.src.profiles import AXES, parse_timestamp

try:
    from .quality_diagnostics import histogram
except ImportError:
    from quality_diagnostics import histogram


TREND_MIN_SCORED = 6
TREND_MIN_SPAN_DAYS = 30
TREND_MIN_SIDE_SUPPORT = 3


def temporal_span_days(
    message_ids: Sequence[str],
    date_by_mid: Mapping[str, str | None],
) -> float | None:
    """Return the full valid time span, or None if any timestamp is unusable."""
    mids = list(message_ids)
    if not mids:
        return None
    parsed = [parse_timestamp(date_by_mid.get(mid)) for mid in mids]
    if any(value is None for value in parsed):
        return None
    return (max(parsed) - min(parsed)) / 86400


def temporal_trend_eligibility(
    message_ids: Sequence[str],
    date_by_mid: Mapping[str, str | None],
):
    """Evaluate whether an ordered dyad supports descriptive early/late analysis."""
    mids = sorted(set(message_ids))
    result = {
        "eligible": False,
        "reason": None,
        "n_scored": len(mids),
        "span_days": None,
        "split_at": None,
        "early_message_ids": [],
        "late_message_ids": [],
    }
    if len(mids) < TREND_MIN_SCORED:
        result["reason"] = "insufficient_samples"
        return result

    parsed = {mid: parse_timestamp(date_by_mid.get(mid)) for mid in mids}
    if any(parsed[mid] is None for mid in mids):
        result["reason"] = "missing_or_invalid_timestamps"
        return result

    ordered = sorted(mids, key=lambda mid: (parsed[mid], mid))
    oldest = parsed[ordered[0]]
    newest = parsed[ordered[-1]]
    span_days = temporal_span_days(ordered, date_by_mid)
    result["span_days"] = span_days
    if span_days < TREND_MIN_SPAN_DAYS:
        result["reason"] = "insufficient_time_span"
        return result

    midpoint = oldest + (newest - oldest) / 2
    early = [mid for mid in ordered if parsed[mid] <= midpoint]
    late = [mid for mid in ordered if parsed[mid] > midpoint]
    result["split_at"] = datetime.fromtimestamp(
        midpoint,
        tz=timezone.utc,
    ).isoformat()
    result["early_message_ids"] = early
    result["late_message_ids"] = late

    if len(early) < TREND_MIN_SIDE_SUPPORT:
        result["reason"] = "insufficient_early_support"
        return result
    if len(late) < TREND_MIN_SIDE_SUPPORT:
        result["reason"] = "insufficient_late_support"
        return result

    result["eligible"] = True
    return result


def early_late_tone_delta(eligibility, tone_by_mid: Mapping[str, dict]):
    """Return unweighted late-minus-early axis deltas for an eligible profile."""
    if not eligibility.get("eligible"):
        raise ValueError("early/late deltas require an eligible temporal split")

    early = eligibility["early_message_ids"]
    late = eligibility["late_message_ids"]
    return {
        axis: round(
            statistics.mean(tone_by_mid[mid]["tone"][axis] for mid in late)
            - statistics.mean(tone_by_mid[mid]["tone"][axis] for mid in early),
            3,
        )
        for axis in AXES
    }


def temporal_trend_diagnostics(profiles, tone_rows, date_by_mid):
    """Summarise eligibility for numeric early/late analysis without claims."""
    tone_by_mid = {row["message_id"]: row for row in tone_rows}
    sample_counts = [profile["n_scored_messages"] for profile in profiles]
    spans = []
    valid_temporal_ordering = 0
    rejection_reasons = Counter()
    deltas = []

    for profile in profiles:
        mids = list((profile.get("provenance") or {}).get("message_ids") or [])
        span = temporal_span_days(mids, date_by_mid)
        if span is not None:
            spans.append(span)
            if span > 0:
                valid_temporal_ordering += 1

        eligibility = temporal_trend_eligibility(mids, date_by_mid)
        if eligibility["eligible"]:
            deltas.append(early_late_tone_delta(eligibility, tone_by_mid))
        else:
            rejection_reasons[eligibility["reason"]] += 1

    span_buckets = {
        "zero": sum(span == 0 for span in spans),
        "gt_0_lt_7_days": sum(0 < span < 7 for span in spans),
        "7_to_lt_30_days": sum(7 <= span < 30 for span in spans),
        "30_to_lt_60_days": sum(30 <= span < 60 for span in spans),
        "at_least_60_days": sum(span >= 60 for span in spans),
    }
    delta_summary = {}
    for axis in AXES:
        values = [delta[axis] for delta in deltas]
        delta_summary[axis] = {
            "support": len(values),
            "mean": round(statistics.mean(values), 3) if values else None,
            "median": statistics.median(values) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }

    return {
        "total_directional_profiles": len(profiles),
        "scored_sample_count_distribution": histogram(sample_counts),
        "profiles_with_enough_scored_samples": sum(
            count >= TREND_MIN_SCORED for count in sample_counts
        ),
        "profiles_with_valid_temporal_ordering": valid_temporal_ordering,
        "time_span_days": {
            "valid_profiles": len(spans),
            "min": round(min(spans), 3) if spans else None,
            "median": round(statistics.median(spans), 3) if spans else None,
            "mean": round(statistics.mean(spans), 3) if spans else None,
            "max": round(max(spans), 3) if spans else None,
            "buckets": span_buckets,
        },
        "eligible_for_numeric_early_late_analysis": len(deltas),
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "early_late_delta_summary": delta_summary,
        "methodology": {
            "minimum_scored_observations": TREND_MIN_SCORED,
            "minimum_time_span_days": TREND_MIN_SPAN_DAYS,
            "minimum_observations_per_side": TREND_MIN_SIDE_SUPPORT,
            "split": "calendar_midpoint_of_oldest_and_newest_scored_observation",
            "delta": "unweighted_late_mean_minus_early_mean_per_tone_axis",
            "interpretation": "development_numeric_diagnostic_not_production_trend",
        },
        "production_trend_policy": "remain_null_without_stronger_longitudinal_semantics",
    }
