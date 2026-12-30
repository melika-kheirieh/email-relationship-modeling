import math
from datetime import datetime, timedelta, timezone

from submission.src.profiles import (
    aggregate_directional_profile,
    recency_weights,
    timestamp_bounds,
)
from tools.temporal_diagnostics import (
    early_late_tone_delta,
    temporal_trend_eligibility,
)


def _row(value, acts=None):
    return {
        "tone": {
            "formality": value,
            "warmth": value,
            "directness": value,
            "urgency": value,
            "deference": value,
        },
        "acts": acts or [],
    }


def test_linear_recency_weights_are_bounded_and_timestamp_based():
    mids = ["old", "middle", "new"]
    dates = {
        "old": "2026-01-01T00:00:00+00:00",
        "middle": "2026-01-02T00:00:00+00:00",
        "new": "2026-01-03T00:00:00+00:00",
    }

    weights, method = recency_weights(mids, dates)

    assert method == "linear_timestamp_recency_0.5_to_1.0"
    assert weights["old"] == 0.5
    assert weights["middle"] == 0.75
    assert weights["new"] == 1.0


def test_recent_message_influences_profile_without_dominating():
    mids = ["old", "middle", "new"]
    dates = {
        "old": "2026-01-01T00:00:00+00:00",
        "middle": "2026-01-02T00:00:00+00:00",
        "new": "2026-01-03T00:00:00+00:00",
    }
    tones = {
        "old": _row(1),
        "middle": _row(1),
        "new": _row(5, acts=["REQUEST"]),
    }

    tone, acts, stability = aggregate_directional_profile(
        mids,
        tones,
        dates,
    )

    # Unweighted mean would be 2.333; bounded recency moves it toward the
    # recent message without replacing the relationship history.
    assert tone["warmth"] == 2.778
    assert acts["REQUEST"] == 0.4444
    assert stability["trend"] is None
    assert stability["method"] == "unweighted_population_stddev"
    assert stability["recency_weighting"]["method"] == (
        "linear_timestamp_recency_0.5_to_1.0"
    )

    expected_sd = math.sqrt(((1 - 7 / 3) ** 2 * 2 + (5 - 7 / 3) ** 2) / 3)
    assert stability["per_axis_stddev"]["warmth"] == round(expected_sd, 3)


def test_missing_timestamp_falls_back_to_uniform_mean():
    mids = ["a", "b", "c"]
    dates = {
        "a": "2026-01-01T00:00:00+00:00",
        "b": None,
        "c": "2026-01-03T00:00:00+00:00",
    }
    tones = {
        "a": _row(1),
        "b": _row(1),
        "c": _row(5),
    }

    tone, _, stability = aggregate_directional_profile(
        mids,
        tones,
        dates,
    )

    assert tone["formality"] == 2.333
    assert stability["recency_weighting"]["method"] == (
        "uniform_fallback_missing_timestamp"
    )


def test_zero_timespan_falls_back_to_uniform_weights():
    mids = ["a", "b", "c"]
    dates = {
        mid: "2026-01-01T00:00:00+00:00"
        for mid in mids
    }

    weights, method = recency_weights(mids, dates)

    assert method == "uniform_fallback_zero_timespan"
    assert weights == {"a": 1.0, "b": 1.0, "c": 1.0}


def test_timestamp_bounds_compare_instants_not_iso_strings():
    dates = {
        # Lexically earlier, but chronologically later after applying -02:00.
        "later": "2026-01-01T23:30:00-02:00",
        "earlier": "2026-01-02T00:00:00+00:00",
    }

    assert timestamp_bounds(["later", "earlier"], dates) == (
        dates["earlier"],
        dates["later"],
    )


def _dates(day_offsets):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return {
        f"m{index}": (start + timedelta(days=day)).isoformat()
        for index, day in enumerate(day_offsets)
    }


def test_temporal_trend_rejects_too_few_observations():
    dates = _dates([0, 10, 20, 30, 40])

    result = temporal_trend_eligibility(list(dates), dates)

    assert result["eligible"] is False
    assert result["reason"] == "insufficient_samples"


def test_temporal_trend_rejects_insufficient_time_span():
    dates = _dates([0, 1, 2, 3, 4, 5])

    result = temporal_trend_eligibility(list(dates), dates)

    assert result["eligible"] is False
    assert result["reason"] == "insufficient_time_span"


def test_temporal_trend_rejects_sparse_side_of_time_window():
    dates = _dates([0, 1, 2, 3, 4, 30])

    result = temporal_trend_eligibility(list(dates), dates)

    assert result["early_message_ids"] == ["m0", "m1", "m2", "m3", "m4"]
    assert result["late_message_ids"] == ["m5"]
    assert result["eligible"] is False
    assert result["reason"] == "insufficient_late_support"


def test_temporal_trend_balanced_split_is_eligible_and_deterministic():
    dates = _dates([0, 5, 10, 30, 35, 40])
    mids = list(reversed(dates))

    first = temporal_trend_eligibility(mids, dates)
    second = temporal_trend_eligibility(list(dates), dates)

    assert first == second
    assert first["eligible"] is True
    assert first["reason"] is None
    assert first["early_message_ids"] == ["m0", "m1", "m2"]
    assert first["late_message_ids"] == ["m3", "m4", "m5"]


def test_temporal_trend_rejects_invalid_timestamp():
    dates = _dates([0, 5, 10, 30, 35, 40])
    dates["m3"] = "not-a-timestamp"

    result = temporal_trend_eligibility(list(dates), dates)

    assert result["eligible"] is False
    assert result["reason"] == "missing_or_invalid_timestamps"


def test_early_late_tone_delta_is_numeric_late_minus_early():
    dates = _dates([0, 5, 10, 30, 35, 40])
    eligibility = temporal_trend_eligibility(list(dates), dates)
    tones = {
        mid: _row(1 if mid in {"m0", "m1", "m2"} else 4)
        for mid in dates
    }

    delta = early_late_tone_delta(eligibility, tones)

    assert delta == {
        "formality": 3,
        "warmth": 3,
        "directness": 3,
        "urgency": 3,
        "deference": 3,
    }
