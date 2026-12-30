"""Normalization contract tests. Implementation fixtures, not benchmark data."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from src.normalization import (
    normalize_identifier,
    parse_amount_minor,
    parse_iso_or_named_date,
    parse_percentage_decimal,
    parse_quantity,
    parse_version,
    UNIT_SINGULAR,
)

from tests.embeddings.hybrid.fixtures import IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK

assert IMPLEMENTATION_FIXTURES_EXCLUDED_FROM_BENCHMARK is True


def test_percentage_equivalent_surface_forms() -> None:
    assert parse_percentage_decimal("5.50") == parse_percentage_decimal("5.5")
    assert parse_percentage_decimal("5.5") == Decimal("0.0550")
    assert parse_percentage_decimal("5.5") != parse_percentage_decimal("6")


def test_amount_usd_comma_and_dollar_sign() -> None:
    assert parse_amount_minor("1,000") == parse_amount_minor("1000")
    assert parse_amount_minor("1,000") == 100000
    assert parse_amount_minor("1000.00") == 100000


def test_equivalent_dates_normalize() -> None:
    assert parse_iso_or_named_date("2026-06-12") == date(2026, 6, 12)
    assert parse_iso_or_named_date("12 June 2026") == date(2026, 6, 12)
    assert parse_iso_or_named_date("June 12, 2026") == date(2026, 6, 12)
    assert parse_iso_or_named_date("12 June 2026") != parse_iso_or_named_date("19 June 2026")


def test_slash_dates_are_not_normalized() -> None:
    assert parse_iso_or_named_date("6/12/2026") is None
    assert parse_iso_or_named_date("12/6/2026") is None


def test_unit_singular_table_only() -> None:
    assert UNIT_SINGULAR["copies"] == "copy"
    assert UNIT_SINGULAR["hours"] == "hour"
    assert "day" not in UNIT_SINGULAR
    assert parse_quantity("1,000") == parse_quantity("1000")


def test_version_unambiguous_integer() -> None:
    assert parse_version("2") == 2
    assert parse_version("v2") is None


def test_identifier_namespace_preserved() -> None:
    assert normalize_identifier("t-441") == "T-441"
    assert normalize_identifier("T-441") != normalize_identifier("T-442")
    assert normalize_identifier("EVT-123") != normalize_identifier("T-123")
