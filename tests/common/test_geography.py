# Copyright © 2026 TU Wien

import pytest

from acib.common.geography import CountryStatus, normalize_iso_country, resolve_country


@pytest.mark.parametrize(
    ("city", "country", "code", "iso3", "status"),
    [
        ("Graz", "Austria", "AT", "AUT", "consistent"),
        ("gRaZ", "Österreich", "aut", "AUT", "consistent"),
        ("Graz", "Austria", None, "AUT", "consistent"),
        (None, "Austria", "AT", "AUT", "country_only"),
        (None, "Austria", None, "AUT", "country_only"),
        ("Unknown city", "Austria", "AT", "AUT", "country_only"),
        ("Graz", None, "AT", "AUT", "derived_from_code"),
        (None, None, "AT", "AUT", "derived_from_code"),
        ("Unknown city", None, "AT", "AUT", "derived_from_code"),
        ("Graz", "Not a country", "AT", "AUT", "derived_from_code"),
        ("Graz", None, None, "AUT", "derived_from_city"),
        ("Graz", "Not a country", None, "AUT", "derived_from_city"),
        (None, "Graz", None, "AUT", "derived_from_country_field"),
        ("Graz", "Graz", "AT", "AUT", "derived_from_code"),
        ("Graz", "Australia", "AU", None, "conflict_city_country"),
        ("Salzburg", "France", "FR", None, "conflict_city_country"),
        ("Leipzig", "Austria", "AT", None, "conflict_city_country"),
        ("Graz", "Australia", None, None, "conflict_city_country"),
        ("Graz", None, "AU", None, "conflict_city_country"),
        ("Graz", "Austria", "AU", None, "conflict_country_code"),
        (None, "Austria", "AU", None, "conflict_country_code"),
        ("Salzburg", "Austria", "AT", "AUT", "consistent"),
        ("Salzburg", "Germany", "DE", "DEU", "consistent"),
        ("Salzburg", None, None, None, "unresolved"),
        ("Salzburg", None, "AT", "AUT", "derived_from_code"),
        ("Salzburg", "Argentina", None, None, "conflict_city_country"),
        ("Unknown city", None, None, None, "unresolved"),
        (None, "Not a country", None, None, "unresolved"),
        (None, None, None, None, "unresolved"),
        ("Graz", "Leipzig", None, None, "unresolved"),
        ("Graz", "Leipzig", "AT", None, "conflict_city_country"),
        ("Somewhere near Graz", None, None, None, "unresolved"),
        (None, None, "Namibia", None, "unresolved"),
        (None, None, "NA", "NAM", "derived_from_code"),
    ],
)
def test_resolve_affiliation_country(
    city: str | None,
    country: str | None,
    code: str | None,
    iso3: str | None,
    status: CountryStatus,
) -> None:
    """Keep ambiguous evidence visible and resolve countries only when supported."""
    resolution = resolve_country(city, country, code)
    assert resolution.iso3 == iso3
    assert resolution.status == status


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (" AT ", "AUT"),
        ("aut", "AUT"),
        ("Federal Republic of Germany", "DEU"),
        ("Turkey", "TUR"),
        ("Not Germany", None),
        ("Czechoslovakia", None),
        ("DDR", None),
    ],
)
def test_normalize_iso_country(value: str, expected: str | None) -> None:
    """Accept established names and codes, not substring or historical guesses."""
    assert normalize_iso_country(value) == expected
