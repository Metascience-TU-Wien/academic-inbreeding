# Copyright © 2026 TU Wien

"""Normalize geographic names and conservatively resolve affiliation countries."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from typing import Any, Literal, NamedTuple

import country_converter
import geonamescache
import pycountry

CityCountry = tuple[str, str]
CountryStatus = Literal[
    "consistent",
    "country_only",
    "derived_from_code",
    "derived_from_city",
    "derived_from_country_field",
    "conflict_city_country",
    "conflict_country_code",
    "unresolved",
]
AUSTRIA_ISO3 = "AUT"

_COUNTRY_ALIASES = {"österreich": "AUT", "deutschland": "DEU", "schweiz": "CHE"}
_MISSING = frozenset({"", "-", "n/a", "na", "nan", "none", "null", "unknown", "<na>"})
_UNRESTRICTED_WILDCARD = re.compile(r"(?<!\\)\.[*+]")


class CountryResolution(NamedTuple):
    """Resolved current ISO-3 code, if any, and its validation status."""

    iso3: str | None
    status: CountryStatus


def _normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


@lru_cache(maxsize=1)
def _country_lookup() -> tuple[Any, dict[str, str], dict[str, str]]:
    converter = country_converter.CountryConverter()
    iso2_by_iso3 = dict(zip(converter.data["ISO3"], converter.data["ISO2"], strict=True))
    direct = dict(_COUNTRY_ALIASES)
    for iso3, iso2 in iso2_by_iso3.items():
        direct[iso3.casefold()] = iso3
        direct[iso2.casefold()] = iso3
    return converter, direct, iso2_by_iso3


@lru_cache(maxsize=4096)
def normalize_country(country: str | None) -> str | None:
    """Convert a recognized country name or code to ISO 3166-1 alpha-3.

    :param country: Name or ISO code as reported in the data.
    :return: ISO alpha-3 code, or ``None`` for missing or unresolved values.
    """
    value = _normalize_text(country or "")
    if value in _MISSING:
        return None
    converter, direct, iso2_by_iso3 = _country_lookup()
    if code := direct.get(value):
        return code
    code = converter.convert(names=value, to="ISO3", not_found="")
    return code if isinstance(code, str) and code in iso2_by_iso3 else None


@lru_cache(maxsize=1)
def _cities_by_country() -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in geonamescache.GeonamesCache(min_city_population=500).get_cities().values():
        grouped[record["countrycode"]].append(record)
    return dict(grouped)


@lru_cache(maxsize=32)
def _city_aliases(iso2: str) -> dict[str, str]:
    aliases: dict[str, tuple[str, str]] = {}
    ambiguous: set[str] = set()
    for record in _cities_by_country().get(iso2, []):
        canonical = _normalize_text(record["name"])
        identity = str(record["geonameid"]), canonical
        for name in (record["name"], *record.get("alternatenames", [])):
            alias = _normalize_text(name)
            if alias and aliases.setdefault(alias, identity) != identity:
                ambiguous.add(alias)
    return {alias: name for alias, (_, name) in aliases.items() if alias not in ambiguous}


@lru_cache(maxsize=65536)
def normalize_city(city: str | None, iso3: str) -> str | None:
    """Normalize city text and resolve aliases within the specified country.

    :param city: Reported city.
    :param iso3: Normalized ISO alpha-3 country code.
    :return: A canonical or text-normalized city, or ``None`` if missing.
    """
    value = _normalize_text(city or "")
    if value in _MISSING:
        return None
    iso2 = _country_lookup()[2].get(iso3)
    return _city_aliases(iso2).get(value, value) if iso2 else value


def normalize_city_country(city: str | None, country: str | None) -> CityCountry | None:
    """Normalize an intact address without guessing missing fields.

    :param city: Reported city.
    :param country: Reported country paired with the city.
    :return: A normalized city and ISO alpha-3 pair, if both are available.
    """
    iso3 = normalize_country(country)
    if iso3 is not None and (name := normalize_city(city, iso3)) is not None:
        return name, iso3
    return None


def _exact(text: str | None) -> str:
    return unicodedata.normalize("NFC", text or "").strip().casefold()


@lru_cache(maxsize=1)
def _iso_codes() -> dict[str, str]:
    return {
        code.lower(): entry.alpha_3
        for entry in pycountry.countries
        for code in (entry.alpha_2, entry.alpha_3)
    }


@lru_cache(maxsize=1)
def _iso_names() -> dict[str, set[str]]:
    names: dict[str, set[str]] = defaultdict(set)
    for entry in pycountry.countries:
        for field in ("name", "official_name", "common_name"):
            if name := getattr(entry, field, None):
                names[_exact(name)].add(entry.alpha_3)
    return names


@lru_cache(maxsize=1)
def _country_aliases() -> tuple[dict[str, set[str]], list[tuple[re.Pattern[str], str]]]:
    """Index library aliases without accepting arbitrarily prefixed country text.

    :return: Exact converter names and bounded regexes, keyed to current ISO codes.
    """
    converter, _, _ = _country_lookup()
    names: dict[str, set[str]] = defaultdict(set)
    patterns = []
    for iso3, short, official, regex in converter.data[
        ["ISO3", "name_short", "name_official", "regex"]
    ].itertuples(index=False, name=None):
        if iso3.lower() not in _iso_codes():
            continue
        for name in (short, official):
            names[_exact(name)].add(iso3)
        if isinstance(regex, str) and regex and not _UNRESTRICTED_WILDCARD.search(regex):
            patterns.append((re.compile(regex, re.IGNORECASE), iso3))
    for name, iso3 in _COUNTRY_ALIASES.items():
        names[name].add(iso3)
    return names, patterns


@lru_cache(maxsize=1)
def _historical_country_names() -> frozenset[str]:
    return frozenset(
        _exact(text)
        for entry in pycountry.historic_countries
        for text in (entry.name, entry.name.partition(",")[0], entry.alpha_2, entry.alpha_3)
    )


@lru_cache(maxsize=4096)
def normalize_iso_country(country: str | None) -> str | None:
    """Validate a country name, recognized alias, or current ISO code.

    :param country: Original country text, not a city or address.
    :return: Current ISO alpha-3 country code, or ``None`` if not unambiguous.
    """
    key = _exact(country)
    if iso3 := _iso_codes().get(key):
        return iso3
    if key in _MISSING or key in _historical_country_names():
        return None
    matches = _iso_names().get(key) or _country_aliases()[0].get(key)
    if matches is None:
        matches = {iso3 for pattern, iso3 in _country_aliases()[1] if pattern.fullmatch(key)}
    return next(iter(matches)) if len(matches) == 1 else None


@lru_cache(maxsize=1)
def _exact_city_codes() -> dict[str, str | frozenset[str]]:
    """Index all exact GeoNames city aliases, including competing countries.

    :return: Country candidates per exact alias; a non-ISO code blocks inference.
    """
    aliases: dict[str, str | frozenset[str]] = {}
    for iso2, cities in _cities_by_country().items():
        code = _iso_codes().get(iso2.lower(), iso2)
        for city in cities:
            for name in (city["name"], *city["alternatenames"]):
                key = _exact(name)
                if key in _MISSING:
                    continue
                previous = aliases.get(key)
                if previous is None:
                    aliases[key] = code
                elif isinstance(previous, str) and previous != code:
                    aliases[key] = frozenset((previous, code))
                elif isinstance(previous, frozenset) and code not in previous:
                    aliases[key] = previous | {code}
    return aliases


def _city_candidates(city: str | None) -> frozenset[str]:
    values = _exact_city_codes().get(_exact(city))
    return frozenset((values,)) if isinstance(values, str) else values or frozenset()


@lru_cache(maxsize=16384)
def resolve_country(
    city: str | None,
    country: str | None,
    country_code: str | None,
) -> CountryResolution:
    """Resolve focal-affiliation country evidence without overwriting conflicts.

    :param city: Original city name.
    :param country: Original country field, which may contain a city name.
    :param country_code: Original country-code field.
    :return: A current ISO-3 code and status, or no code for a conflict or unresolved row.
    """
    name_iso = normalize_iso_country(country)
    code_iso = _iso_codes().get(_exact(country_code))
    if name_iso and code_iso and name_iso != code_iso:
        return CountryResolution(None, "conflict_country_code")
    city_codes = _city_candidates(city) if _exact(city) not in _MISSING else frozenset()
    misplaced_codes = (
        _city_candidates(country)
        if not name_iso and _exact(country) not in _MISSING
        else frozenset()
    )
    if iso3 := name_iso or code_iso:
        if any(codes and iso3 not in codes for codes in (city_codes, misplaced_codes)):
            return CountryResolution(None, "conflict_city_country")
        status: CountryStatus = (
            "derived_from_code" if not name_iso else "consistent" if city_codes else "country_only"
        )
        return CountryResolution(iso3, status)
    city_evidence: tuple[tuple[frozenset[str], frozenset[str], CountryStatus], ...] = (
        (city_codes, misplaced_codes, "derived_from_city"),
        (misplaced_codes, city_codes, "derived_from_country_field"),
    )
    for codes, other, derived_status in city_evidence:
        if len(codes) == 1 and (not other or codes <= other):
            candidate = next(iter(codes))
            if _iso_codes().get(candidate.lower()) == candidate:
                return CountryResolution(candidate, derived_status)
    return CountryResolution(None, "unresolved")
