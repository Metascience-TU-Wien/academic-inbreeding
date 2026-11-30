# Copyright © 2026 TU Wien

"""Normalize geographic names without inferring or correcting their country."""

from __future__ import annotations

import unicodedata
from collections import defaultdict
from functools import lru_cache
from typing import Any

import country_converter
import geonamescache

CityCountry = tuple[str, str]

_COUNTRY_ALIASES = {"österreich": "AUT", "deutschland": "DEU", "schweiz": "CHE"}
_MISSING = frozenset({"", "-", "n/a", "na", "nan", "none", "null", "unknown", "<na>"})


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
