# Copyright © 2026 TU Wien

"""Normalize and parse source fields used as disambiguation evidence."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from acib.name_disambiguation.parsing import parse_embedded_json

from .names import normalize_person_name

_PLACEHOLDER_VALUES = {
    "",
    "nan",
    "none",
    "null",
    "undefined",
    "n/a",
    "na",
}


def normalize_text(value: Any) -> str:
    """Normalize free text and drop known placeholder values.

    :param value: Source text-like value.
    :return: Normalized text or empty string for placeholders.
    """
    text = normalize_person_name(str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()

    if text.lower() in _PLACEHOLDER_VALUES:
        return ""

    return text


def normalize_country(value: Any) -> str:
    """Normalize country codes or names for evidence comparisons.

    :param value: Country-like value.
    :return: Uppercase short code or normalized country name.
    """
    candidate = str(value or "").strip()

    if not candidate or candidate.lower() in _PLACEHOLDER_VALUES:
        return ""

    if len(candidate) <= 3 and candidate.isalpha():
        return candidate.upper()

    return normalize_text(candidate)


def normalize_identifier(value: Any) -> str:
    """Normalize identifier-like values while preserving numeric precision.

    :param value: Scalar identifier value.
    :return: Normalized identifier or empty string for missing values.
    """
    if value is None:
        return ""

    if isinstance(value, bool):
        return str(value)

    if isinstance(value, int):
        return str(value)

    if isinstance(value, float):
        if pd.isna(value):
            return ""

        if value.is_integer():
            return str(int(value))

        candidate = format(value, ".15g")

    else:
        candidate = str(value).strip()

    if not candidate or candidate.lower() in _PLACEHOLDER_VALUES:
        return ""

    candidate = candidate.strip().strip("[]{}()\"'")

    candidate = re.sub(
        r"\s+",
        "",
        candidate,
    )

    if candidate.lower() in _PLACEHOLDER_VALUES:
        return ""

    return candidate


def parse_collection_field(value: Any) -> list[str]:
    """
    Parse a scalar, list, or JSON-ish field into string values.

    Recursion is restricted to types that this function explicitly
    knows how to terminate. This prevents infinite recursion for
    unsupported Python-literal types while preserving the existing
    behavior for strings, numbers, collections, and mappings.

    :param value: Scalar or nested collection representation.
    :return: Flattened string values.
    """
    if value is None:
        return []

    if isinstance(value, (int, bool)):
        return [str(value)]

    if isinstance(value, float) and pd.isna(value):
        return []

    if isinstance(value, float):
        return [str(value)]

    if isinstance(value, (list, tuple, set)):
        items: list[str] = []

        for entry in value:
            items.extend(parse_collection_field(entry))

        return items

    if isinstance(value, dict):
        dict_items: list[str] = []

        for entry in value.values():
            dict_items.extend(parse_collection_field(entry))

        return dict_items

    candidate = str(value).strip()

    if not candidate or candidate.lower() in _PLACEHOLDER_VALUES:
        return []

    parsed = parse_embedded_json(candidate)

    if (
        parsed is not None
        and parsed != candidate
        and isinstance(
            parsed,
            (
                str,
                int,
                float,
                bool,
                list,
                tuple,
                set,
                dict,
            ),
        )
    ):
        return parse_collection_field(parsed)

    if re.search(r"[;|\n]", candidate):
        candidate_items: list[str] = []

        for part in re.split(
            r"[;|\n]",
            candidate,
        ):
            candidate_items.extend(parse_collection_field(part))

        return candidate_items

    return [candidate.strip().strip("[]{}()\"'")]


def parse_identifier_collection(
    value: Any,
) -> set[str]:
    """
    Parse one or many identifier values into a normalized set.

    Recursion is restricted to types this function explicitly
    supports. This avoids cycles caused by unsupported literal
    values while preserving the existing normalization behavior.

    :param value: Scalar or collection of identifier values.
    :return: Unique normalized identifier strings.
    """
    if value is None:
        return set()

    if isinstance(value, (int, bool)):
        normalized = normalize_identifier(value)

        return {normalized} if normalized else set()

    if isinstance(value, float) and pd.isna(value):
        return set()

    if isinstance(value, float):
        normalized = normalize_identifier(value)

        return {normalized} if normalized else set()

    if isinstance(value, (list, tuple, set)):
        values: set[str] = set()

        for entry in value:
            values.update(parse_identifier_collection(entry))

        return values

    candidate = str(value).strip()

    if not candidate or candidate.lower() in _PLACEHOLDER_VALUES:
        return set()

    parsed = parse_embedded_json(candidate)

    if (
        parsed is not None
        and parsed != candidate
        and isinstance(
            parsed,
            (
                str,
                int,
                float,
                bool,
                list,
                tuple,
                set,
            ),
        )
    ):
        return parse_identifier_collection(parsed)

    if re.search(r"[;,|]", candidate):
        candidate_values: set[str] = set()

        for part in re.split(
            r"[;,|]",
            candidate,
        ):
            normalized = normalize_identifier(part)

            if normalized:
                candidate_values.add(normalized)

        return candidate_values

    normalized = normalize_identifier(candidate)

    return {normalized} if normalized else set()


def canonical_first_name(value: str) -> str:
    """Return the first fully spelled token in a normalized name.

    :param value: Given-name text.
    :return: First noninitial token, or empty string.
    """
    tokens = [token for token in normalize_text(value).split() if len(token) > 1]

    return tokens[0] if tokens else ""


def extract_publication_field_values(
    row_dict: dict[str, Any],
    *,
    exact_keys: tuple[str, ...] = (),
    contains: tuple[str, ...] = (),
    normalizer: Any,
) -> set[str]:
    """Extract normalized values from matching keys in a publication row.

    :param row_dict: Source publication row as a mapping.
    :param exact_keys: Exact source-key names to include.
    :param contains: Key fragments that select additional source fields.
    :param normalizer: Function applied to each flattened source value.
    :return: Nonempty normalized values.
    """
    values: set[str] = set()

    for key, value in row_dict.items():
        lowered_key = key.lower()

        if lowered_key in exact_keys or any(token in lowered_key for token in contains):
            for item in parse_collection_field(value):
                normalized = normalizer(item)

                if normalized:
                    values.add(normalized)

    return values
