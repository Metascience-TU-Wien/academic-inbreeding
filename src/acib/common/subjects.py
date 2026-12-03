# Copyright © 2026 TU Wien

"""Infer ASJC subject evidence from organization and faculty names."""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from collections.abc import Iterable
from typing import Any

from acib.common.asjc_refinements import (
    is_administrative_unit,
    lacks_general_asjc_equivalent,
    match_organization_asjc,
)

ASJC_PARENT_LABELS = {
    1100: "Agricultural and Biological Sciences",
    1200: "Arts and Humanities",
    1300: "Biochemistry, Genetics and Molecular Biology",
    1400: "Business, Management and Accounting",
    1500: "Chemical Engineering",
    1600: "Chemistry",
    1700: "Computer Science",
    1800: "Decision Sciences",
    1900: "Earth and Planetary Sciences",
    2000: "Economics, Econometrics and Finance",
    2100: "Energy",
    2200: "Engineering",
    2300: "Environmental Science",
    2400: "Immunology and Microbiology",
    2500: "Materials Science",
    2600: "Mathematics",
    2700: "Medicine",
    2800: "Neuroscience",
    2900: "Nursing",
    3000: "Pharmacology, Toxicology and Pharmaceutics",
    3100: "Physics and Astronomy",
    3200: "Psychology",
    3300: "Social Sciences",
    3400: "Veterinary",
    3500: "Dentistry",
    3600: "Health Professions",
}


def map_institute_to_subjects(inst_name: Any) -> list[str]:
    """Return broad Scopus subject labels for an organization value.

    :param inst_name: Structured or serialized organization information.
    :return: Sorted labels for the inferred ASJC parents.
    """
    codes = map_organization_to_asjc_codes(inst_name)
    labels = {ASJC_PARENT_LABELS.get(parent_code(code)) for code in codes}
    return sorted(label for label in labels if label)


def map_organization_to_asjc_codes(
    value: object, *, university_name: str | None = None
) -> list[int]:
    """Classify independent units and use the most informative level of each hierarchy.

    :param value: Structured or serialized organization information.
    :param university_name: Institution for verified institution-specific units.
    :return: Sorted, distinct ASJC codes supported by the organization evidence.
    """
    university = normalize_organization_name(university_name or "")
    return sorted(
        {code for path in _organization_paths(value) for code in _classify_path(path, university)}
    )


def _organization_paths(value: object) -> Iterable[tuple[str, ...]]:
    """Retain ordered paths while treating other organization labels as separate units.

    :param value: A label, hierarchy, collection, or serialized organization cell.
    :return: Normalized paths in broad-to-specific order.
    """
    parsed = parse_literal(value)
    if isinstance(parsed, dict) and parsed.get("type") == "ordered":
        if path := tuple(filter(None, map(normalize_organization_name, extract_names(parsed)))):
            yield path
    elif isinstance(parsed, dict) and "value" in parsed:
        yield from _organization_paths(parsed["value"])
    elif isinstance(parsed, (list, tuple, set)):
        for item in parsed:
            yield from _organization_paths(item)
    else:
        for name in extract_names(parsed):
            if label := normalize_organization_name(name):
                yield (label,)


def _classify_path(path: tuple[str, ...], university: str) -> set[int]:
    """Use direct evidence first and inherit only an unambiguous general field.

    :param path: Normalized path ending in the observed unit.
    :param university: Normalized institution name.
    :return: Supported codes, or no codes for an administrative or ambiguous unit.
    """
    leaf = path[-1]
    if is_administrative_unit(leaf):
        return set()
    if codes := match_organization_asjc(leaf, university, ancestors=path[:-1]):
        return set(codes)
    if lacks_general_asjc_equivalent(leaf):
        return set()
    for label in reversed(path[:-1]):
        if is_administrative_unit(label) or lacks_general_asjc_equivalent(label):
            return set()
        if codes := match_organization_asjc(label, university, allow_institution_rule=False):
            parents = {parent_code(code) for code in codes}
            return parents if len(parents) == 1 else set()
    return set()


def organization_names(value: Any) -> list[str]:
    """Extract unique organization names from structured or serialized labels.

    :param value: Organization labels or paths.
    :return: Unique names in input order.
    """
    return list(dict.fromkeys(extract_names(parse_literal(value))))


def parse_literal(value: Any) -> Any:
    """Parse a JSON or Python-literal cell without executing expressions.

    :param value: Structured or serialized cell value.
    :return: Parsed value, original text, or ``None`` for missing data.
    """
    if value is None or isinstance(value, (dict, list, tuple, set)):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>"}:
        return None
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(text)
        except (TypeError, ValueError, SyntaxError):
            continue
    return text


def extract_names(value: Any) -> Iterable[str]:
    """Walk a parsed organization value and yield its nonempty names.

    :param value: Parsed organization data.
    :return: The names in the supplied structure.
    """
    if isinstance(value, dict):
        if "value" in value:
            yield from extract_names(value["value"])
        elif "name" in value:
            yield from extract_names(value["name"])
        else:
            for item in value.values():
                yield from extract_names(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from extract_names(item)
    elif isinstance(value, str) and (text := value.strip()):
        yield text


def normalize_organization_name(value: str) -> str:
    """Normalize accents, case, and separators for organization word matches.

    :param value: An organization or institution name.
    :return: Normalized name with single-space token boundaries.
    """
    normalized = unicodedata.normalize("NFKD", value)
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    normalized = normalized.lower().replace("&", " and ").replace("ß", "ss")
    return re.sub(r"[^a-z0-9]+", " ", normalized).strip()


def parent_code(code: int) -> int:
    """Return the general ASJC category represented by a code.

    :param code: An ASJC category code.
    :return: Its hundred-level parent, or the input if it has no such parent.
    """
    return (code // 100) * 100 if code >= 1000 else code
