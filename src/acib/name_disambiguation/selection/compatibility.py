# Copyright © 2026 TU Wien

"""Specific ASJC fallback evidence for final cluster selection."""

import re
from itertools import combinations

import pandas as pd

from acib.common.names import _p4_full_given_names_compatible, split_name
from acib.common.subjects import normalize_organization_name, organization_names
from acib.constants import UNIVERSITY_NAME
from acib.name_disambiguation.asjc import level_two_asjc_code
from acib.name_disambiguation.models import AuthorRecord
from acib.name_disambiguation.name_alignment import align_shifted_preferred_surname
from acib.name_disambiguation.normalization import strip_parenthesized_given_name_text
from acib.name_disambiguation.scoring.context import PublicationEvidenceIndex
from acib.name_matching.constants import ORGANIZATION_NAME
from acib.name_matching.matching import (
    _first_full_given_name,
    _structured_variant_match,
)

ASJC_SPECIFIC_COMPATIBILITY = frozenset(
    {(1105, 2303), (1203, 3310), (2404, 2726), (1909, 2205), (2741, 3614)}
)
_HISTORY = 1202
_ENVIRONMENTAL_MANAGEMENT_POLICY_AND_LAW = 2308
_PSYCHOLOGY = 3200
_SOCIAL_SCIENCES = 3300
_SOCIOLOGY_AND_POLITICAL_SCIENCE = 3312
_INSTITUTIONAL_STAFF_LINKS = {
    ("fh burgenland", "dep energie and umwelt"): (
        _ENVIRONMENTAL_MANAGEMENT_POLICY_AND_LAW,
        _SOCIAL_SCIENCES,
    ),
    ("karl franzens uni graz", "institut fur psychologie"): (_PSYCHOLOGY, _SOCIAL_SCIENCES),
}
_REPORTED_SPECIFIC_COMPATIBILITY = frozenset(
    {
        (1106, 2916),
        (1110, 2303),
        (1111, 2404),
        (_HISTORY, 3317),
        (1303, 3003),
        (2216, 3305),
        (2712, 2916),
        (2724, 2916),
        (3204, 3304),
    }
)
REPORTED_COMPATIBILITY_STAFF_CODES = frozenset(
    code for pair in _REPORTED_SPECIFIC_COMPATIBILITY for code in pair
) | {_HISTORY, _SOCIOLOGY_AND_POLITICAL_SCIENCE}


def specific_compatibility_pairs(staff: set[int], scopus: set[int]) -> list[tuple[int, int]]:
    """Find explicit links, ordered as staff code and Scopus code.

    :param staff: Staff ASJC codes.
    :param scopus: Actual publication and profile ASJC codes.
    :return: Sorted matching pairs without inferred or transitive links.
    """
    return _matching_explicit_pairs(staff, scopus, ASJC_SPECIFIC_COMPATIBILITY)


def institutional_compatibility_links(
    authors: pd.DataFrame, staff_codes: set[int]
) -> set[tuple[int, int]]:
    """Find directional fallback links for an explicitly listed institution and unit.

    :param authors: Candidate rows carrying one researcher's Staff metadata.
    :param staff_codes: Actually inferred Staff ASJC codes.
    :return: Applicable links from a Staff code to a Scopus parent code.
    """
    if not {UNIVERSITY_NAME, ORGANIZATION_NAME}.issubset(authors.columns):
        return set()
    universities = {
        normalize_organization_name(value)
        for value in authors[UNIVERSITY_NAME].dropna().unique()
        if isinstance(value, str) and value.strip()
    }
    if len(universities) != 1:
        return set()
    university = next(iter(universities))
    rules = {
        unit: pair
        for (institution, unit), pair in _INSTITUTIONAL_STAFF_LINKS.items()
        if institution == university and pair[0] in staff_codes
    }
    if not rules:
        return set()
    return {
        rules[unit]
        for value in authors[ORGANIZATION_NAME]
        for label in organization_names(value)
        if (unit := normalize_organization_name(label)) in rules
    }


def _matching_explicit_pairs(
    staff: set[int], scopus: set[int], links: frozenset[tuple[int, int]]
) -> list[tuple[int, int]]:
    return sorted(
        (left, right)
        for a, b in links
        for left, right in ((a, b), (b, a))
        if left in staff and right in scopus
    )


def history_compatibility_pairs(staff: set[int], scopus: set[int]) -> list[tuple[int, int]]:
    """Match the two explicit History links without inferring other links.

    :param staff: Actual Staff codes.
    :param scopus: All reported profile and publication codes for one cluster.
    :return: Applicable links oriented from Staff to Scopus.
    """
    pairs = []
    if _HISTORY in staff:
        if _SOCIOLOGY_AND_POLITICAL_SCIENCE in scopus:
            pairs.append((_HISTORY, _SOCIOLOGY_AND_POLITICAL_SCIENCE))
        branch = {code for code in scopus if level_two_asjc_code(code) == _SOCIAL_SCIENCES}
        if branch == {_SOCIAL_SCIENCES}:
            pairs.append((_HISTORY, _SOCIAL_SCIENCES))
    if _SOCIOLOGY_AND_POLITICAL_SCIENCE in staff and _HISTORY in scopus:
        pairs.append((_SOCIOLOGY_AND_POLITICAL_SCIENCE, _HISTORY))
    return pairs


def reported_compatibility_pairs(staff: set[int], scopus: set[int]) -> list[tuple[int, int]]:
    """Match the History rules and the pairs approved for raw Scopus evidence.

    :param staff: Explicit Staff ASJC codes.
    :param scopus: All reported profile and publication ASJC codes for the cluster.
    :return: Matching pairs oriented from Staff to Scopus.
    """
    return sorted(
        history_compatibility_pairs(staff, scopus)
        + _matching_explicit_pairs(staff, scopus, _REPORTED_SPECIFIC_COMPATIBILITY)
    )


def _first(value: str) -> str:
    raw = re.split(r"[\s-]+", strip_parenthesized_given_name_text(value).strip())[0]
    return _first_full_given_name(raw) if "." not in raw else ""


def matching_first_names(staff_name: str, profiles: list[AuthorRecord]) -> set[str]:
    """Find profiles whose first given name has spelled-out staff agreement.

    :param staff_name: Staff name in surname-first form.
    :param profiles: Candidate profiles for one staff record.
    :return: Identifiers supported by ordered name evidence.
    """
    expected = _first(split_name(staff_name)[1] or "")
    if not expected:
        return set()
    preferred = [p for p in profiles if p.canonical_preferred_given_name]
    aligned: dict[str, set[str]] = {}
    for left, right in combinations(preferred, 2):
        match = align_shifted_preferred_surname(left, right, preferred)
        if match:
            for profile, given in zip((left, right), match.given_names, strict=True):
                aligned.setdefault(profile.author_id, set()).add(_first(given))
    result: set[str] = set()
    for profile in profiles:
        primary = _first(profile.given_name or (split_name(profile.name)[1] or ""))
        forms = aligned.get(profile.author_id, {primary})
        if (
            primary
            and any(
                name
                and _p4_full_given_names_compatible(expected, name, enable_given_name_aliases=False)
                for name in forms
            )
            or not primary
            and _structured_variant_match(
                staff_name, pd.Series(profile.raw), enable_given_name_aliases=False
            )
        ):
            result.add(profile.author_id)
    return result


def has_own_target_publication(
    index: PublicationEvidenceIndex | None, author_id: str, targets: set[str]
) -> bool:
    """Check direct target IDs on a profile's own position in a publication.

    :param index: Publication evidence, including intact source slots.
    :param author_id: Active Scopus profile identifier.
    :param targets: Target university affiliation identifiers.
    :return: Whether an intact own slot names the target.
    """
    if index is None or not targets:
        return False
    for eid in index.author_articles.get(author_id, ()):
        for authors, affiliations in index.article_address_rows.get(eid, ()):
            for owner, slot in zip(authors.split(";"), affiliations.split(";"), strict=True):
                owner = owner.strip()
                if index.author_aliases.get(owner, owner) == author_id and not targets.isdisjoint(
                    part.strip() for part in slot.split("-")
                ):
                    return True
    return False
