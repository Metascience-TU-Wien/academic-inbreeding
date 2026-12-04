# Copyright © 2026 TU Wien

"""Specific ASJC fallback evidence for final cluster selection."""

import re
from itertools import combinations

import pandas as pd

from acib.common.names import _p4_full_given_names_compatible, split_name
from acib.name_matching.matching import (
    _first_full_given_name,
    _structured_variant_match,
)

from .models import AuthorRecord
from .name_alignment import align_shifted_preferred_surname
from .normalization import strip_parenthesized_given_name_text
from .scoring_context import PublicationEvidenceIndex

ASJC_SPECIFIC_COMPATIBILITY = frozenset(
    {(1105, 2303), (1203, 3310), (2404, 2726), (1909, 2205), (2741, 3614)}
)


def specific_compatibility_pairs(staff: set[int], scopus: set[int]) -> list[tuple[int, int]]:
    """Find explicit links, ordered as staff code and Scopus code.

    :param staff: Staff ASJC codes.
    :param scopus: Actual publication and profile ASJC codes.
    :return: Sorted matching pairs without inferred or transitive links.
    """
    return sorted(
        (left, right)
        for a, b in ASJC_SPECIFIC_COMPATIBILITY
        for left, right in ((a, b), (b, a))
        if left in staff and right in scopus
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
