# Copyright © 2026 TU Wien

"""Resolve supported name-field shifts for preferred-name scoring."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from acib.common.names import surname_tokens, unmatched_name_tokens
from acib.constants import RESEARCHER_ID
from acib.name_matching.constants import RESEARCHER_GIVEN_NAME, RESEARCHER_SURNAME

from .models import AuthorRecord
from .normalization import normalize_disambiguation_name


@dataclass(frozen=True, slots=True)
class PreferredNameAlignment:
    """Preferred given names aligned for conflict detection and eligible initials evidence.

    :param given_names: Aligned given names in the input pair order.
    :param shifted_token: Normalized surname token removed from the given-name field.
    :param source: Evidence supporting the field assignment.
    :param crossed_fields: Whether both displaced tokens were reassigned with full corroboration.
    """

    given_names: tuple[str, str]
    shifted_token: str
    source: str
    crossed_fields: bool = False


def align_preferred_names_for_scoring(
    left: AuthorRecord, right: AuthorRecord, batch: Sequence[AuthorRecord] = ()
) -> PreferredNameAlignment | None:
    """Resolve corroborated shifts for pair scoring, leaving picker inputs untouched.

    :param left: First profile with preferred names and staff metadata.
    :param right: Second profile with preferred names and staff metadata.
    :param batch: Other profiles in the same researcher batch.
    :return: An alignment with its applicable scoring scope, or no alignment if unsupported.
    """
    return align_shifted_preferred_surname(left, right, batch) or _align_crossed_name_tokens(
        left, right, batch
    )


def _align_crossed_name_tokens(
    left: AuthorRecord, right: AuthorRecord, batch: Sequence[AuthorRecord]
) -> PreferredNameAlignment | None:
    """Reassign crossed tokens only when the complete staff name supports one direction.

    :param left: First preferred-name profile.
    :param right: Second preferred-name profile.
    :param batch: Profiles carrying additional staff metadata for this researcher.
    :return: The aligned given names if exactly one direction is fully supported.
    """
    witnesses = _same_researcher_profiles(left, right, batch)
    if not left.raw.get(RESEARCHER_ID) or left.raw.get(RESEARCHER_ID) != right.raw.get(
        RESEARCHER_ID
    ):
        return None

    staff_surnames = _staff_name_values((left, right, *witnesses), RESEARCHER_SURNAME)
    staff_given_names = _staff_name_values((left, right, *witnesses), RESEARCHER_GIVEN_NAME)
    if len(staff_surnames) != 1 or len(staff_given_names) != 1:
        return None
    staff_surname = next(iter(staff_surnames))
    staff_given = next(iter(staff_given_names))
    expected_given = staff_given.split()
    if (
        len(staff_surname) <= 1
        or not staff_surname.isalpha()
        or not expected_given
        or staff_surname in expected_given
        or not all(len(token) > 1 and token.isalpha() for token in expected_given)
    ):
        return None

    alignments = []
    for reference, crossed, reverse in ((left, right, False), (right, left, True)):
        if (
            reference.canonical_preferred_surname != staff_surname
            or reference.canonical_preferred_given_name != staff_given
        ):
            continue
        moved_given = crossed.canonical_preferred_surname
        tokens = crossed.canonical_preferred_given_name.split()
        if (
            moved_given == staff_surname
            or moved_given not in expected_given
            or tokens.count(staff_surname) != 1
        ):
            continue
        tokens[tokens.index(staff_surname)] = moved_given
        if not _has_unique_complete_given_alignment(expected_given, tokens):
            continue
        # Use the actual observed tokens, not the staff expansions, for the conflict check.
        aligned = " ".join(tokens)
        alignments.append(
            PreferredNameAlignment(
                (aligned, staff_given) if reverse else (staff_given, aligned),
                staff_surname,
                f"staff fields ({RESEARCHER_SURNAME}, {RESEARCHER_GIVEN_NAME})",
                crossed_fields=True,
            )
        )
    return alignments[0] if len(alignments) == 1 else None


def _has_unique_complete_given_alignment(expected: list[str], observed: list[str]) -> bool:
    """Match full tokens exactly, then require a unique match for each remaining initial.

    :param expected: Fully spelled-out reference tokens.
    :param observed: Tokens preserved after reassigning the crossed fields.
    :return: Whether every token is accounted for without ambiguous initials.
    """
    if len(expected) != len(observed) or len(set(expected)) != len(expected):
        return False
    remaining_expected, remaining_observed = unmatched_name_tokens(
        expected, observed, compatible=str.__eq__
    )
    expected_initials = [token[0] for token in remaining_expected]
    return (
        len(set(expected_initials)) == len(expected_initials)
        and all(len(token) == 1 and token.isalpha() for token in remaining_observed)
        and sorted(expected_initials) == sorted(remaining_observed)
    )


def _staff_name_values(profiles: Sequence[AuthorRecord], field: str) -> set[str]:
    return {
        " ".join(normalize_disambiguation_name(raw).split())
        for author in profiles
        if (raw := author.raw.get(field, "").strip())
    }


def _same_researcher_profiles(
    left: AuthorRecord, right: AuthorRecord, batch: Sequence[AuthorRecord]
) -> list[AuthorRecord]:
    researcher_id = left.raw.get(RESEARCHER_ID)
    if not researcher_id or researcher_id != right.raw.get(RESEARCHER_ID):
        return []
    return [profile for profile in batch if profile.raw.get(RESEARCHER_ID) == researcher_id]


def align_shifted_preferred_surname(
    left: AuthorRecord,
    right: AuthorRecord,
    batch: Sequence[AuthorRecord] = (),
) -> PreferredNameAlignment | None:
    """Resolve a unique trailing surname token with corroborating split fields.

    :param left: First profile with the original preferred names and staff metadata.
    :param right: Second profile with the original preferred names and staff metadata.
    :param batch: Candidate profiles eligible to corroborate missing staff fields.
    :return: An alignment for conflict scoring, or no alignment if unsupported.
    """
    left_id = left.raw.get(RESEARCHER_ID)
    right_id = right.raw.get(RESEARCHER_ID)
    if left_id and right_id and left_id != right_id:
        return None

    left_given = left.canonical_preferred_given_name.split()
    right_given = right.canonical_preferred_given_name.split()
    if (
        not left_given
        or not right_given
        or len(left_given[0]) <= 1
        or not left_given[0].isalpha()
        or left_given[0] != right_given[0]
    ):
        return None

    directions = [
        (shifted, given, reverse)
        for shifted, other, given, other_given, reverse in (
            (left, right, left_given, right_given, False),
            (right, left, right_given, left_given, True),
        )
        if len(given) > 1
        and len(given[-1]) > 1
        and given[-1].isalpha()
        and given[-1] == other.canonical_preferred_surname
        and given.count(given[-1]) == 1
        and given[-1] not in other_given
    ]
    if len(directions) != 1:
        return None

    shifted, given, reverse = directions[0]
    token = given[-1]
    compound = surname_tokens(shifted.canonical_preferred_surname)
    if not all(component.isalpha() for component in compound) or token in compound:
        return None
    compound.add(token)
    source = _compound_surname_source(
        left, right, batch, compound=compound, first_name=given[0], shifted_token=token
    )
    if source is None:
        return None
    aligned = " ".join(given[:-1])
    return PreferredNameAlignment(
        (" ".join(left_given), aligned) if reverse else (aligned, " ".join(right_given)),
        token,
        source,
    )


def _compound_surname_source(
    left: AuthorRecord,
    right: AuthorRecord,
    batch: Sequence[AuthorRecord],
    *,
    compound: set[str],
    first_name: str,
    shifted_token: str,
) -> str | None:
    """Use consistent staff fields first and a separate profile only for missing fields.

    :param left: First profile carrying researcher metadata.
    :param right: Second profile carrying researcher metadata.
    :param batch: Profiles from which to find a separate witness.
    :param compound: Exact expected normalized compound surname tokens.
    :param first_name: Identical first given-name token from both profiles.
    :param shifted_token: Token that must not be listed as a researcher's given name.
    :return: Diagnostic evidence source, if one supports the proposed alignment.
    """
    same_batch = _same_researcher_profiles(left, right, batch)
    has_surname = False
    staff_given: set[tuple[str, ...]] = set()
    for author in (left, right, *same_batch):
        raw_surname = author.raw.get(RESEARCHER_SURNAME, "").strip()
        raw_given = author.raw.get(RESEARCHER_GIVEN_NAME, "").strip()
        if raw_surname:
            if surname_tokens(normalize_disambiguation_name(raw_surname)) != compound:
                return None
            has_surname = True
        if raw_given:
            given = tuple(normalize_disambiguation_name(raw_given).split())
            if not given or given[0] != first_name or shifted_token in given:
                return None
            staff_given.add(given)
    if len(staff_given) > 1:
        return None
    if has_surname and staff_given:
        return f"staff fields ({RESEARCHER_SURNAME}, {RESEARCHER_GIVEN_NAME})"

    pair_ids = {left.author_id, right.author_id, ""}
    witnesses: set[str] = set()
    for author in same_batch:
        if author.author_id in pair_ids:
            continue
        if surname_tokens(author.canonical_preferred_surname) != compound:
            continue
        witness_given = author.canonical_preferred_given_name.split()
        if witness_given and witness_given[0] == first_name and shifted_token not in witness_given:
            witnesses.add(author.author_id)
    if not witnesses:
        return None
    return "same-batch Scopus preferred profile(s): " + ", ".join(sorted(witnesses))
