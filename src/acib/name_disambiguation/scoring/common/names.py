# Copyright © 2026 TU Wien

"""Normalize and compare name components and initials for disambiguation."""

from __future__ import annotations

from collections.abc import Iterable

from acib.common.names import (
    given_name_compatible as _shared_given_name_compatible,
    given_tokens,
    incompatible_full_given_names as _shared_incompatible_full_given_names,
    surname_compatible as _shared_surname_compatible,
    surname_tokens,
)
from acib.name_disambiguation.normalization import normalize_disambiguation_name

_SURNAME_PARTICLES = {
    "da",
    "de",
    "del",
    "della",
    "den",
    "der",
    "di",
    "dos",
    "du",
    "la",
    "le",
    "van",
    "von",
}


def normalize_person_name(value: str) -> str:
    """Normalize a person name with the legacy transliteration order.

    :param value: Name text to normalize.
    :return: Lowercase text after legacy transliteration and punctuation removal.
    """
    return normalize_disambiguation_name(value)


def given_name_compatible(left: str, right: str) -> bool:
    """Compare names with the legacy compatibility function's normalization.

    :param left: First given-name value.
    :param right: Second given-name value.
    :return: Whether the values are compatible.
    """
    return _shared_given_name_compatible(left.strip(), right.strip())


def surname_compatible(left: str, right: str) -> bool:
    """Compare surnames with the legacy compatibility function's normalization.

    :param left: First surname value.
    :param right: Second surname value.
    :return: Whether the values are compatible.
    """
    return _shared_surname_compatible(left.strip(), right.strip())


def incompatible_full_given_names(left: str, right: str) -> bool:
    """Check full-name conflict after legacy edge-whitespace handling.

    :param left: First given-name value.
    :param right: Second given-name value.
    :return: Whether both full names are incompatible.
    """
    return _shared_incompatible_full_given_names(left.strip(), right.strip())


def compose_full_name(surname: str, given_name: str) -> str:
    """Compose a surname-first full name when both parts are present.

    :param surname: Family name.
    :param given_name: Given name.
    :return: ``surname, given_name`` or an empty string.
    """
    if not surname or not given_name:
        return ""
    return f"{surname}, {given_name}"


def core_surname_tokens_from_values(values: Iterable[str]) -> set[str]:
    """Collect normalized surname tokens excluding common particles.

    :param values: Surname variants.
    :return: Unique nonparticle surname tokens.
    """
    tokens: set[str] = set()

    for value in values:
        tokens.update(
            token for token in surname_tokens(value) if token and token not in _SURNAME_PARTICLES
        )

    return tokens


def full_given_tokens(values: Iterable[str]) -> set[str]:
    """Collect tokens representing fully spelled given names.

    :param values: Given-name variants.
    :return: Unique tokens longer than an initial.
    """
    tokens: set[str] = set()

    for value in values:
        tokens.update(token for token in given_tokens(value) if len(token) > 1)

    return tokens


def full_given_names_conflict(
    left_values: Iterable[str],
    right_values: Iterable[str],
) -> bool:
    """Check whether every full-name combination is incompatible.

    :param left_values: Given-name variants for the first profile.
    :param right_values: Given-name variants for the second profile.
    :return: Whether all full-name pairs conflict.
    """
    left_full = [value for value in left_values if full_given_tokens([value])]

    right_full = [value for value in right_values if full_given_tokens([value])]

    if not left_full or not right_full:
        return False

    return all(
        incompatible_full_given_names(left_value, right_value)
        for left_value in left_full
        for right_value in right_full
    )


def best_initials_pair(
    left_values: Iterable[str],
    right_values: Iterable[str],
) -> tuple[str, str] | None:
    """Select the first pair with the greatest shared-initial count.

    :param left_values: Initials variants for the first profile.
    :param right_values: Initials variants for the second profile.
    :return: Best pair, or ``None`` when either side is empty.
    """
    best_pair: tuple[str, str] | None = None
    best_score = -1

    for left_value in left_values:
        for right_value in right_values:
            score = count_shared_initials(
                left_value,
                right_value,
            )

            if score > best_score:
                best_pair = (
                    left_value,
                    right_value,
                )
                best_score = score

    return best_pair


def count_shared_initials(
    left: str,
    right: str,
) -> int:
    """Count distinct initials present on both sides, independent of order.

    :param left: First initials string.
    :param right: Second initials string.
    :return: Number of shared distinct characters.
    """
    return len(set(left) & set(right))


def initials_conflict(
    left_values: Iterable[str],
    right_values: Iterable[str],
) -> bool:
    """Check whether all nonempty initials combinations conflict.

    :param left_values: Initials variants for the first profile.
    :param right_values: Initials variants for the second profile.
    :return: Whether no pair shares an initial.
    """
    left_list = [value for value in left_values if value]

    right_list = [value for value in right_values if value]

    if not left_list or not right_list:
        return False

    for left_value in left_list:
        for right_value in right_list:
            if (
                count_shared_initials(
                    left_value,
                    right_value,
                )
                > 0
            ):
                return False

    return True
