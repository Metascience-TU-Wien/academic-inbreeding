# Copyright © 2026 TU Wien

"""Collect normalized name forms and detect transposed name fields."""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass

from acib.name_disambiguation.models import (
    AuthorRecord,
    NameVariant,
)
from acib.name_disambiguation.scoring.common import (
    compose_full_name,
    first_match,
    given_name_compatible,
    surname_compatible,
    unique_values,
)


@dataclass(frozen=True, slots=True)
class AuthorNames:
    """Normalized primary and variant name forms used during pair scoring.

    :param primary_surname: First available canonical surname.
    :param primary_given_name: First available canonical given name.
    :param surnames: Unique surname variants.
    :param given_names: Unique given-name variants.
    :param gender_given_names: Names retained for gender inference.
    :param full_names: Composed surname-first names.
    :param initials: Unique normalized initials.
    :param indexed_names: Unique normalized indexed names.
    :param variant_indexed_names: Indexed names from variants only.
    """

    """Normalized primary and variant name forms used during pair scoring."""

    primary_surname: str
    primary_given_name: str
    surnames: tuple[str, ...]
    given_names: tuple[str, ...]
    gender_given_names: tuple[str, ...]
    full_names: tuple[str, ...]
    initials: tuple[str, ...]
    indexed_names: tuple[str, ...]
    variant_indexed_names: tuple[str, ...]


def build_author_names(author: AuthorRecord) -> AuthorNames:
    """Collect normalized primary and variant name forms for one author.

    :param author: Parsed author profile.
    :return: Distinct name forms used by each scoring rule.
    """
    name_pairs = unique_values(
        (surname, given_name)
        for surname, given_name in itertools.chain(
            [(author.canonical_surname, author.canonical_given_name)],
            (
                (variant.canonical_surname, variant.canonical_given_name)
                for variant in author.name_variants
            ),
        )
        if surname or given_name
    )

    primary_surname, primary_given_name = next(
        (name_pair for name_pair in name_pairs if name_pair[0] or name_pair[1]),
        ("", ""),
    )

    surnames = unique_values(surname for surname, _ in name_pairs if surname)
    given_names = unique_values(given_name for _, given_name in name_pairs if given_name)
    gender_given_names = unique_values(
        given_name
        for given_name in itertools.chain(
            [author.given_name, author.canonical_given_name],
            *(variant_names(variant) for variant in author.name_variants),
        )
        if given_name
    )
    full_names = unique_values(
        compose_full_name(surname, given_name) for surname, given_name in name_pairs
    )
    initials = unique_values(
        value
        for value in itertools.chain(
            [author.canonical_initials],
            (variant.canonical_initials for variant in author.name_variants),
        )
        if value
    )
    indexed_names = unique_values(
        value
        for value in [
            author.canonical_indexed_name,
            *(variant.canonical_indexed_name for variant in author.name_variants),
        ]
        if value
    )
    variant_indexed_names = unique_values(
        variant.canonical_indexed_name
        for variant in author.name_variants
        if variant.canonical_indexed_name
    )

    return AuthorNames(
        primary_surname=primary_surname,
        primary_given_name=primary_given_name,
        surnames=surnames,
        given_names=given_names,
        gender_given_names=gender_given_names,
        full_names=full_names,
        initials=initials,
        indexed_names=indexed_names,
        variant_indexed_names=variant_indexed_names,
    )


def variant_names(variant: NameVariant) -> tuple[str, str]:
    """Return the raw and normalized given name for one variant.

    :param variant: Parsed author-name variant.
    :return: Raw and canonical given-name values.
    """
    return variant.given_name, variant.canonical_given_name


def _ordered_given_tokens(value: str) -> list[str]:
    return [token.rstrip(".") for token in re.split(r"[-\s]+", value) if token.rstrip(".")]


def _is_exact_name_field_swap(surnames: tuple[str, str], given_names: tuple[str, str]) -> bool:
    """Check for two distinct, spelled-out name fields in exactly reversed order.

    :param surnames: Normalized preferred or primary surnames in profile order.
    :param given_names: Normalized preferred or primary given names in profile order.
    :return: Whether both crossed fields match without initials or partial names.
    """
    left_surname, right_surname = surnames
    left_given, right_given = given_names
    if left_surname == right_surname or left_surname != right_given or right_surname != left_given:
        return False
    tokens = [_ordered_given_tokens(name) for name in given_names]
    return all(tokens) and all(
        len(token) > 1 and token.isalpha() for name_tokens in tokens for token in name_tokens
    )


def find_transposed_name_pair(
    left: AuthorNames,
    right: AuthorNames,
    *,
    compatible: Callable[[str, str], bool] | None = None,
) -> tuple[str, str] | None:
    """Find names compatible only after swapping surname and given-name fields.

    :param left: Name forms for the first author.
    :param right: Name forms for the second author.
    :param compatible: Optional stricter compatibility rule for the supplied fields.
    :return: Matched given/surname pair, or ``None``.
    """
    predicate = compatible or name_value_compatible
    for left_surname in left.surnames:
        for left_given_name in left.given_names:
            if not left_surname or not left_given_name:
                continue
            right_given_match = first_match(
                [left_surname],
                right.given_names,
                predicate=predicate,
            )
            if right_given_match is None:
                continue

            right_surname_match = first_match(
                [left_given_name],
                right.surnames,
                predicate=predicate,
            )
            if right_surname_match is None:
                continue

            return right_given_match[0], right_surname_match[0]
    return None


def name_value_compatible(left_value: str, right_value: str) -> bool:
    """Check whether two name values are compatible under either name rule.

    :param left_value: First normalized name value.
    :param right_value: Second normalized name value.
    :return: Whether surname or given-name compatibility holds.
    """
    if left_value == right_value:
        return True
    if surname_compatible(left_value, right_value):
        return True
    return given_name_compatible(left_value, right_value)
