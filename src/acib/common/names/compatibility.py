# Copyright © 2026 TU Wien

"""Compare name components and align tokens across person names."""

from __future__ import annotations

import re
from collections.abc import (
    Callable,
    Sequence,
)

from .normalization import (
    given_tokens,
    normalize_person_name,
    surname_tokens,
)

_FUSED_GIVEN_NAME_PREFIXES = {"maria": "maria", "mari": "maria"}
_FUSED_GIVEN_NAME_SUFFIXES = {
    "carmen": ("carmen",),
    "cruz": ("cruz",),
    "delcarmen": ("del", "carmen"),
    "delacruz": ("de", "la", "cruz"),
    "luz": ("luz",),
    "paz": ("paz",),
}
_GIVEN_NAME_ALIASES = {
    "gertrude": {"gerti"},
    "gerti": {"gertrude"},
    "uve": {"uwe"},
    "uwe": {"uve"},
    "urbaan": {"urbanus"},
    "urbanus": {"urbaan"},
}


def _fused_surname_form(surname: str) -> str:
    return "".join(token for token in re.split(r"[-\s]+", surname) if token)


def _is_exact_fused_surname_match(left: str, right: str) -> bool:
    fused_left = _fused_surname_form(left)
    fused_right = _fused_surname_form(right)
    if not fused_left or fused_left != fused_right:
        return False
    count_left = len([token for token in re.split(r"[-\s]+", left) if token])
    count_right = len([token for token in re.split(r"[-\s]+", right) if token])
    return count_left > 1 or count_right > 1


def surname_match_keys(surname: str) -> set[str]:
    """Return conservative tokens for candidate surname blocking.

    :param surname: Raw surname.
    :return: Normalized surname tokens and, for compounds, the fused form.
    """
    normalized = normalize_person_name(surname)
    if not normalized:
        return set()
    keys = {token for token in surname_tokens(normalized) if token}
    if len(keys) > 1:
        keys.add(_fused_surname_form(normalized))
    return keys


def surname_compatible(left: str, right: str) -> bool:
    """Apply the pipeline's exact and subset surname compatibility rules."""
    if not left or not right:
        return False
    normalized_left = normalize_person_name(left)
    normalized_right = normalize_person_name(right)
    if not normalized_left or not normalized_right:
        return False
    if normalized_left == normalized_right:
        return True
    if _is_exact_fused_surname_match(normalized_left, normalized_right):
        return True
    tokens_left = surname_tokens(normalized_left)
    tokens_right = surname_tokens(normalized_right)
    return tokens_left.issubset(tokens_right) or tokens_right.issubset(tokens_left)


def normalize_given_tokens(given_name: str) -> tuple[set[str], set[str]]:
    """Return full given-name tokens and initials, including joined forms."""
    tokens = given_tokens(given_name)
    full = {token for token in tokens if len(token) > 1}
    initials = {token[0] for token in tokens if len(token) == 1}
    if len(full) > 1:
        full.add("".join(sorted(full)))
    return full, initials


def split_fused_given_name(token: str) -> tuple[str, ...] | None:
    """Expand supported high-confidence fused given names."""
    for prefix, canonical_prefix in sorted(
        _FUSED_GIVEN_NAME_PREFIXES.items(), key=lambda item: len(item[0]), reverse=True
    ):
        if token.startswith(prefix):
            suffix_tokens = _FUSED_GIVEN_NAME_SUFFIXES.get(token[len(prefix) :])
            if suffix_tokens:
                return (canonical_prefix, *suffix_tokens)
    return None


def expand_given_name_variants(given_name: str) -> set[str]:
    """Return conservative opt-in alias and fused-name variants."""
    tokens = given_tokens(given_name)
    if not tokens:
        return set()
    variants = set(tokens)
    for token in tuple(tokens):
        variants.update(_GIVEN_NAME_ALIASES.get(token, set()))
        expanded = split_fused_given_name(token)
        if expanded:
            variants.update(expanded)
    expanded_joined = split_fused_given_name("".join(tokens))
    if expanded_joined:
        variants.update(expanded_joined)
    return variants


def given_name_compatible(
    left: str, right: str, *, enable_given_name_aliases: bool = False
) -> bool:
    """Compare given names using full-token, initial, and optional alias rules."""
    if not left or not right:
        return False
    full_left, initials_left = normalize_given_tokens(left)
    full_right, initials_right = normalize_given_tokens(right)
    if not (full_left or initials_left) or not (full_right or initials_right):
        return False
    if full_left & full_right:
        return True
    if initials_left and full_right and initials_left.issubset({token[0] for token in full_right}):
        return True
    if initials_right and full_left and initials_right.issubset({token[0] for token in full_left}):
        return True
    if not enable_given_name_aliases:
        return False
    alias_left = full_left | expand_given_name_variants(left)
    alias_right = full_right | expand_given_name_variants(right)
    return bool(
        alias_left & alias_right
        or initials_left
        and alias_right
        and initials_left.issubset({token[0] for token in alias_right})
        or initials_right
        and alias_left
        and initials_right.issubset({token[0] for token in alias_left})
    )


def incompatible_full_given_names(left: str, right: str) -> bool:
    """Identify disjoint fully spelled given names, ignoring initials."""
    full_left = {token for token in given_tokens(left) if len(token) > 1}
    full_right = {token for token in given_tokens(right) if len(token) > 1}
    if len(full_left) > 1:
        full_left.add("".join(sorted(full_left)))
    if len(full_right) > 1:
        full_right.add("".join(sorted(full_right)))
    return bool(full_left and full_right and full_left.isdisjoint(full_right))


def unmatched_name_tokens(
    left: Sequence[str], right: Sequence[str], *, compatible: Callable[[str, str], bool]
) -> tuple[list[str], list[str]]:
    """Return tokens left over after maximum one-to-one name alignment.

    :param left: First token sequence, including any repeated tokens.
    :param right: Second token sequence, including any repeated tokens.
    :param compatible: Token comparison policy for the calling rule.
    :return: Unmatched tokens from each side, in source order.
    """
    owners: dict[int, int] = {}

    def assign(left_index: int, visited: set[int]) -> bool:
        token = left[left_index]
        for right_index in sorted(range(len(right)), key=lambda index: token != right[index]):
            if right_index in visited or not compatible(token, right[right_index]):
                continue
            visited.add(right_index)
            if right_index not in owners or assign(owners[right_index], visited):
                owners[right_index] = left_index
                return True
        return False

    for index in range(len(left)):
        assign(index, set())
    matched_left = set(owners.values())
    return (
        [token for index, token in enumerate(left) if index not in matched_left],
        [token for index, token in enumerate(right) if index not in owners],
    )
