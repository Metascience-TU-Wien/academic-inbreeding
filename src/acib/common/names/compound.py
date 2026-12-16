# Copyright © 2026 TU Wien

"""Compare compound names and evaluate constrained component realignments."""

from __future__ import annotations

import re
import unicodedata

from .compatibility import (
    expand_given_name_variants,
    given_name_compatible,
    incompatible_full_given_names,
    surname_compatible,
    unmatched_name_tokens,
)
from .normalization import (
    given_tokens,
    normalize_person_name,
    split_name,
    surname_tokens,
)

_P4_GIVEN_NAME_VARIANTS = {
    "chris": {"christopher"},
    "christopher": {"chris"},
    "dieter": {"dietrich"},
    "dietrich": {"dieter"},
    "ellen": {"eleonora"},
    "eleonora": {"ellen"},
    "hans": {"johann"},
    "johann": {"hans"},
    "emeric": {"emery"},
    "emery": {"emeric"},
    "helmut": {"helmuth"},
    "helmuth": {"helmut"},
    "philip": {"philipp"},
    "philipp": {"philip"},
    "susanna": {"susanne"},
    "susanne": {"susanna"},
    "sophie": {"sophia"},
    "sophia": {"sophie"},
}


def _p4_given_name_tokens(given_name: str) -> set[str]:
    """Return P4 given-name tokens with controlled initial-plus-token joining.

    :param given_name: Given-name component.
    :return: Original full tokens and safe joined forms.
    """
    tokens = [token.rstrip(".") for token in re.split(r"[-\s]+", given_name) if token]
    variants = {token for token in tokens if len(token) > 1}
    variants.update(
        f"{token}{tokens[index + 1]}"
        for index, token in enumerate(tokens[:-1])
        if len(token) == 1 and len(tokens[index + 1]) > 1
    )
    return variants


def _p4_aligned_given_name_text(given_name: str, shifted_surname_tokens: set[str]) -> str:
    """Remove relocated surname tokens while preserving given-token order.

    :param given_name: Original given-name component.
    :param shifted_surname_tokens: Tokens classified as relocated surname parts.
    :return: Aligned given-name text.
    """
    tokens = [token.rstrip(".") for token in re.split(r"[-\s]+", given_name) if token]
    return " ".join(token for token in tokens if token not in shifted_surname_tokens)


def _p4_spelling_variant(left: str, right: str) -> bool:
    """Recognize a one-edit spelling variation with matching initial evidence.

    Only tokens of at least four characters and with the same first character
    qualify. Edits at the final character are excluded. The caller separately
    requires compatible surnames.

    :param left: First full given-name token.
    :param right: Second full given-name token.
    :return: Whether the tokens differ by exactly one insertion, deletion, or
        substitution.
    """
    if min(len(left), len(right)) < 4 or left[0] != right[0]:
        return False
    if abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right) and left[:-1] == right[:-1]:
        return False
    if len(left) != len(right) and (left.startswith(right) or right.startswith(left)):
        return False

    index_left = 0
    index_right = 0
    edits = 0
    while index_left < len(left) and index_right < len(right):
        if left[index_left] == right[index_right]:
            index_left += 1
            index_right += 1
            continue
        edits += 1
        if edits > 1:
            return False
        if len(left) > len(right):
            index_left += 1
        elif len(right) > len(left):
            index_right += 1
        else:
            index_left += 1
            index_right += 1
    edits += (len(left) - index_left) + (len(right) - index_right)
    return edits == 1


def _p4_full_given_names_compatible(
    left: str, right: str, *, enable_given_name_aliases: bool
) -> bool:
    """Check full given names using conservative P4-only variants.

    :param left: First aligned given-name component.
    :param right: Second aligned given-name component.
    :param enable_given_name_aliases: Whether existing configured aliases apply.
    :return: Whether the components contain supported compatible full names.
    """
    full_left = _p4_given_name_tokens(left)
    full_right = _p4_given_name_tokens(right)
    normalized_left = {
        unicodedata.normalize("NFKD", token.casefold()).replace("ł", "l") for token in full_left
    }
    normalized_right = {
        unicodedata.normalize("NFKD", token.casefold()).replace("ł", "l") for token in full_right
    }
    normalized_left = {
        "".join(char for char in token if not unicodedata.combining(char))
        for token in normalized_left
    }
    normalized_right = {
        "".join(char for char in token if not unicodedata.combining(char))
        for token in normalized_right
    }
    exact_forms_left = set(normalized_left)
    exact_forms_right = set(normalized_right)
    if len(exact_forms_left) > 1:
        exact_forms_left.add("".join(sorted(exact_forms_left)))
    if len(exact_forms_right) > 1:
        exact_forms_right.add("".join(sorted(exact_forms_right)))
    if exact_forms_left & exact_forms_right:
        return True

    if enable_given_name_aliases:
        variants_left = expand_given_name_variants(left)
        variants_right = expand_given_name_variants(right)
        if variants_left & exact_forms_right or variants_right & exact_forms_left:
            return True

    for token_left in normalized_left:
        for token_right in normalized_right:
            if (
                token_right in _P4_GIVEN_NAME_VARIANTS.get(token_left, set())
                or token_left in _P4_GIVEN_NAME_VARIANTS.get(token_right, set())
                or _p4_spelling_variant(token_left, token_right)
            ):
                return True
    return False


def _p4_first_full_given_name(given_name: str) -> str:
    """Return the first full name, joining an immediately preceding initial.

    :param given_name: Aligned given-name component.
    :return: First full given-name token, or an empty string.
    """
    tokens = [token.rstrip(".") for token in re.split(r"[-\s]+", given_name) if token]
    if not tokens:
        return ""
    if len(tokens[0]) == 1 and len(tokens) > 1 and len(tokens[1]) > 1:
        return tokens[0] + tokens[1]
    return next((token for token in tokens if len(token) > 1), "")


def _p4_all_given_components_compatible(
    left: str, right: str, *, enable_given_name_aliases: bool
) -> bool:
    """Require complete one-to-one compatibility when first names are reordered.

    :param left: First aligned given-name component.
    :param right: Second aligned given-name component.
    :param enable_given_name_aliases: Whether configured aliases apply.
    :return: Whether all complete name components can be paired.
    """

    def tokens(value: str) -> list[str]:
        return [
            unicodedata.normalize("NFKD", token.casefold())
            for token in re.split(r"[-\s]+", value)
            if token
        ]

    left_tokens, right_tokens = tokens(left), tokens(right)
    if not left_tokens or not right_tokens:
        return False
    left_full = [token for token in left_tokens if len(token) > 1]
    right_full = [token for token in right_tokens if len(token) > 1]
    if left_full and right_full and "".join(left_full) == "".join(right_full):
        return True
    if len(left_tokens) != len(right_tokens):
        return False

    def compatible(left_token: str, right_token: str) -> bool:
        if len(left_token) == 1 or len(right_token) == 1:
            return left_token[0] == right_token[0]
        return _p4_full_given_names_compatible(
            left_token,
            right_token,
            enable_given_name_aliases=enable_given_name_aliases,
        )

    unmatched_left, _ = unmatched_name_tokens(left_tokens, right_tokens, compatible=compatible)
    return not unmatched_left


def _p4_maria_marie_with_initial_support(left: str, right: str) -> bool:
    """Require Maria/Marie plus independent initial evidence for P4.

    :param left: First aligned given-name component.
    :param right: Second aligned given-name component.
    :return: Whether Maria/Marie co-occurs with a supported cross-name initial.
    """
    tokens_left = given_tokens(left)
    tokens_right = given_tokens(right)
    has_maria_marie = any(
        (token_left, token_right) in {("maria", "marie"), ("marie", "maria")}
        for token_left in tokens_left
        for token_right in tokens_right
    )
    if not has_maria_marie:
        return False

    full_left = {token for token in tokens_left if len(token) > 1 and token != "maria"}
    full_right = {token for token in tokens_right if len(token) > 1 and token != "marie"}
    initials_left = {token for token in tokens_left if len(token) == 1}
    initials_right = {token for token in tokens_right if len(token) == 1}
    return bool(
        initials_left & {token[0] for token in full_right}
        or initials_right & {token[0] for token in full_left}
    )


def compound_match(left: str, right: str, *, enable_given_name_aliases: bool = False) -> bool:
    """Apply compound surname, given-name, and swapped-name matching rules."""
    surname_left, given_left = split_name(left)
    surname_right, given_right = split_name(right)
    if not all((surname_left, given_left, surname_right, given_right)):
        return False
    assert surname_left is not None and given_left is not None
    assert surname_right is not None and given_right is not None
    candidates = (
        (surname_left, given_left, surname_right, given_right),
        (given_left, surname_left, surname_right, given_right),
        (given_right, surname_right, surname_left, given_left),
    )

    for (
        candidate_surname_left,
        candidate_given_left,
        candidate_surname_right,
        candidate_given_right,
    ) in candidates:
        if not surname_compatible(candidate_surname_left, candidate_surname_right):
            continue

        shifted_left_surname_tokens = surname_tokens(candidate_surname_right) - surname_tokens(
            candidate_surname_left
        )
        shifted_right_surname_tokens = surname_tokens(candidate_surname_left) - surname_tokens(
            candidate_surname_right
        )
        aligned_given_left = given_tokens(candidate_given_left) - shifted_left_surname_tokens
        aligned_given_right = given_tokens(candidate_given_right) - shifted_right_surname_tokens
        full_given_left = {token for token in aligned_given_left if len(token) > 1}
        full_given_right = {token for token in aligned_given_right if len(token) > 1}
        full_given_compatible = False

        if full_given_left and full_given_right:
            full_given_left_text = _p4_aligned_given_name_text(
                candidate_given_left, shifted_left_surname_tokens
            )
            full_given_right_text = _p4_aligned_given_name_text(
                candidate_given_right, shifted_right_surname_tokens
            )
            first_full_left = _p4_first_full_given_name(full_given_left_text)
            first_full_right = _p4_first_full_given_name(full_given_right_text)
            ordered_first_names_compatible = _p4_full_given_names_compatible(
                first_full_left,
                first_full_right,
                enable_given_name_aliases=enable_given_name_aliases,
            )
            if (
                not ordered_first_names_compatible
                and not _p4_all_given_components_compatible(
                    full_given_left_text,
                    full_given_right_text,
                    enable_given_name_aliases=enable_given_name_aliases,
                )
                and not _p4_maria_marie_with_initial_support(
                    full_given_left_text, full_given_right_text
                )
            ):
                continue
            full_given_compatible = _p4_full_given_names_compatible(
                full_given_left_text,
                full_given_right_text,
                enable_given_name_aliases=enable_given_name_aliases,
            )
            if not full_given_compatible:
                full_given_compatible = _p4_maria_marie_with_initial_support(
                    full_given_left_text, full_given_right_text
                )
            if not full_given_compatible:
                continue

        given_name_match = given_name_compatible(
            " ".join(sorted(aligned_given_left)),
            " ".join(sorted(aligned_given_right)),
            enable_given_name_aliases=enable_given_name_aliases,
        )
        if full_given_compatible or given_name_match:
            return True
    return _match_given_name_misassigned_as_surname(
        surname_left,
        given_left,
        surname_right,
        given_right,
    ) or _match_given_name_misassigned_as_surname(
        surname_right,
        given_right,
        surname_left,
        given_left,
    )


def _match_given_name_misassigned_as_surname(
    researcher_surname: str,
    researcher_given: str,
    candidate_surname: str,
    candidate_given: str,
) -> bool:
    """Match a full given name misplaced at the edge of a compound surname.

    The remaining candidate surname must still match the researcher's surname.
    Full given-name conflicts remain disqualifying; initials do not override
    those conflicts.

    :param researcher_surname: Researcher surname component.
    :param researcher_given: Researcher given-name component.
    :param candidate_surname: Candidate surname component.
    :param candidate_given: Candidate given-name component.
    :return: Whether the tightly constrained component realignment is supported.
    """
    ordered_given_tokens = normalize_person_name(researcher_given).split()
    if not ordered_given_tokens or len(ordered_given_tokens[0]) == 1:
        return False
    first_given_name = ordered_given_tokens[0]

    candidate_surname_tokens = [
        token for token in re.split(r"[-\s]+", candidate_surname.lower()) if token
    ]
    for index, token in enumerate(candidate_surname_tokens):
        if index not in {0, len(candidate_surname_tokens) - 1}:
            continue
        if token != first_given_name:
            continue
        remaining_surname = " ".join(
            part for part_index, part in enumerate(candidate_surname_tokens) if part_index != index
        )
        if not surname_compatible(researcher_surname, remaining_surname):
            continue
        if incompatible_full_given_names(researcher_given, candidate_given):
            continue
        return True
    return False
