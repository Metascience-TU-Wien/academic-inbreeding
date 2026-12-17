# Copyright © 2026 TU Wien

"""Match compound names, initials, and structured name variants (P4)."""

from __future__ import annotations

import json
import re

import pandas as pd

from acib.common.names import (
    compound_match,
    given_name_compatible,
    normalize_person_name,
    split_name,
    surname_match_keys,
)
from acib.constants import (
    GIVEN_NAME,
    SURNAME,
)
from acib.name_matching.constants import (
    AUTHOR_NAME,
    NAME_VARIANTS,
    RESEARCHER_NAME,
)
from acib.name_matching.strategies._tokens import _name_tokens

_SURNAME_TEMP_COLUMN = "_s"
_GIVEN_TEMP_COLUMN = "_g"
_SURNAME_TOKEN_TEMP_COLUMN = "_st"
_GIVEN_TOKEN_TEMP_COLUMN = "_g_split"
_P4_DISPLACED_GIVEN_NAME_ROLE_TOKENS = frozenset({"bernadette", "johann"})
_METADATA_ARTIFACTS = frozenset({"and", "und", "wien"})
_P4_SURNAME_FIELD_ARTIFACTS = frozenset(
    {"and", "und", "wien", "graz", "boku", "gasteditor", "institute", "instituts"}
)


def compound_name_merge(
    researcher_df: pd.DataFrame,
    author_df: pd.DataFrame,
    *,
    enable_given_name_aliases: bool = False,
) -> pd.DataFrame:
    """Match compound surnames, multi-part given names, and initials.

    :param researcher_df: Researcher records.
    :param author_df: Author candidate records.
    :param enable_given_name_aliases: Enable the source's opt-in alias rules.
    :return: Rows satisfying compound-name compatibility.
    """
    authors, researchers = author_df.copy(), researcher_df.copy()
    if authors.empty or researchers.empty:
        return authors.iloc[0:0].copy()
    authors[[_SURNAME_TEMP_COLUMN, _GIVEN_TEMP_COLUMN]] = authors[AUTHOR_NAME].apply(
        lambda value: pd.Series(split_name(value))
    )
    researchers[[_SURNAME_TEMP_COLUMN, _GIVEN_TEMP_COLUMN]] = researchers[RESEARCHER_NAME].apply(
        lambda value: pd.Series(split_name(value))
    )
    authors[_SURNAME_TOKEN_TEMP_COLUMN] = authors[_SURNAME_TEMP_COLUMN].apply(
        lambda value: list(surname_match_keys(value)) if isinstance(value, str) else []
    )
    researchers[_SURNAME_TOKEN_TEMP_COLUMN] = researchers[_SURNAME_TEMP_COLUMN].apply(
        lambda value: list(surname_match_keys(value)) if isinstance(value, str) else []
    )
    author_expanded = authors.explode(_SURNAME_TOKEN_TEMP_COLUMN)
    researcher_expanded = researchers.explode(_SURNAME_TOKEN_TEMP_COLUMN)
    swapped = author_expanded.copy()
    swapped[_GIVEN_TOKEN_TEMP_COLUMN] = swapped[_GIVEN_TEMP_COLUMN].str.split(" ")
    swapped = (
        swapped.explode(_GIVEN_TOKEN_TEMP_COLUMN)
        .drop(columns=_SURNAME_TOKEN_TEMP_COLUMN)
        .rename(columns={_GIVEN_TOKEN_TEMP_COLUMN: _SURNAME_TOKEN_TEMP_COLUMN})
    )
    author_expanded = pd.concat([author_expanded, swapped], ignore_index=True)
    candidates = researcher_expanded.merge(
        author_expanded, on=_SURNAME_TOKEN_TEMP_COLUMN, how="inner", suffixes=("_r", "_a")
    )
    mask = candidates.apply(
        lambda row: compound_match(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            enable_given_name_aliases=enable_given_name_aliases,
        )
        or _p4_fused_compound_surname_match(row[RESEARCHER_NAME], row[AUTHOR_NAME])
        or _p4_surname_spelling_match(row[RESEARCHER_NAME], row[AUTHOR_NAME])
        or _structured_variant_match(
            row[RESEARCHER_NAME],
            row,
            enable_given_name_aliases=enable_given_name_aliases,
        )
        or _misassigned_name_component_match(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            enable_given_name_aliases=enable_given_name_aliases,
        )
        or _p4_metadata_initial_match(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            raw_given_name=row.get(f"{GIVEN_NAME}_a", row.get(GIVEN_NAME)),
        )
        or _p4_full_name_surname_metadata_match(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            raw_given_name=row.get(f"{GIVEN_NAME}_a", row.get(GIVEN_NAME)),
        ),
        axis=1,
    )
    metadata_artifact_match = candidates.apply(
        lambda row: _p4_surname_field_artifact_match(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            raw_given_name=row.get(f"{GIVEN_NAME}_a", row.get(GIVEN_NAME)),
        ),
        axis=1,
    )
    invalid_artifact_position = candidates.apply(
        lambda row: _p4_invalid_surname_artifact_position(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            raw_given_name=row.get(f"{GIVEN_NAME}_a", row.get(GIVEN_NAME)),
        ),
        axis=1,
    )
    matches = (
        candidates.loc[(mask | metadata_artifact_match) & ~invalid_artifact_position]
        if not candidates.empty
        else candidates.copy()
    )
    return matches.drop(
        columns=[column for column in matches.columns if column.startswith("_")]
    ).reset_index(drop=True)


def _p4_surname_field_artifact_match(
    researcher_name: str,
    author_name: str,
    *,
    raw_given_name: object = None,
) -> bool:
    """Match a complete researcher name shifted behind one known surname artifact.

    :param researcher_name: Researcher name in surname-first format.
    :param author_name: Candidate author name in surname-first format.
    :param raw_given_name: Structured candidate given-name field, when present.
    :return: Whether the exact artifact field-shift structure matches.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    candidate_surname, parsed_candidate_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, candidate_surname, parsed_candidate_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert candidate_surname is not None and parsed_candidate_given is not None

    surname_tokens = normalize_person_name(researcher_surname).split()
    given_tokens = normalize_person_name(researcher_given).split()
    candidate_surname_tokens = normalize_person_name(candidate_surname).split()
    if (
        not surname_tokens
        or not given_tokens
        or any(len(token) == 1 for token in (*surname_tokens, *given_tokens))
        or len(candidate_surname_tokens) != 1
        or candidate_surname_tokens[0] not in _P4_SURNAME_FIELD_ARTIFACTS
    ):
        return False

    candidate_given = (
        raw_given_name.strip()
        if isinstance(raw_given_name, str) and raw_given_name.strip()
        else parsed_candidate_given
    )
    candidate_given_tokens = normalize_person_name(candidate_given).split()
    return candidate_given_tokens == [*given_tokens, *surname_tokens]


def _p4_invalid_surname_artifact_position(
    researcher_name: str,
    author_name: str,
    *,
    raw_given_name: object = None,
) -> bool:
    """Reject recognized field artifacts outside their exact supported structure.

    :param researcher_name: Researcher name in surname-first format.
    :param author_name: Candidate author name in surname-first format.
    :param raw_given_name: Structured candidate given-name field, when present.
    :return: Whether a metadata-like field shift lacks a supported alignment.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    author_surname, parsed_author_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, author_surname, parsed_author_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert author_surname is not None and parsed_author_given is not None

    candidate_given = (
        raw_given_name.strip()
        if isinstance(raw_given_name, str) and raw_given_name.strip()
        else parsed_author_given
    )
    candidate_surname_tokens = normalize_person_name(author_surname).split()
    candidate_given_tokens = normalize_person_name(candidate_given).split()
    researcher_full_name = [
        *normalize_person_name(researcher_given).split(),
        *normalize_person_name(researcher_surname).split(),
    ]
    surname_artifact = (
        len(candidate_surname_tokens) == 1
        and candidate_surname_tokens[0] in _P4_SURNAME_FIELD_ARTIFACTS
    )
    given_artifact = any(token in _P4_SURNAME_FIELD_ARTIFACTS for token in candidate_given_tokens)
    complete_name_in_given = candidate_given_tokens == researcher_full_name
    if not (surname_artifact or given_artifact or complete_name_in_given):
        return False
    if _p4_surname_field_artifact_match(
        researcher_name,
        author_name,
        raw_given_name=raw_given_name,
    ):
        return False
    return not (
        _p4_metadata_initial_match(
            researcher_name,
            author_name,
            raw_given_name=raw_given_name,
        )
        or _p4_full_name_surname_metadata_match(
            researcher_name,
            author_name,
            raw_given_name=raw_given_name,
        )
    )


def _p4_fused_compound_surname_match(researcher_name: str, author_name: str) -> bool:
    """Recover an exact fused compound surname with one complete shifted component.

    :param researcher_name: Researcher name in surname-first format.
    :param author_name: Candidate author name in surname-first format.
    :return: Whether all surname and given-name components align exactly.
    """
    for left, right in ((researcher_name, author_name), (author_name, researcher_name)):
        researcher_surname, researcher_given = split_name(left)
        candidate_surname, candidate_given = split_name(right)
        if not all((researcher_surname, researcher_given, candidate_surname, candidate_given)):
            continue
        assert researcher_surname is not None and researcher_given is not None
        assert candidate_surname is not None and candidate_given is not None
        surname_tokens = normalize_person_name(researcher_surname).split()
        given_tokens = normalize_person_name(researcher_given).split()
        candidate_surname_tokens = normalize_person_name(candidate_surname).split()
        candidate_given_tokens = normalize_person_name(candidate_given).split()
        if len(surname_tokens) < 2 or not all(
            token for token in (*surname_tokens, *given_tokens, *candidate_surname_tokens)
        ):
            continue

        shifted_tokens = [
            token
            for token in candidate_surname_tokens
            if token in given_tokens and token not in surname_tokens
        ]
        remaining_surname = [
            token for token in candidate_surname_tokens if token not in shifted_tokens
        ]
        expected_fused_surname = "".join(surname_tokens)
        aligned_given = [token for token in given_tokens if token not in shifted_tokens]
        if (
            shifted_tokens
            and remaining_surname == [expected_fused_surname]
            and candidate_given_tokens == aligned_given
        ):
            return True
    return False


def _p4_surname_spelling_match(researcher_name: str, author_name: str) -> bool:
    """Match only the approved ``rn``/``m`` and ``de``/``den`` surname variants.

    All other surname components and the ordered given-name components must
    match exactly; at most one ``rn``/``m`` substitution is allowed.

    :param researcher_name: Researcher name in surname-first format.
    :param author_name: Candidate author name in surname-first format.
    :return: Whether one of the constrained P4 surname variants matches.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    author_surname, author_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, author_surname, author_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert author_surname is not None and author_given is not None
    if (
        normalize_person_name(researcher_given).split()
        != normalize_person_name(author_given).split()
    ):
        return False

    left = normalize_person_name(researcher_surname).split()
    right = normalize_person_name(author_surname).split()
    if len(left) != len(right) or not left:
        return False
    differences = [
        (first, second) for first, second in zip(left, right, strict=True) if first != second
    ]
    if len(differences) != 1:
        return False

    first, second = differences[0]
    if (first, second) in {("de", "den"), ("den", "de")}:
        return True
    return (first.count("rn") == 1 and first.replace("rn", "m") == second) or (
        second.count("rn") == 1 and second.replace("rn", "m") == first
    )


def _p4_full_name_surname_metadata_match(
    researcher_name: str,
    author_name: str,
    *,
    raw_given_name: object = None,
) -> bool:
    """Match an exact full-name sequence misplaced in the surname field.

    The candidate surname must be exactly the researcher's complete given-name
    tokens followed by the complete surname tokens. Its given-name field must
    contain exactly one recognized metadata-artifact token.

    :param researcher_name: Researcher name in surname-first form.
    :param author_name: Candidate Scopus name in surname-first form.
    :param raw_given_name: Unnormalized structured candidate given-name field.
    :return: Whether the exact misplaced-name structure is supported.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    author_surname, parsed_author_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, author_surname, parsed_author_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert author_surname is not None and parsed_author_given is not None

    given_tokens = normalize_person_name(researcher_given).split()
    surname_tokens = normalize_person_name(researcher_surname).split()
    candidate_surname_tokens = normalize_person_name(author_surname).split()
    if not given_tokens or not surname_tokens or any(len(token) == 1 for token in given_tokens):
        return False
    if candidate_surname_tokens != [*given_tokens, *surname_tokens]:
        return False

    candidate_given = (
        raw_given_name.strip()
        if isinstance(raw_given_name, str) and raw_given_name.strip()
        else parsed_author_given
    )
    candidate_given_tokens = normalize_person_name(candidate_given).split()
    return len(candidate_given_tokens) == 1 and candidate_given_tokens[0] in _METADATA_ARTIFACTS


def _p4_metadata_initial_match(
    researcher_name: str,
    author_name: str,
    *,
    raw_given_name: object = None,
) -> bool:
    """Match positional initials with narrowly identified Scopus metadata artifacts.

    The candidate surname must exactly equal the researcher surname after
    existing name normalization. Supported structures are either a complete
    sequence of positional given-name initials preceded by a leading
    conjunction, or positional exact-prefix abbreviations with explicit
    punctuation evidence. This helper is reached only after existing P4 rules
    reject the pair.

    :param researcher_name: Researcher name in surname-first form.
    :param author_name: Candidate Scopus name in surname-first form.
    :param raw_given_name: Unnormalized structured candidate given-name field.
    :return: Whether the constrained metadata/initial pattern matches.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    author_surname, parsed_author_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, author_surname, parsed_author_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert author_surname is not None and parsed_author_given is not None
    if normalize_person_name(researcher_surname) != normalize_person_name(author_surname):
        return False

    full_names = normalize_person_name(researcher_given).split()
    if not full_names or any(len(token) == 1 for token in full_names):
        return False
    candidate_given = (
        raw_given_name.strip()
        if isinstance(raw_given_name, str) and raw_given_name.strip()
        else parsed_author_given
    )
    raw_tokens = re.findall(r"[^\W_]+\.?", candidate_given, flags=re.UNICODE)
    normalized_tokens = [normalize_person_name(token) for token in raw_tokens]
    if any(not token for token in normalized_tokens):
        return False

    if (
        len(normalized_tokens) == len(full_names) + 1
        and normalized_tokens[0] in {"and", "und"}
        and all(len(token) == 1 for token in normalized_tokens[1:])
    ):
        return normalized_tokens[1:] == [name[0] for name in full_names]

    if len(normalized_tokens) != len(full_names):
        return False
    explicit_initial_evidence = any(
        len(token.rstrip(".")) == 1 and token.endswith(".") for token in raw_tokens
    )
    if not explicit_initial_evidence:
        return False
    abbreviations = [token.rstrip(".") for token in raw_tokens]
    return all(
        1 <= len(abbreviation) < len(full_name) and full_name.startswith(abbreviation.casefold())
        for abbreviation, full_name in zip(abbreviations, full_names, strict=True)
    )


def _misassigned_name_component_match(
    researcher_name: str,
    author_name: str,
    *,
    enable_given_name_aliases: bool,
) -> bool:
    """Recognize a narrowly supported Scopus surname/given-name field shift.

    The researcher's complete surname followed immediately by the first
    fully spelled given name must occur, in order, at the start of the Scopus
    given-name component. Every token in the Scopus surname component must be
    in the P4-only given-name-role registry. The registry establishes only a
    plausible name role; existing given-name compatibility rules still validate
    the reconstructed given-name tokens.

    :param researcher_name: Researcher name in surname-first form.
    :param author_name: Scopus name in surname-first form.
    :param enable_given_name_aliases: Whether existing name aliases are enabled.
    :return: Whether the exact structural reconstruction is supported.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    author_surname, author_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, author_surname, author_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert author_surname is not None and author_given is not None

    researcher_surname_tokens = tuple(normalize_person_name(researcher_surname).split())
    researcher_given_tokens = tuple(normalize_person_name(researcher_given).split())
    author_surname_tokens = tuple(normalize_person_name(author_surname).split())
    author_given_tokens = tuple(normalize_person_name(author_given).split())
    if not all(
        (
            researcher_surname_tokens,
            researcher_given_tokens,
            author_surname_tokens,
            author_given_tokens,
        )
    ):
        return False

    first_full_given_name = next(
        (token for token in researcher_given_tokens if len(token) > 1),
        None,
    )
    if first_full_given_name is None:
        return False

    expected_given_prefix = (*researcher_surname_tokens, first_full_given_name)
    if author_given_tokens[: len(expected_given_prefix)] != expected_given_prefix:
        return False
    if any(token not in _P4_DISPLACED_GIVEN_NAME_ROLE_TOKENS for token in author_surname_tokens):
        return False

    reconstructed_given_tokens = author_given_tokens[len(researcher_surname_tokens) :]
    researcher_full_given_names = tuple(
        token for token in researcher_given_tokens if len(token) > 1
    )
    for token in reconstructed_given_tokens:
        if len(token) > 1:
            if not any(
                given_name_compatible(
                    token,
                    researcher_token,
                    enable_given_name_aliases=enable_given_name_aliases,
                )
                for researcher_token in researcher_full_given_names
            ):
                return False
        elif token not in {name[0] for name in researcher_full_given_names} | {
            name for name in researcher_given_tokens if len(name) == 1
        }:
            return False

    return True


def _structured_variant_match(
    researcher_name: str,
    author_row: pd.Series,
    *,
    enable_given_name_aliases: bool,
) -> bool:
    """Match only structured alternatives whose first full given name agrees.

    Scopus can preserve a better complete-name record than an initial-only
    primary display. A conflicting fully spelled primary first name blocks the
    variant, and positional first-name agreement prevents an unrelated shared
    middle name from making an alternative sufficient evidence.

    :param researcher_name: Parsed researcher name.
    :param author_row: Candidate-author record.
    :param enable_given_name_aliases: Whether configured aliases are enabled.
    :return: Whether a structured name or recorded variant supports P4 matching.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    if not researcher_surname or not researcher_given:
        return False
    researcher_first = _first_full_given_name(researcher_given)
    if not researcher_first:
        return False
    primary_surname, primary_given = split_name(str(author_row.get(AUTHOR_NAME, "")))
    if not primary_surname or not primary_given:
        return False
    primary_first = _first_full_given_name(primary_given)
    if primary_first and primary_first != researcher_first:
        return False

    alternatives: list[tuple[object, object]] = []
    alternatives.append(
        (
            author_row.get(f"{SURNAME}_a", author_row.get(SURNAME)),
            author_row.get(f"{GIVEN_NAME}_a", author_row.get(GIVEN_NAME)),
        )
    )
    raw_variants = author_row.get(NAME_VARIANTS)
    if isinstance(raw_variants, str):
        try:
            raw_variants = json.loads(raw_variants)
        except json.JSONDecodeError:
            raw_variants = []
    if isinstance(raw_variants, list):
        alternatives.extend(
            (variant.get("surname"), variant.get("given_name"))
            for variant in raw_variants
            if isinstance(variant, dict)
        )

    for surname, given in alternatives:
        if not isinstance(surname, str) or not isinstance(given, str):
            continue
        surname = surname.strip()
        given = given.strip()
        if not surname or not given:
            continue
        if _first_full_given_name(given) != researcher_first:
            continue
        if compound_match(
            researcher_name,
            f"{surname}, {given}",
            enable_given_name_aliases=enable_given_name_aliases,
        ):
            return True
    return False


def _first_full_given_name(value: str) -> str:
    """Return the first given-name token only when it is fully spelled.

    :param value: Given-name component.
    :return: First normalized full token, or an empty string when it is initial-only.
    """
    tokens = _name_tokens(value, allow_initials=True)
    return tokens[0] if tokens and len(tokens[0]) > 1 else ""
