# Copyright © 2026 TU Wien

"""Prepare name and gender evidence for the final selector."""

from __future__ import annotations

import re
from itertools import combinations

import pandas as pd

from acib.common.names import (
    given_tokens,
    split_name,
)
from acib.constants import (
    AUTHOR_ID as AUTHOR_SCOPUS_ID_COLUMN,
    GIVEN_NAME,
    GIVEN_NAME_PREFERRED,
)
from acib.name_disambiguation.constants import CANONICAL_GIVEN_NAME
from acib.name_disambiguation.gender import (
    GenderEvidence,
    combine_gender_evidence,
    infer_gender_from_full_name,
)
from acib.name_disambiguation.name_alignment import align_shifted_preferred_surname
from acib.name_disambiguation.normalization import strip_parenthesized_given_name_text
from acib.name_disambiguation.parsing import author_from_row
from acib.name_disambiguation.scoring.common import normalize_person_name
from acib.name_matching.constants import (
    NAME,
    RESEARCHER_NAME,
)


def extract_researcher_given_name_tokens(*, authors: pd.DataFrame) -> list[str]:
    """Collect normalized, fully spelled tokens from researcher names.

    :param authors: Candidate rows carrying the researcher-name field.
    :return: Sorted distinct given-name tokens.
    """
    if RESEARCHER_NAME not in authors.columns:
        return []

    tokens: set[str] = set()
    names = authors[RESEARCHER_NAME].dropna().astype(str).unique()
    for name in names:
        _, given_name = split_name(name)
        if given_name:
            tokens.update(full_given_name_tokens(given_name))
    return sorted(tokens)


def full_given_name_tokens(value: str) -> set[str]:
    """Return normalized given-name tokens longer than initials.

    :param value: Given-name text.
    :return: Unique full given-name tokens.
    """
    unabbreviated = " ".join(part for part in re.split(r"[\s-]+", value) if "." not in part)
    return {token for token in given_tokens(normalize_person_name(unabbreviated)) if len(token) > 1}


def _picker_given_names(authors: pd.DataFrame) -> dict[str, set[str]]:
    """Reuse normalized names and corroborated alignment without changing pair evidence.

    :param authors: Prepared rows of one researcher batch.
    :return: Spelled-out given-name tokens keyed by active Scopus ID.
    """
    rows = authors.drop_duplicates(subset=[AUTHOR_SCOPUS_ID_COLUMN]).to_dict("records")
    tokens: dict[str, set[str]] = {}
    preferred = []
    for row in rows:
        author_id = str(row[AUTHOR_SCOPUS_ID_COLUMN])
        given = row.get(CANONICAL_GIVEN_NAME)
        raw_given = row.get(GIVEN_NAME)
        if not isinstance(raw_given, str) or not raw_given:
            name = row.get(NAME)
            _, raw_given = split_name(name) if isinstance(name, str) else (None, None)
        if isinstance(raw_given, str):
            without_annotations = strip_parenthesized_given_name_text(raw_given)
            if "." in without_annotations:
                given = without_annotations
        tokens[author_id] = full_given_name_tokens(given) if isinstance(given, str) else set()
        preferred_given = row.get(GIVEN_NAME_PREFERRED)
        if len(rows) > 1 and isinstance(preferred_given, str) and preferred_given:
            preferred.append(author_from_row(row))
    for left, right in combinations(preferred, 2):
        aligned = align_shifted_preferred_surname(left, right, preferred)
        if aligned is None:
            continue
        for author, given_name in zip((left, right), aligned.given_names, strict=True):
            if aligned.shifted_token not in given_name.split():
                tokens[author.author_id].discard(aligned.shifted_token)
    return tokens


def infer_researcher_gender(authors: pd.DataFrame) -> GenderEvidence:
    """Infer combined gender evidence from distinct researcher-name values.

    :param authors: Candidate rows carrying researcher-name metadata.
    :return: Combined gender evidence.
    """
    if RESEARCHER_NAME not in authors.columns:
        return combine_gender_evidence([])
    return combine_gender_evidence(
        infer_gender_from_full_name(name)
        for name in authors[RESEARCHER_NAME].dropna().astype(str).unique()
    )
