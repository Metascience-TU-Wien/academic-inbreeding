# Copyright © 2026 TU Wien

"""Calculate author counts and subject evidence for whole publications."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from acib.common.asjc import parse_subject_area_code
from acib.constants import (
    EID,
    SUBJECT_AREAS,
)
from acib.mobility.constants import (
    PUBLICATION_AUTHOR_COUNT,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS,
)
from acib.name_disambiguation.asjc import (
    asjc_entry,
    level_two_asjc_code,
)
from acib.name_disambiguation.constants import AUTHOR_IDS as ARTICLE_AUTHOR_ID
from acib.name_disambiguation.parsing import parse_subject_areas

from ._parsing import normalize_identifier


def count_publication_authors(article_authors: pd.DataFrame) -> pd.DataFrame:
    """Count unique author IDs per publication before local-author filtering."""
    if EID not in article_authors or ARTICLE_AUTHOR_ID not in article_authors:
        return pd.DataFrame(columns=[EID, PUBLICATION_AUTHOR_COUNT])
    authors = article_authors[[EID, ARTICLE_AUTHOR_ID]].copy()
    authors[ARTICLE_AUTHOR_ID] = authors[ARTICLE_AUTHOR_ID].map(normalize_identifier)
    authors = authors.dropna(subset=[EID, ARTICLE_AUTHOR_ID]).drop_duplicates()
    if authors.empty:
        return pd.DataFrame(columns=[EID, PUBLICATION_AUTHOR_COUNT])
    return (
        authors.groupby(EID, sort=False)[ARTICLE_AUTHOR_ID]
        .nunique()
        .rename(PUBLICATION_AUTHOR_COUNT)
        .reset_index()
    )


def attach_publication_author_counts(
    article_authors: pd.DataFrame, publication_author_counts: pd.DataFrame
) -> pd.DataFrame:
    """Attach counts when a usable count table and publication key exist."""
    if publication_author_counts.empty or EID not in article_authors:
        return article_authors
    return article_authors.merge(publication_author_counts, on=EID, how="left")


def extract_publication_general_asjc_subject_areas(article_authors: pd.DataFrame) -> pd.DataFrame:
    """Derive sorted ASJC level-two labels once per publication."""
    if EID not in article_authors or SUBJECT_AREAS not in article_authors:
        return pd.DataFrame(columns=[EID, PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS])
    publications = article_authors[[EID, SUBJECT_AREAS]].dropna(subset=[EID])
    publications = publications.drop_duplicates(subset=[EID])
    if publications.empty:
        return pd.DataFrame(columns=[EID, PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS])
    result = publications.copy()
    result[PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS] = result[SUBJECT_AREAS].map(
        general_asjc_subject_area_dict
    )
    return result[[EID, PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS]]


def attach_publication_general_asjc_subject_areas(
    article_authors: pd.DataFrame, publication_subject_areas: pd.DataFrame
) -> pd.DataFrame:
    """Attach publication-level ASJC summaries if available."""
    if publication_subject_areas.empty or EID not in article_authors:
        return article_authors
    return article_authors.merge(publication_subject_areas, on=EID, how="left")


def general_asjc_subject_area_dict(value: Any) -> dict[int, str]:
    """Map recognized ASJC codes to their sorted level-two descriptions."""
    result: dict[int, str] = {}
    for code in subject_area_codes(value):
        parent = level_two_asjc_code(code)
        entry = asjc_entry(parent) if parent is not None else None
        if entry is not None:
            result[parent] = entry.description  # type: ignore[index]
    return dict(sorted(result.items()))


def subject_area_codes(value: object) -> set[int]:
    """Extract integral subject codes from parsed or serialized subject data."""
    if value is None:
        return set()
    if isinstance(value, dict):
        return subject_area_codes_from_entry(value)
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        items = value.tolist() if isinstance(value, (np.ndarray, pd.Series)) else value
        return {code for item in items for code in subject_area_codes(item)}
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and missing:
        return set()
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null"}:
        return set()
    parsed = parse_subject_areas(text)
    if parsed:
        return {int(area.code) for area in parsed if area.code is not None}
    return parse_subject_area_code_tokens(text)


def subject_area_codes_from_entry(entry: Any) -> set[int]:
    """Extract a code from a subject entry, falling back to token parsing."""
    if not isinstance(entry, dict):
        return parse_subject_area_code_tokens(str(entry))
    code = parse_subject_area_code(entry.get("code"))
    return {code} if code is not None else set()


def parse_subject_area_code_tokens(value: str) -> set[int]:
    """Parse comma- or semicolon-delimited subject codes."""
    return {
        code
        for token in value.replace(";", ",").split(",")
        if (code := parse_subject_area_code(token)) is not None
    }
