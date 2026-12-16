# Copyright © 2026 TU Wien

"""Collect current affiliation evidence and resolve target universities."""

from __future__ import annotations

import pandas as pd

from acib.common.affiliations import lookup_university_affiliation_ids
from acib.constants import (
    AFFILIATION_ID_CURRENT,
    AFFILIATION_IDS_CURRENT,
    AFFILIATION_IDS_CURRENT_PARENT,
    AUTHOR_ID as AUTHOR_SCOPUS_ID_COLUMN,
    UNIVERSITY_NAME as UNIVERSITY_NAME_COLUMN,
)
from acib.name_disambiguation.affiliations.current import (
    CurrentAffiliationIndex,
    lookup_current_affiliations,
)
from acib.name_disambiguation.scoring.common import parse_collection_field
from acib.name_disambiguation.scoring.evidence.affiliations import (
    normalize_current_affiliation_id,
    parse_current_affiliation_id_values,
)
from acib.name_matching.constants import SCOPUS_ID_MAPPING


def extract_researcher_university_name(authors: pd.DataFrame) -> str:
    """Return the first nonblank university name in a candidate batch.

    :param authors: Candidate author rows with researcher metadata.
    :return: University name or empty text.
    """
    if UNIVERSITY_NAME_COLUMN not in authors.columns:
        return ""
    values = authors[UNIVERSITY_NAME_COLUMN].dropna().astype(str).str.strip()
    values = values[values.ne("") & ~values.str.lower().isin({"nan", "none", "null"})]
    return values.iloc[0] if not values.empty else ""


def scopus_affiliation_ids_for_university(university_name: str) -> list[str]:
    """Look up normalized Scopus affiliation IDs for a university name.

    :param university_name: Researcher university label.
    :return: Sorted matching affiliation ID strings.
    """
    if not university_name:
        return []

    mapped_ids = lookup_university_affiliation_ids(university_name, SCOPUS_ID_MAPPING)

    normalized_ids = {
        normalized_id
        for affiliation_id in mapped_ids
        if (normalized_id := normalize_current_affiliation_id(affiliation_id))
    }
    return sorted(normalized_ids)


def current_affiliation_ids_by_author(
    authors: pd.DataFrame, *, index: CurrentAffiliationIndex | None = None
) -> dict[str, set[str]]:
    """Collect the picker's current affiliation evidence by active Scopus ID.

    :param authors: Candidate rows, optionally carrying legacy affiliation fields.
    :param index: Original current links and resolved parents, when available.
    :return: Unique direct or parent IDs per author with current evidence.
    """
    if index is not None:
        result: dict[str, set[str]] = {}
        for author_id in authors[AUTHOR_SCOPUS_ID_COLUMN].astype(str).unique():
            evidence = lookup_current_affiliations(index, author_id)
            if evidence is not None and (source_ids := evidence.direct | evidence.parents):
                result[author_id] = set(source_ids)
        return result

    if (
        AFFILIATION_IDS_CURRENT not in authors.columns
        and AFFILIATION_ID_CURRENT not in authors.columns
        and AFFILIATION_IDS_CURRENT_PARENT not in authors.columns
    ):
        return {}

    result = {}
    for row in authors.itertuples(index=False):
        author_id = str(getattr(row, AUTHOR_SCOPUS_ID_COLUMN))
        raw_values = parse_collection_field(getattr(row, AFFILIATION_IDS_CURRENT, None))
        if not raw_values:
            raw_values = parse_collection_field(getattr(row, AFFILIATION_ID_CURRENT, None))
        raw_values = [
            *raw_values,
            *parse_current_affiliation_id_values(
                getattr(row, AFFILIATION_IDS_CURRENT_PARENT, None)
            ),
        ]
        affiliation_ids = {
            normalized_id
            for value in raw_values
            if (normalized_id := normalize_current_affiliation_id(value))
        }
        if affiliation_ids:
            result.setdefault(author_id, set()).update(affiliation_ids)
    return result
