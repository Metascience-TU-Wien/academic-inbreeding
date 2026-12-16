# Copyright © 2026 TU Wien

"""Mobility preparation helpers."""

from __future__ import annotations

import pandas as pd

from acib.common.geography import resolve_country
from acib.constants import (
    AFFILIATION_ID as AFFILIATION_ID_COLUMN,
    AFFILIATION_ID_PARENT as AFFILIATION_ID_PARENT_COLUMN,
    AUTHOR_ID as AUTHOR_SCOPUS_ID_COLUMN,
    RESEARCHER_ID as RESEARCHER_ID_COLUMN_NAME,
)
from acib.mobility.constants import (
    AFFILIATION_COUNTRY_CODE,
    ARTICLE_AFFILIATION_ID as ARTICLE_AFFILIATION_ID_COLUMN,
    ARTICLE_COVER_DATE as ARTICLE_COVER_DATE_COLUMN,
    CITY,
    COUNTRY,
    MOBILITY_AUTHOR_PROFILE_ID as MOBILITY_AUTHOR_PROFILE_ID_COLUMN,
    MOBILITY_INSTITUTION_KEY as MOBILITY_INSTITUTION_KEY_COLUMN,
    RESOLVED_AFFILIATION_ISO3,
)
from acib.mobility.input import (
    add_mobility_author_profile_ids,
)
from acib.name_disambiguation.constants import (
    AUTHOR_IDS as ARTICLE_AUTHOR_ID_COLUMN,
    SELECTED_DISAMBIGUATED_CLUSTER_ID as DISAMBIGUATED_AUTHOR_ID_COLUMN,
)

from .analysis.early_affiliation import (
    _AFFILIATION_METADATA_COLUMNS,
)


def build_affiliation_metadata(affiliations: pd.DataFrame) -> pd.DataFrame:
    """Select available affiliation metadata and retain one row per ID.

    :param affiliations: Source affiliation table.
    :return: Deduplicated analysis metadata.
    """
    existing_columns = [
        column for column in _AFFILIATION_METADATA_COLUMNS if column in affiliations
    ]
    source_columns = existing_columns.copy()
    if AFFILIATION_COUNTRY_CODE in affiliations:
        source_columns.append(AFFILIATION_COUNTRY_CODE)
    metadata = affiliations[source_columns].drop_duplicates(subset=[AFFILIATION_ID_COLUMN])
    location = metadata.reindex(columns=[CITY, COUNTRY, AFFILIATION_COUNTRY_CODE])
    metadata = metadata[existing_columns].copy()
    metadata[RESOLVED_AFFILIATION_ISO3] = [
        resolve_country(*(str(value) if pd.notna(value) else None for value in row)).iso3
        for row in location.itertuples(index=False, name=None)
    ]
    return metadata


def prepare_resolved_authors(resolved_authors: pd.DataFrame) -> pd.DataFrame:
    """Use one canonical mobility ID for each resolved author profile.

    :param resolved_authors: Selected author profile rows.
    :return: Records keyed only by numeric mobility profile ID.
    :raises KeyError: If no supported author identity column is available.
    """
    resolved_authors = add_mobility_author_profile_ids(resolved_authors)
    if MOBILITY_AUTHOR_PROFILE_ID_COLUMN not in resolved_authors.columns:
        raise KeyError(
            f"Resolved authors must contain '{DISAMBIGUATED_AUTHOR_ID_COLUMN}' or "
            f"'{AUTHOR_SCOPUS_ID_COLUMN}'."
        )
    resolved_authors = resolved_authors.copy()
    resolved_authors[ARTICLE_AUTHOR_ID_COLUMN] = resolved_authors[MOBILITY_AUTHOR_PROFILE_ID_COLUMN]
    resolved_authors = resolved_authors.loc[
        resolved_authors[ARTICLE_AUTHOR_ID_COLUMN].notna()
    ].copy()
    resolved_authors[ARTICLE_AUTHOR_ID_COLUMN] = pd.to_numeric(
        resolved_authors[ARTICLE_AUTHOR_ID_COLUMN], errors="coerce"
    )
    resolved_authors = resolved_authors.dropna(subset=[ARTICLE_AUTHOR_ID_COLUMN]).copy()
    resolved_authors[ARTICLE_AUTHOR_ID_COLUMN] = resolved_authors[ARTICLE_AUTHOR_ID_COLUMN].astype(
        "int64"
    )
    dedupe_columns = [ARTICLE_AUTHOR_ID_COLUMN]
    if RESEARCHER_ID_COLUMN_NAME in resolved_authors.columns:
        dedupe_columns.append(RESEARCHER_ID_COLUMN_NAME)
    return resolved_authors.drop_duplicates(subset=dedupe_columns).reset_index(drop=True)


def prepare_article_author_frame(article_author_df: pd.DataFrame) -> pd.DataFrame:
    """Coerce core article-author fields and discard incomplete rows.

    :param article_author_df: Raw exploded article-author rows.
    :return: Clean rows with numeric identifiers and parsed dates.
    """
    article_author_df = article_author_df.copy()
    article_author_df[ARTICLE_AUTHOR_ID_COLUMN] = pd.to_numeric(
        article_author_df[ARTICLE_AUTHOR_ID_COLUMN], errors="coerce"
    )
    article_author_df[ARTICLE_AFFILIATION_ID_COLUMN] = pd.to_numeric(
        article_author_df[ARTICLE_AFFILIATION_ID_COLUMN], errors="coerce"
    )
    article_author_df[ARTICLE_COVER_DATE_COLUMN] = pd.to_datetime(
        article_author_df[ARTICLE_COVER_DATE_COLUMN], errors="coerce"
    )
    article_author_df = article_author_df.dropna(
        subset=[
            ARTICLE_AUTHOR_ID_COLUMN,
            ARTICLE_AFFILIATION_ID_COLUMN,
            ARTICLE_COVER_DATE_COLUMN,
        ]
    ).copy()
    article_author_df[ARTICLE_AUTHOR_ID_COLUMN] = article_author_df[
        ARTICLE_AUTHOR_ID_COLUMN
    ].astype("int64")
    article_author_df[ARTICLE_AFFILIATION_ID_COLUMN] = article_author_df[
        ARTICLE_AFFILIATION_ID_COLUMN
    ].astype("int64")
    return article_author_df


def prepare_author_publications(
    group: pd.DataFrame,
    affiliation_metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Join affiliation metadata and order one author's publication rows.

    :param group: Publication rows for one author.
    :param affiliation_metadata: Normalized affiliation lookup table.
    :return: Joined rows with harmonized institution keys.
    """
    merged = group.merge(
        affiliation_metadata,
        how="left",
        left_on=ARTICLE_AFFILIATION_ID_COLUMN,
        right_on=AFFILIATION_ID_COLUMN,
    )
    parent_ids = pd.to_numeric(merged[AFFILIATION_ID_PARENT_COLUMN], errors="coerce")
    affiliation_ids = pd.to_numeric(merged[ARTICLE_AFFILIATION_ID_COLUMN], errors="coerce")
    merged[MOBILITY_INSTITUTION_KEY_COLUMN] = parent_ids.where(parent_ids.notna(), affiliation_ids)
    return merged.sort_values(
        [ARTICLE_COVER_DATE_COLUMN, ARTICLE_AFFILIATION_ID_COLUMN],
        ascending=[False, False],
    )
