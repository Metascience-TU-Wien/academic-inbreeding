# Copyright © 2026 TU Wien

"""Mobility article summary helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd

from acib.constants import EID as EID_COLUMN
from acib.mobility.constants import (
    ARTICLE_AFFILIATION_ID as ARTICLE_AFFILIATION_ID_COLUMN,
    ARTICLE_AFFILIATION_INDEX,
    ARTICLE_COVER_DATE as ARTICLE_COVER_DATE_COLUMN,
    ARTICLE_SUBTYPE,
    MEAN_COAUTHORS_PER_PUBLICATION,
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    MOBILITY_AUTHOR_PROFILE_ID,
    PUBLICATION_AUTHOR_COUNT as PUBLICATION_AUTHOR_COUNT_COLUMN,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS as PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS_COLUMN,
    TOTAL_COAUTHORS_ACROSS_PUBLICATIONS,
    UNMAPPED_AFFILIATION_ID,
)
from acib.name_disambiguation.constants import (
    AUTHOR_IDS as ARTICLE_AUTHOR_ID_COLUMN,
    SELECTED_AUTHOR_IDS,
)


def author_article_eids(frame: pd.DataFrame) -> list[Any]:
    """List unique article identifiers in publication date order.

    :param frame: Article-author rows.
    :return: First occurrence of each article identifier.
    """
    if EID_COLUMN not in frame.columns:
        return []
    articles = frame.dropna(subset=[EID_COLUMN]).copy()
    if articles.empty:
        return []

    sort_columns = [
        column for column in [ARTICLE_COVER_DATE_COLUMN, EID_COLUMN] if column in articles
    ]
    if sort_columns:
        articles = articles.sort_values(sort_columns, kind="mergesort")

    result = []
    seen = set()
    for eid in articles[EID_COLUMN].tolist():
        key = str(eid)
        if key in seen:
            continue
        seen.add(key)
        result.append(eid)
    return result


def author_article_export(frame: pd.DataFrame) -> pd.DataFrame:
    """Group affiliation rows into one author-article row with delimited IDs.

    :param frame: Prepared publication-author-affiliation rows.
    :return: One row per author and article, retaining resolved and original IDs.
    :raises ValueError: If an exported author identifier is not integral.
    """
    if EID_COLUMN not in frame.columns or ARTICLE_AUTHOR_ID_COLUMN not in frame.columns:
        return pd.DataFrame()
    article_rows = frame.dropna(subset=[EID_COLUMN, ARTICLE_AUTHOR_ID_COLUMN]).copy()
    author_ids = pd.to_numeric(article_rows[ARTICLE_AUTHOR_ID_COLUMN], errors="raise")
    if not author_ids.mod(1).eq(0).all():
        raise ValueError("Author identifiers in the article export must be integral.")
    article_rows[ARTICLE_AUTHOR_ID_COLUMN] = author_ids.astype("int64")
    if article_rows.empty:
        return article_rows
    sort_columns = [
        column for column in [ARTICLE_COVER_DATE_COLUMN, EID_COLUMN] if column in article_rows
    ]
    if sort_columns:
        article_rows = article_rows.sort_values(sort_columns, kind="mergesort")

    grouped_rows: list[dict[str, Any]] = []
    for _, group in article_rows.groupby(
        [ARTICLE_AUTHOR_ID_COLUMN, EID_COLUMN], sort=False, dropna=False
    ):
        row = group.iloc[0].to_dict()
        row[ARTICLE_AFFILIATION_ID_COLUMN] = (
            _joined_unique_ids(group[ARTICLE_AFFILIATION_ID_COLUMN])
            if ARTICLE_AFFILIATION_ID_COLUMN in group
            else ""
        )
        row[UNMAPPED_AFFILIATION_ID] = (
            _joined_unique_ids(group[UNMAPPED_AFFILIATION_ID], split_delimited_values=True)
            if UNMAPPED_AFFILIATION_ID in group
            else ""
        )
        grouped_rows.append(row)
    return pd.DataFrame(grouped_rows, columns=article_rows.columns).reset_index(drop=True)


def unique_mobility_article_export(
    frame: pd.DataFrame, author_summary: pd.DataFrame
) -> pd.DataFrame:
    """Build one processed article row per mobility profile and EID.

    Profile metadata, including ``selected_author_ids``, is copied from the
    matching Mobility summary row. Article metadata is taken from the first
    source row for each profile/EID pair.

    :param frame: Per-author, per-article mobility rows.
    :param author_summary: Mobility summary linking profile IDs to selected IDs.
    :return: One row per unique mobility profile and EID.
    """
    if EID_COLUMN not in frame.columns:
        return pd.DataFrame(
            columns=[
                EID_COLUMN,
                ARTICLE_AUTHOR_ID_COLUMN,
                ARTICLE_AFFILIATION_ID_COLUMN,
                UNMAPPED_AFFILIATION_ID,
                MOBILITY_AUTHOR_PROFILE_ID,
                SELECTED_AUTHOR_IDS,
                ARTICLE_SUBTYPE,
            ]
        )
    articles = frame.dropna(subset=[EID_COLUMN])
    if articles.empty or ARTICLE_AUTHOR_ID_COLUMN not in articles:
        empty = articles.iloc[0:0].copy()
        for column in (
            ARTICLE_AUTHOR_ID_COLUMN,
            ARTICLE_AFFILIATION_ID_COLUMN,
            UNMAPPED_AFFILIATION_ID,
            MOBILITY_AUTHOR_PROFILE_ID,
            SELECTED_AUTHOR_IDS,
            ARTICLE_SUBTYPE,
        ):
            if column not in empty:
                empty[column] = pd.Series(dtype="object")
        return empty

    profile_column = (
        MOBILITY_AUTHOR_PROFILE_ID
        if MOBILITY_AUTHOR_PROFILE_ID in author_summary
        else ARTICLE_AUTHOR_ID_COLUMN
    )
    profile_metadata: dict[Any, dict[str, Any]] = {}
    if profile_column in author_summary:
        metadata_columns = [
            column
            for column in (
                MOBILITY_AUTHOR_PROFILE_ID,
                SELECTED_AUTHOR_IDS,
            )
            if column in author_summary
        ]
        for _, summary_row in author_summary.iterrows():
            profile_id = summary_row.get(profile_column)
            if pd.isna(profile_id):
                continue
            profile_metadata[profile_id] = summary_row[metadata_columns].to_dict()

    grouped_rows: list[dict[str, Any]] = []
    for _, group in articles.groupby([ARTICLE_AUTHOR_ID_COLUMN, EID_COLUMN], sort=False):
        profile_id = group.iloc[0][ARTICLE_AUTHOR_ID_COLUMN]
        row = group.iloc[0].to_dict()
        row.update(profile_metadata.get(profile_id, {}))
        row.setdefault(MOBILITY_AUTHOR_PROFILE_ID, profile_id)
        if ARTICLE_AFFILIATION_ID_COLUMN in group:
            row[ARTICLE_AFFILIATION_ID_COLUMN] = _joined_semicolon_values(
                group[ARTICLE_AFFILIATION_ID_COLUMN]
            )
        if UNMAPPED_AFFILIATION_ID in group:
            row[UNMAPPED_AFFILIATION_ID] = _joined_semicolon_values(group[UNMAPPED_AFFILIATION_ID])
        if ARTICLE_AFFILIATION_INDEX in group:
            row[ARTICLE_AFFILIATION_INDEX] = _merged_affiliation_indexes(
                group[ARTICLE_AFFILIATION_INDEX]
            )
        grouped_rows.append(row)
    output_columns = list(articles.columns)
    for column in (MOBILITY_AUTHOR_PROFILE_ID, SELECTED_AUTHOR_IDS):
        if column not in output_columns:
            output_columns.append(column)
    for column in (ARTICLE_AFFILIATION_ID_COLUMN, UNMAPPED_AFFILIATION_ID):
        if column not in output_columns:
            output_columns.append(column)
    if ARTICLE_SUBTYPE not in output_columns:
        output_columns.append(ARTICLE_SUBTYPE)
    for row in grouped_rows:
        row.setdefault(ARTICLE_SUBTYPE, pd.NA)
    result = pd.DataFrame.from_records(grouped_rows, columns=output_columns).reset_index(drop=True)
    if ARTICLE_AUTHOR_ID_COLUMN in result:
        author_ids = pd.to_numeric(result[ARTICLE_AUTHOR_ID_COLUMN], errors="raise")
        if not author_ids.mod(1).eq(0).all():
            raise ValueError("Author identifiers in the article export must be integral.")
        result[ARTICLE_AUTHOR_ID_COLUMN] = author_ids.astype("int64")
    return result


def _joined_semicolon_values(values: pd.Series) -> str:
    """Join unique IDs from values that may already be semicolon-delimited.

    :param values: IDs or semicolon-delimited ID strings.
    :return: Unique IDs joined by semicolons in encounter order.
    """
    flattened: list[Any] = []
    for value in values:
        if isinstance(value, str):
            flattened.extend(value.split(";"))
        elif isinstance(value, (list, tuple, set)):
            flattened.extend(value)
        elif not pd.isna(value):
            flattened.append(value)
    return _joined_unique_ids(pd.Series(flattened, dtype="object"))


def _merged_affiliation_indexes(values: pd.Series) -> Any:
    """Combine affiliation-index maps while preserving first-seen key values.

    :param values: Per-author affiliation-index maps.
    :return: Combined mapping, or the first nonmissing value if maps are absent.
    """
    merged: dict[Any, Any] = {}
    first_value: Any = pd.NA
    for value in values:
        if isinstance(value, dict):
            for key, item in value.items():
                merged.setdefault(key, item)
        elif first_value is pd.NA and not pd.isna(value):
            first_value = value
    return merged if merged else first_value


def _joined_unique_ids(values: pd.Series, *, split_delimited_values: bool = False) -> str:
    """Join unique identifier values in encounter order.

    :param values: Identifier values, including optional lists of IDs.
    :param split_delimited_values: Split original source values on hyphens.
    :return: Semicolon-delimited identifier string.
    """
    identifiers: list[str] = []
    seen: set[str] = set()
    for value in values:
        if isinstance(value, (list, tuple)):
            items = value
        elif pd.isna(value):
            continue
        else:
            items = [value]
        for item in items:
            if pd.isna(item):
                continue
            tokens = str(item).split("-") if split_delimited_values else [str(item)]
            for token in tokens:
                token = token.strip()
                if not token:
                    continue
                try:
                    numeric_value = float(token)
                    if numeric_value.is_integer():
                        token = str(int(numeric_value))
                except ValueError:
                    pass
                if token not in seen:
                    seen.add(token)
                    identifiers.append(token)
    return ";".join(identifiers)


def coauthor_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize total, mean, and median coauthors across distinct publications.

    :param frame: Article-author rows with publication author counts.
    :return: Summary fields, containing missing markers when unavailable.
    """
    empty = {
        TOTAL_COAUTHORS_ACROSS_PUBLICATIONS: pd.NA,
        MEAN_COAUTHORS_PER_PUBLICATION: pd.NA,
        MEDIAN_COAUTHORS_PER_PUBLICATION: pd.NA,
    }
    required_columns = {EID_COLUMN, PUBLICATION_AUTHOR_COUNT_COLUMN}
    if not required_columns.issubset(frame.columns):
        return empty

    publication_counts = frame[[EID_COLUMN, PUBLICATION_AUTHOR_COUNT_COLUMN]].dropna(
        subset=[EID_COLUMN]
    )
    publication_counts[PUBLICATION_AUTHOR_COUNT_COLUMN] = pd.to_numeric(
        publication_counts[PUBLICATION_AUTHOR_COUNT_COLUMN], errors="coerce"
    )
    publication_counts = publication_counts.dropna(subset=[PUBLICATION_AUTHOR_COUNT_COLUMN])
    publication_counts = publication_counts.drop_duplicates(subset=[EID_COLUMN])
    if publication_counts.empty:
        return empty

    coauthors = (publication_counts[PUBLICATION_AUTHOR_COUNT_COLUMN] - 1).clip(lower=0)
    total_coauthors = int(coauthors.sum())
    publication_count = len(publication_counts)
    return {
        TOTAL_COAUTHORS_ACROSS_PUBLICATIONS: total_coauthors,
        MEAN_COAUTHORS_PER_PUBLICATION: total_coauthors / publication_count,
        MEDIAN_COAUTHORS_PER_PUBLICATION: float(coauthors.median()),
    }


def article_general_asjc_subject_areas(frame: pd.DataFrame) -> dict[int, str]:
    """Combine ASJC level-two labels present in article records.

    :param frame: Article-author rows.
    :return: Sorted mapping from subject codes to labels.
    """
    if PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS_COLUMN not in frame.columns:
        return {}

    result: dict[int, str] = {}
    for value in frame[PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS_COLUMN].dropna():
        if isinstance(value, dict):
            for code, label in value.items():
                try:
                    result[int(code)] = str(label)
                except (TypeError, ValueError):
                    continue
    return dict(sorted(result.items()))


def article_general_asjc_subject_area_publication_counts(
    frame: pd.DataFrame,
) -> dict[int, dict[str, int | str]]:
    """Count distinct publications by ASJC level-two subject area.

    :param frame: Article-author rows with publication-level ASJC summaries.
    :return: Sorted code-to-category-and-count mapping.
    """
    if (
        EID_COLUMN not in frame.columns
        or PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS_COLUMN not in frame.columns
    ):
        return {}

    publication_subjects = frame[
        [EID_COLUMN, PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS_COLUMN]
    ].dropna(subset=[EID_COLUMN])
    publication_subjects = publication_subjects.drop_duplicates(subset=[EID_COLUMN])

    counts: dict[int, int] = {}
    labels: dict[int, str] = {}
    for value in publication_subjects[PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS_COLUMN].dropna():
        if not isinstance(value, dict):
            continue
        for code, label in value.items():
            try:
                code_int = int(code)
            except (TypeError, ValueError):
                continue
            counts[code_int] = counts.get(code_int, 0) + 1
            labels[code_int] = str(label)

    return {code: {"category": labels[code], "n": counts[code]} for code in sorted(counts)}
