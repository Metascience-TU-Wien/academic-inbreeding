# Copyright © 2026 TU Wien

"""Estimate early-career affiliation evidence for mobility analysis."""

from __future__ import annotations

from typing import Any

import pandas as pd

from acib.constants import (
    AFFILIATION_ID as AFFILIATION_ID_COLUMN,
    AFFILIATION_ID_PARENT as AFFILIATION_ID_PARENT_COLUMN,
    EID as EID_COLUMN,
)
from acib.mobility.constants import (
    AFFILIATION_ADDRESS as AFFILIATION_ADDRESS_COLUMN,
    AFFILIATION_PREFERRED_NAME as AFFILIATION_PREFERRED_NAME_COLUMN,
    AFFILIATION_TYPE as AFFILIATION_TYPE_COLUMN,
    ARTICLE_AFFILIATION_ID as ARTICLE_AFFILIATION_ID_COLUMN,
    ARTICLE_COVER_DATE as ARTICLE_COVER_DATE_COLUMN,
    ARTICLE_DOI,
    ARTICLE_SOURCE_ID as ARTICLE_SOURCE_ID_COLUMN,
    CITY as CITY_COLUMN,
    COUNTRY as COUNTRY_COLUMN,
    EARLY_AFFILIATION_METHODS,
    MOBILITY_INSTITUTION_KEY as MOBILITY_INSTITUTION_KEY_COLUMN,
)
from acib.mobility.input import (
    parse_literal,
)
from acib.name_disambiguation.constants import (
    ARTICLE_PUBLICATION_NAME,
)

_PUBLICATION_EVENT_KEY_COLUMN = "publication_event_key"
_PUBLICATION_ORDER_COLUMN = "publication_order"
_AFFILIATION_METADATA_COLUMNS = [
    AFFILIATION_ID_COLUMN,
    AFFILIATION_PREFERRED_NAME_COLUMN,
    AFFILIATION_TYPE_COLUMN,
    AFFILIATION_ADDRESS_COLUMN,
    CITY_COLUMN,
    COUNTRY_COLUMN,
    AFFILIATION_ID_PARENT_COLUMN,
]


def validate_early_affiliation_parameters(
    *,
    early_affiliation_method: str,
    first_affiliation_publication_count: int,
    first_affiliation_year_count: int,
    min_publication_history_years: int | None,
) -> None:
    """Validate supported early-affiliation options.

    :param early_affiliation_method: Selected estimation method.
    :param first_affiliation_publication_count: Number of early publications.
    :param first_affiliation_year_count: Number of early years.
    :param min_publication_history_years: Optional minimum history length.
    :raises ValueError: If a method or numeric option is unsupported.
    """
    if early_affiliation_method not in EARLY_AFFILIATION_METHODS:
        allowed = ", ".join(sorted(EARLY_AFFILIATION_METHODS))
        raise ValueError(
            f"early_affiliation_method must be one of {allowed}; got "
            f"{early_affiliation_method!r}"
        )
    if first_affiliation_publication_count < 1:
        raise ValueError("first_affiliation_publication_count must be at least 1")
    if first_affiliation_year_count < 1:
        raise ValueError("first_affiliation_year_count must be at least 1")
    if min_publication_history_years is not None and min_publication_history_years < 0:
        raise ValueError("min_publication_history_years must be greater than or equal to 0")


def institution_sets(
    group: pd.DataFrame,
) -> tuple[pd.Timestamp, pd.Timestamp, set[Any], set[Any], set[Any]]:
    """Summarize the first, last, and shared institution sets.

    :param group: Prepared publication rows for one author.
    :return: Boundary dates, boundary institution sets, and their intersection.
    """
    first_date = group[ARTICLE_COVER_DATE_COLUMN].min()
    last_date = group[ARTICLE_COVER_DATE_COLUMN].max()
    first_set = institution_set_at_date(group=group, date=first_date)
    last_set = institution_set_at_date(group=group, date=last_date)
    return first_date, last_date, first_set, last_set, first_set & last_set


def institution_set_at_date(group: pd.DataFrame, date: pd.Timestamp) -> set[Any]:
    """Return institutions recorded on the given date.

    :param group: Prepared publication rows for one author.
    :param date: Date whose institution set is requested.
    :return: Nonmissing institution identifiers.
    """
    return set(
        group.loc[group[ARTICLE_COVER_DATE_COLUMN] == date, MOBILITY_INSTITUTION_KEY_COLUMN]
        .dropna()
        .unique()
        .tolist()
    )


def affiliation_set_at_date(
    group: pd.DataFrame,
    date: pd.Timestamp,
    *,
    column: str = ARTICLE_AFFILIATION_ID_COLUMN,
) -> set[int]:
    """Return normalized affiliation IDs recorded on a given date.

    :param group: Prepared publication rows.
    :param date: Date whose affiliations are requested.
    :param column: Affiliation identifier field.
    :return: Integral affiliation identifiers.
    """
    if column not in group.columns or pd.isna(date):
        return set()
    return normalized_int_set(group.loc[group[ARTICLE_COVER_DATE_COLUMN] == date, column])


def normalized_int_set(values: Any) -> set[int]:
    """Convert scalar or collection values to a set of integral numbers.

    :param values: Values to normalize.
    :return: Nonmissing integral values.
    """
    if values is None:
        return set()
    if isinstance(values, pd.Series):
        iterable = values.tolist()
    elif isinstance(values, (list, tuple, set)):
        iterable = list(values)
    else:
        iterable = [values]

    result: set[int] = set()
    for value in iterable:
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except (TypeError, ValueError):
            pass

        numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.isna(numeric):
            continue
        if float(numeric).is_integer():
            result.add(int(numeric))
    return result


def parse_text_list(value: Any) -> list[str]:
    """Parse and deduplicate nonempty text values while preserving order.

    :param value: Scalar, sequence, or serialized sequence.
    :return: Unique normalized text values.
    """
    parsed = parse_literal(value=value)
    values = parsed if isinstance(parsed, (list, tuple, set)) else [parsed]
    result: list[str] = []
    seen: set[str] = set()
    for item in values:
        if item is None or pd.isna(item):
            continue
        text = str(item).strip()
        key = text.casefold()
        if text and key not in {"nan", "none", "null"} and key not in seen:
            result.append(text)
            seen.add(key)
    return result


def first_publication_affiliation_estimate(
    group: pd.DataFrame,
    *,
    publication_count: int,
) -> tuple[list[int], dict[int, int], int, str]:
    """Estimate early affiliations from the first distinct publications.

    :param group: Publication-affiliation rows for one author.
    :param publication_count: Number of earliest publications to inspect.
    :return: Selected IDs, occurrence counts, observed publication count, and status.
    :raises ValueError: If ``publication_count`` is less than one.
    """
    if publication_count < 1:
        raise ValueError("first_affiliation_publication_count must be at least 1")
    if EID_COLUMN not in group.columns:
        return [], {}, 0, "manual_review_missing_eid_column"

    required_columns = [
        EID_COLUMN,
        ARTICLE_COVER_DATE_COLUMN,
        ARTICLE_AFFILIATION_ID_COLUMN,
    ]
    optional_columns = [
        column
        for column in (ARTICLE_DOI, ARTICLE_SOURCE_ID_COLUMN, ARTICLE_PUBLICATION_NAME)
        if column in group.columns
    ]
    publication_rows = group[required_columns + optional_columns].dropna(
        subset=[EID_COLUMN, ARTICLE_COVER_DATE_COLUMN, ARTICLE_AFFILIATION_ID_COLUMN]
    )
    if publication_rows.empty:
        return [], {}, 0, "manual_review_no_publication_affiliations"

    publication_rows = publication_rows.assign(
        **{_PUBLICATION_EVENT_KEY_COLUMN: conservative_publication_event_keys(publication_rows)}
    )

    publications = (
        publication_rows[[_PUBLICATION_EVENT_KEY_COLUMN, ARTICLE_COVER_DATE_COLUMN, EID_COLUMN]]
        .drop_duplicates(subset=[_PUBLICATION_EVENT_KEY_COLUMN])
        .sort_values([ARTICLE_COVER_DATE_COLUMN, EID_COLUMN], kind="mergesort")
        .reset_index(drop=True)
    )
    observed_publications = len(publications)
    if observed_publications < publication_count:
        return [], {}, observed_publications, "manual_review_not_enough_publications"

    first_publications = publications.head(publication_count).copy()
    first_publications[_PUBLICATION_ORDER_COLUMN] = range(len(first_publications))

    affiliations = publication_rows.merge(
        first_publications[[_PUBLICATION_EVENT_KEY_COLUMN, _PUBLICATION_ORDER_COLUMN]],
        on=_PUBLICATION_EVENT_KEY_COLUMN,
        how="inner",
    ).copy()
    affiliations[ARTICLE_AFFILIATION_ID_COLUMN] = pd.to_numeric(
        affiliations[ARTICLE_AFFILIATION_ID_COLUMN], errors="coerce"
    )
    affiliations = affiliations.dropna(subset=[ARTICLE_AFFILIATION_ID_COLUMN])
    if affiliations.empty:
        return [], {}, observed_publications, "manual_review_no_first_affiliations"

    affiliations[ARTICLE_AFFILIATION_ID_COLUMN] = affiliations[
        ARTICLE_AFFILIATION_ID_COLUMN
    ].astype("int64")
    publication_affiliations = affiliations.drop_duplicates(
        subset=[_PUBLICATION_EVENT_KEY_COLUMN, ARTICLE_AFFILIATION_ID_COLUMN]
    )

    raw_counts = (
        publication_affiliations[ARTICLE_AFFILIATION_ID_COLUMN]
        .value_counts(sort=False)
        .astype(int)
        .to_dict()
    )
    counts = {int(affiliation_id): int(count) for affiliation_id, count in raw_counts.items()}
    max_count = max(counts.values())
    tied_ids = {affiliation_id for affiliation_id, count in counts.items() if count == max_count}
    first_seen = (
        publication_affiliations[
            publication_affiliations[ARTICLE_AFFILIATION_ID_COLUMN].isin(tied_ids)
        ]
        .groupby(ARTICLE_AFFILIATION_ID_COLUMN)[_PUBLICATION_ORDER_COLUMN]
        .min()
    )
    earliest_order = first_seen.min()
    selected_ids = sorted(
        int(affiliation_id)
        for affiliation_id, order in first_seen.items()
        if order == earliest_order
    )

    status = "assigned"
    if len(tied_ids) > 1:
        status = "assigned_by_first_publication_tie_break"
    if len(selected_ids) > 1:
        status = "assigned_multiple_first_publication_affiliations"

    return selected_ids, dict(sorted(counts.items())), observed_publications, status


def normalized_publication_doi(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    doi = str(value).strip().casefold()
    if doi in {"", "nan", "none", "null"}:
        return ""
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix) :].strip()
            break
    return doi


def conservative_publication_event_keys(publications: pd.DataFrame) -> pd.Series:
    eid_key = "eid:" + publications[EID_COLUMN].astype(str)
    required_columns = {ARTICLE_DOI, ARTICLE_SOURCE_ID_COLUMN, ARTICLE_PUBLICATION_NAME}
    if not required_columns.issubset(publications.columns):
        return eid_key

    doi = publications[ARTICLE_DOI].map(normalized_publication_doi)
    date = publications[ARTICLE_COVER_DATE_COLUMN].map(normalized_publication_text)
    source = publications[ARTICLE_SOURCE_ID_COLUMN].map(normalized_publication_text)
    title = publications[ARTICLE_PUBLICATION_NAME].map(normalized_publication_text)
    exact_duplicate_key_available = doi.ne("") & date.ne("") & source.ne("") & title.ne("")
    duplicate_key = "doi:" + doi + "|date:" + date + "|source:" + source + "|title:" + title
    return duplicate_key.where(exact_duplicate_key_available, eid_key)


def normalized_publication_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = " ".join(str(value).strip().casefold().split())
    if text in {"", "nan", "none", "null"}:
        return ""
    return text


def publication_rows_for_early_affiliation(group: pd.DataFrame) -> pd.DataFrame:
    if EID_COLUMN not in group.columns:
        return pd.DataFrame()
    required_columns = [
        EID_COLUMN,
        ARTICLE_COVER_DATE_COLUMN,
        ARTICLE_AFFILIATION_ID_COLUMN,
    ]
    optional_columns = [
        column
        for column in (ARTICLE_DOI, ARTICLE_SOURCE_ID_COLUMN, ARTICLE_PUBLICATION_NAME)
        if column in group.columns
    ]
    missing_columns = [column for column in required_columns if column not in group.columns]
    if missing_columns:
        return pd.DataFrame()
    publication_rows = group[required_columns + optional_columns].dropna(
        subset=[EID_COLUMN, ARTICLE_COVER_DATE_COLUMN, ARTICLE_AFFILIATION_ID_COLUMN]
    )
    if publication_rows.empty:
        return publication_rows
    return publication_rows.assign(
        **{_PUBLICATION_EVENT_KEY_COLUMN: conservative_publication_event_keys(publication_rows)}
    )


def publication_event_frame(publication_rows: pd.DataFrame) -> pd.DataFrame:
    if publication_rows.empty:
        return pd.DataFrame(
            columns=[
                _PUBLICATION_EVENT_KEY_COLUMN,
                ARTICLE_COVER_DATE_COLUMN,
                EID_COLUMN,
            ]
        )
    return (
        publication_rows[[_PUBLICATION_EVENT_KEY_COLUMN, ARTICLE_COVER_DATE_COLUMN, EID_COLUMN]]
        .drop_duplicates(subset=[_PUBLICATION_EVENT_KEY_COLUMN])
        .sort_values([ARTICLE_COVER_DATE_COLUMN, EID_COLUMN], kind="mergesort")
        .reset_index(drop=True)
    )


def first_year_affiliation_presence_estimate(
    group: pd.DataFrame,
    *,
    year_count: int,
) -> tuple[list[int], dict[int, int], int, str, int | None, int | None]:
    """Estimate early affiliations from the first calendar-year window.

    :param group: Publication-affiliation rows for one author.
    :param year_count: Number of years in the early window.
    :return: IDs, counts, publication count, status, and window boundary years.
    :raises ValueError: If ``year_count`` is less than one.
    """
    if year_count < 1:
        raise ValueError("first_affiliation_year_count must be at least 1")
    if EID_COLUMN not in group.columns:
        return [], {}, 0, "manual_review_missing_eid_column", None, None

    publication_rows = publication_rows_for_early_affiliation(group)
    if publication_rows.empty:
        return [], {}, 0, "manual_review_no_publication_affiliations", None, None

    publications = publication_event_frame(publication_rows)
    if publications.empty:
        return [], {}, 0, "manual_review_no_publication_affiliations", None, None

    publication_years = pd.to_datetime(
        publications[ARTICLE_COVER_DATE_COLUMN], errors="coerce"
    ).dt.year.dropna()
    if publication_years.empty:
        return [], {}, 0, "manual_review_no_publication_affiliations", None, None

    first_year = int(publication_years.min())
    early_window_end_year = first_year + year_count - 1
    publication_year_by_event = pd.to_datetime(
        publications[ARTICLE_COVER_DATE_COLUMN], errors="coerce"
    ).dt.year
    early_publications = publications.loc[
        publication_year_by_event.between(first_year, early_window_end_year, inclusive="both")
    ].copy()
    observed_publications = len(early_publications)
    if early_publications.empty:
        return (
            [],
            {},
            0,
            "manual_review_no_publication_affiliations",
            first_year,
            early_window_end_year,
        )

    affiliations = publication_rows.merge(
        early_publications[[_PUBLICATION_EVENT_KEY_COLUMN]],
        on=_PUBLICATION_EVENT_KEY_COLUMN,
        how="inner",
    ).copy()
    affiliations[ARTICLE_AFFILIATION_ID_COLUMN] = pd.to_numeric(
        affiliations[ARTICLE_AFFILIATION_ID_COLUMN], errors="coerce"
    )
    affiliations = affiliations.dropna(subset=[ARTICLE_AFFILIATION_ID_COLUMN])
    if affiliations.empty:
        return (
            [],
            {},
            observed_publications,
            "manual_review_no_first_affiliations",
            first_year,
            early_window_end_year,
        )

    affiliations[ARTICLE_AFFILIATION_ID_COLUMN] = affiliations[
        ARTICLE_AFFILIATION_ID_COLUMN
    ].astype("int64")
    publication_affiliations = affiliations.drop_duplicates(
        subset=[_PUBLICATION_EVENT_KEY_COLUMN, ARTICLE_AFFILIATION_ID_COLUMN]
    )
    raw_counts = (
        publication_affiliations[ARTICLE_AFFILIATION_ID_COLUMN]
        .value_counts(sort=False)
        .astype(int)
        .to_dict()
    )
    counts = {int(affiliation_id): int(count) for affiliation_id, count in raw_counts.items()}
    early_affiliation_ids = sorted(counts)
    return (
        early_affiliation_ids,
        dict(sorted(counts.items())),
        observed_publications,
        "assigned",
        first_year,
        early_window_end_year,
    )


def first_publication_year(group: pd.DataFrame) -> int | None:
    """Return the earliest valid publication year in a group.

    :param group: Publication rows.
    :return: Earliest year, or ``None`` when no usable date exists.
    """
    if ARTICLE_COVER_DATE_COLUMN not in group.columns:
        return None
    dates = pd.to_datetime(group[ARTICLE_COVER_DATE_COLUMN], errors="coerce").dropna()
    if dates.empty:
        return None
    return int(dates.dt.year.min())
