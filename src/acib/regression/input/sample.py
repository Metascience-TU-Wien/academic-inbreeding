# Copyright © 2026 TU Wien

"""Prepare Mobility author summaries and select the regression sample."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from acib.common.titles import (
    TITLE_CLASS_COLUMN,
    TITLE_OUTPUT_COLUMN,
    classify_title_for_institution,
    professor_title_mask,
)
from acib.constants import (
    FIRST_YEAR,
    PERSON_TITLE,
    PRIMARY_FIELD,
)
from acib.mobility.constants import (
    ARTICLE_COVER_DATE as COVER_DATE,
    COAFFILIATION_PUBLICATION_SHARE,
    FIRST_DATE,
    IS_INBREEDING_PROXY,
    LAST_DATE,
    N_UNIQUE,
    PERSON_TITLE_RAW,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREA_PUBLICATION_COUNTS as ARTICLE_GENERAL_ASJC_COUNTS,
)
from acib.name_disambiguation.constants import (
    AUTHOR_IDS,
    SELECTED_DISAMBIGUATED_CLUSTER_ID as SELECTED_CLUSTER_ID,
)
from acib.regression.constants import (
    BROAD_ASJC_DESCRIPTIONS,
    PRIMARY_FIELD_SHARE,
    PUBLIC_PROD,
    PUBYEAR,
)

from .aggregation import (
    broad_subject_publication_counts,
    primary_asjc_field,
    regression_grouping_column,
    slugify_subject_category,
)
from .linkage import author_merge_frame
from .publications import normalize_author_identifier


def prepare_author_summary(
    authors: pd.DataFrame,
    *,
    research_articles: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Prepare researcher summaries and derive career and subject-area features.

    :param authors: Raw researcher summary records.
    :param research_articles: Optional Research-subtype publication evidence used for
        ``first_year``.
    :return: Normalized records with derived regression input columns.
    """
    result = authors.copy()
    raw_title = result.get(
        PERSON_TITLE,
        result.get(PERSON_TITLE_RAW, pd.Series("", index=result.index, dtype="object")),
    )
    classified_title = result.apply(
        lambda row: classify_title_for_institution(
            raw_title.loc[row.name],
            row.get("coaffiliated_professor_universities", row.get("university_name")),
        ),
        axis=1,
    )
    result[TITLE_CLASS_COLUMN] = classified_title
    if TITLE_OUTPUT_COLUMN in result and PERSON_TITLE_RAW not in result:
        existing_title = result[TITLE_OUTPUT_COLUMN]
        result[TITLE_OUTPUT_COLUMN] = existing_title.where(
            existing_title.notna() & existing_title.astype(str).str.strip().ne(""),
            result[TITLE_CLASS_COLUMN],
        )
    else:
        result[TITLE_OUTPUT_COLUMN] = result[TITLE_CLASS_COLUMN]
    if AUTHOR_IDS in result:
        result[AUTHOR_IDS] = result[AUTHOR_IDS].map(normalize_author_identifier)
    elif SELECTED_CLUSTER_ID in result:
        result[AUTHOR_IDS] = result[SELECTED_CLUSTER_ID].map(normalize_author_identifier)
    if ARTICLE_GENERAL_ASJC_COUNTS in result:
        result[[PRIMARY_FIELD, PRIMARY_FIELD_SHARE]] = (
            result[ARTICLE_GENERAL_ASJC_COUNTS].map(primary_asjc_field).apply(pd.Series)
        )
    mobility_first_year = pd.to_datetime(result[FIRST_DATE], errors="coerce").dt.year
    result[FIRST_YEAR] = mobility_first_year
    if research_articles is not None:
        result[FIRST_YEAR] = research_first_years(
            research_articles=research_articles,
            authors=result,
        ).reindex(result.index)
    if {N_UNIQUE, LAST_DATE}.issubset(result.columns):
        last_year = pd.to_datetime(result[LAST_DATE], errors="coerce").dt.year
        career_span = last_year - mobility_first_year + 1
        result[PUBLIC_PROD] = pd.to_numeric(result[N_UNIQUE], errors="coerce").div(
            career_span.where(career_span.gt(0))
        )
    else:
        result[PUBLIC_PROD] = np.nan
    result[COAFFILIATION_PUBLICATION_SHARE] = safe_divide_missing_zero_denominator(
        result.get("n_coaffiliation_publications"), result.get(N_UNIQUE)
    )
    return add_subject_publication_count_columns(result)


def research_first_years(*, research_articles: pd.DataFrame, authors: pd.DataFrame) -> pd.Series:
    """Derive each researcher’s first year from Research-subtype article evidence.

    :param research_articles: Research-subtype publication-author rows.
    :param authors: Prepared researcher records.
    :return: First Research publication year aligned to the researcher index.
    """
    result = pd.Series(np.nan, index=authors.index, dtype="float64")
    if research_articles.empty or AUTHOR_IDS not in research_articles.columns:
        return result
    lookup = author_merge_frame(authors)
    grouping_column = regression_grouping_column(lookup)
    date_column = COVER_DATE if COVER_DATE in research_articles else PUBYEAR
    if date_column not in research_articles:
        return result
    publication_year = (
        pd.to_datetime(research_articles[date_column], errors="coerce").dt.year
        if date_column == COVER_DATE
        else pd.to_numeric(research_articles[date_column], errors="coerce")
    )
    evidence = research_articles[[AUTHOR_IDS]].copy()
    evidence[FIRST_YEAR] = publication_year
    evidence = evidence.merge(
        lookup[[AUTHOR_IDS, grouping_column]].drop_duplicates(),
        on=AUTHOR_IDS,
        how="inner",
    )
    first_year_by_author = evidence.groupby(grouping_column)[FIRST_YEAR].min()
    return authors[grouping_column].map(first_year_by_author).astype("float64")


def filter_regression_authors(
    *,
    authors: pd.DataFrame,
    min_publications: int,
    professor_title_pattern: str,
    min_first_year: int | None = None,
) -> pd.DataFrame:
    """Keep qualifying professor records in the regression sample.

    :param authors: Prepared researcher summary records.
    :param min_publications: Strict publication-count threshold.
    :param professor_title_pattern: Case-insensitive professor title pattern.
    :param min_first_year: Optional inclusive career-start year threshold.
    :return: Filtered copy of researcher records.
    :raises KeyError: If year filtering is requested without ``first_year``.
    """
    result = authors.copy()
    title_column = PERSON_TITLE if PERSON_TITLE in result.columns else PERSON_TITLE_RAW
    if title_column in result.columns and professor_title_pattern:
        result = result[
            professor_title_mask(
                result,
                title_column=title_column,
                professor_title_pattern=professor_title_pattern,
            )
        ]
    result = result[result[IS_INBREEDING_PROXY].notna()]
    if min_first_year is not None:
        if FIRST_YEAR not in result.columns:
            raise KeyError("Regression first-year filtering requires a 'first_year' column.")
        result = result[pd.to_numeric(result[FIRST_YEAR], errors="coerce").ge(min_first_year)]
    if N_UNIQUE in result.columns:
        result = result[pd.to_numeric(result[N_UNIQUE], errors="coerce").gt(min_publications - 1)]
    return result.copy()


def add_subject_publication_count_columns(authors: pd.DataFrame) -> pd.DataFrame:
    """Expand ASJC publication-count dictionaries into broad-field count columns.

    :param authors: Researcher records, optionally containing ASJC count dictionaries.
    :return: Copy with one integer count column per broad ASJC field.
    """
    if ARTICLE_GENERAL_ASJC_COUNTS not in authors.columns:
        return authors
    result = authors.copy()
    count_rows = result[ARTICLE_GENERAL_ASJC_COUNTS].map(broad_subject_publication_counts)
    count_frame = pd.DataFrame(list(count_rows), index=result.index).fillna(0).astype(int)
    for description in BROAD_ASJC_DESCRIPTIONS.values():
        column = f"n_public_{slugify_subject_category(description)}"
        result[column] = count_frame.get(column, 0)
    return result


def safe_divide_missing_zero_denominator(numerator: Any, denominator: Any) -> pd.Series:
    """Divide numeric values, leaving zero denominators missing.

    :param numerator: Numeric numerator values.
    :param denominator: Numeric denominator values.
    :return: Aligned quotient series with zero denominators represented by ``NaN``.
    """
    numerator_series = pd.to_numeric(numerator, errors="coerce")
    denominator_series = pd.to_numeric(denominator, errors="coerce")
    if not isinstance(denominator_series, pd.Series):
        denominator_series = pd.Series([denominator_series])
    if not isinstance(numerator_series, pd.Series):
        numerator_series = pd.Series(numerator_series, index=denominator_series.index)
    else:
        numerator_series = numerator_series.reindex(denominator_series.index)
    return numerator_series / denominator_series.replace(0, np.nan)
