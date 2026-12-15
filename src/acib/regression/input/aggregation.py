# Copyright © 2026 TU Wien

"""Aggregate researcher-level regression features and field evidence."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from acib.constants import (
    ABSOLUTE_P_TOP_1,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_10,
    ACADEMIC_AGE,
    EID,
    FIRST_YEAR,
    HAZEN_PERCENTILE,
    IS_INBRED,
    N_PUBLIC,
    PRIMARY_FIELD,
    RESEARCHER_ID,
    TITLE_CLASS,
)
from acib.mobility.constants import (
    ARTICLE_COVER_DATE as COVER_DATE,
    COAFFILIATION_PUBLICATION_SHARE,
    IS_INBREEDING_PROXY,
    MEAN_COAUTHORS_PER_PUBLICATION,
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_AUTHOR_AWAY_YEARS_ABROAD,
    N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
    N_AWAY_YEARS_ABROAD_PERIOD,
    N_AWAY_YEARS_DOMESTIC_PERIOD,
    N_UNIQUE,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS as ARTICLE_ASJC_FIELD_COLUMN,
)
from acib.name_disambiguation.constants import (
    AUTHOR_IDS,
    SELECTED_DISAMBIGUATED_CLUSTER_ID as SELECTED_CLUSTER_ID,
)
from acib.regression.constants import (
    BROAD_ASJC_DESCRIPTIONS,
    COAUTHORS_50_REACHABLE,
    DI1,
    DI5,
    DOMAIN_SHARE_COLUMNS,
    FIELD_SHARE_COLUMNS,
    IMPACT_ASJC_FIELD_COLUMN,
    IMPACT_PUBLICATION_YEAR_RANGE,
    N_COAUTHORS_50,
    PRIMARY_FIELD_SHARE,
    PTOP_10_FRACTION,
    PUBLIC_PROD,
    PUBYEAR,
)
from acib.regression.fields import (
    FieldShareResult,
    field_share_diagnostics,
)

from .publications import (
    _PUBLICATION_AUTHOR_IDS,
    parse_python_literal,
)


def slugify_subject_category(category: str) -> str:
    """Convert a subject category into the historical count-column suffix.

    :param category: ASJC category label.
    :return: Lowercase underscore slug.
    """
    normalized = re.sub(r"^general\s+", "", category.strip(), flags=re.IGNORECASE)
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", normalized.lower()).strip("_")
    return normalized or "unknown"


def empty_research_field_shares(
    professor_articles: pd.DataFrame, group_column: str
) -> FieldShareResult:
    """Represent researchers with no Research publications using zero field shares.

    :param professor_articles: Unfiltered professor-publication rows.
    :param group_column: Researcher identifier column.
    :return: Empty publication contributions and zero-valued field-share rows.
    """
    shares = pd.DataFrame(
        {
            group_column: professor_articles[group_column].drop_duplicates().tolist(),
            **{column: 0.0 for column in (*FIELD_SHARE_COLUMNS, *DOMAIN_SHARE_COLUMNS)},
            "effective_n_fields": np.nan,
        }
    )
    contributions = pd.DataFrame(
        columns=[
            group_column,
            EID,
            "field_code",
            "field",
            "field_share_column",
            "domain",
            "domain_share_column",
            "field_weight",
            "n_publication_fields",
            "is_unclassified",
        ]
    )
    diagnostics = field_share_diagnostics(
        shares=shares,
        contributions=contributions,
        group_column=group_column,
        publication_column=EID,
    )
    return FieldShareResult(shares, contributions, diagnostics)


def coauthor_concentration_by_professor(author_articles: pd.DataFrame) -> pd.DataFrame:
    """Count the fixed-ranked coauthor core covering more than half of a bibliography.

    The denominator includes every distinct publication, including solo-authored
    publications. Coauthor publication counts are calculated once, before the
    ranked removal loop; shared publications are removed only once.

    :param author_articles: Full, deduplicated professor-publication rows.
    :return: One concentration count per available researcher key.
    """
    grouping_column = regression_grouping_column(author_articles)
    columns = [grouping_column, N_COAUTHORS_50, COAUTHORS_50_REACHABLE]
    required = {EID, AUTHOR_IDS, _PUBLICATION_AUTHOR_IDS, grouping_column}
    if not required.issubset(author_articles.columns):
        return pd.DataFrame(columns=columns)

    records: list[dict[str, Any]] = []
    for professor_id, group in author_articles.groupby(grouping_column, sort=False, dropna=False):
        publications = group.dropna(subset=[EID]).drop_duplicates(subset=[EID])
        total_publications = len(publications)
        if total_publications == 0:
            concentration = 0
            reachable = 0
        else:
            self_ids = {identifier for identifier in group[AUTHOR_IDS].dropna().map(str)}
            publication_authors = {
                eid: set(author_ids) - self_ids
                for eid, author_ids in zip(
                    publications[EID],
                    publications[_PUBLICATION_AUTHOR_IDS],
                    strict=True,
                )
                if isinstance(author_ids, (list, tuple, set))
            }
            counts: dict[str, int] = {}
            for coauthors in publication_authors.values():
                for coauthor_id in coauthors:
                    counts[coauthor_id] = counts.get(coauthor_id, 0) + 1

            removed_publications: set[Any] = set()
            concentration = 0
            reachable = 0
            ranked_coauthors = sorted(
                counts, key=lambda identifier: (-counts[identifier], identifier)
            )
            for number_selected, coauthor_id in enumerate(ranked_coauthors, start=1):
                removed_publications.update(
                    eid
                    for eid, coauthors in publication_authors.items()
                    if coauthor_id in coauthors
                )
                if total_publications - len(removed_publications) < total_publications / 2:
                    concentration = number_selected
                    reachable = 1
                    break
        records.append(
            {
                grouping_column: professor_id,
                N_COAUTHORS_50: concentration,
                COAUTHORS_50_REACHABLE: reachable,
            }
        )
    return pd.DataFrame.from_records(records, columns=columns)


def aggregate_regression_input(author_articles: pd.DataFrame) -> pd.DataFrame:
    """Aggregate publication rows into one regression record per researcher.

    :param author_articles: Impact-filtered professor-publication rows.
    :return: Researcher-level aggregates and derived outcome columns.
    """
    grouping_column = regression_grouping_column(author_articles)
    aggregation_data = author_articles.copy()
    if PUBYEAR in aggregation_data:
        impact_year = pd.to_numeric(aggregation_data[PUBYEAR], errors="coerce")
    elif COVER_DATE in aggregation_data:
        impact_year = pd.to_datetime(aggregation_data[COVER_DATE], errors="coerce").dt.year
    else:
        impact_year = pd.Series(np.nan, index=aggregation_data.index)
    impact_fraction = pd.to_numeric(
        aggregation_data.get("ptop10_frac", pd.Series(np.nan, index=aggregation_data.index)),
        errors="coerce",
    )
    impact_eids = aggregation_data.get(EID, pd.Series(pd.NA, index=aggregation_data.index))
    impact_available = (
        impact_fraction.notna()
        & impact_year.between(*IMPACT_PUBLICATION_YEAR_RANGE)
        & impact_eids.notna()
    )
    aggregation_data["_impact_eligible_eid"] = impact_eids.where(impact_available)
    aggregation_data["_impact_year"] = impact_year.where(impact_available)
    subject_count_columns = [c for c in aggregation_data.columns if c.startswith("n_public_")]
    aggregation = {
        SELECTED_CLUSTER_ID: (SELECTED_CLUSTER_ID, "first"),
        "pp_top_1": ("pp_top_1", "mean"),
        "pp_top_5": ("pp_top_5", "mean"),
        "pp_top_10": ("pp_top_10", "mean"),
        ABSOLUTE_P_TOP_10: (
            PTOP_10_FRACTION,
            lambda values: pd.to_numeric(values, errors="coerce").sum(min_count=1),
        ),
        ABSOLUTE_P_TOP_5: (
            "ptop5_frac",
            lambda values: pd.to_numeric(values, errors="coerce").sum(min_count=1),
        ),
        ABSOLUTE_P_TOP_1: (
            "ptop1_frac",
            lambda values: pd.to_numeric(values, errors="coerce").sum(min_count=1),
        ),
        PUBLIC_PROD: (PUBLIC_PROD, "first"),
        HAZEN_PERCENTILE: (HAZEN_PERCENTILE, "mean"),
        N_PUBLIC: (N_UNIQUE, "first"),
        ACADEMIC_AGE: ("academic_age_years", "first"),
        IS_INBRED: (IS_INBREEDING_PROXY, "first"),
        "n_affiliations": ("n_affiliations", "first"),
        "title": (TITLE_CLASS, "first"),
        "publication_mobility": ("has_publication_mobility", "first"),
        "short_publication_mobility": ("short_publication_mobility", "first"),
        "long_publication_mobility": ("long_publication_mobility", "first"),
        "n_coaffiliation_publications": ("n_coaffiliation_publications", "first"),
        "n_coaffiliations": ("n_coaffiliations", "first"),
        COAFFILIATION_PUBLICATION_SHARE: (COAFFILIATION_PUBLICATION_SHARE, "first"),
        "n_away_years": ("n_away_years", "first"),
        "n_away_years_domestic": ("n_away_years_domestic", "first"),
        "n_away_years_abroad": ("n_away_years_abroad", "first"),
        N_AWAY_YEARS_DOMESTIC_PERIOD: (N_AWAY_YEARS_DOMESTIC_PERIOD, "first"),
        N_AWAY_YEARS_ABROAD_PERIOD: (N_AWAY_YEARS_ABROAD_PERIOD, "first"),
        N_AUTHOR_AWAY_YEARS_DOMESTIC: (N_AUTHOR_AWAY_YEARS_DOMESTIC, "first"),
        N_AUTHOR_AWAY_YEARS_ABROAD: (N_AUTHOR_AWAY_YEARS_ABROAD, "first"),
        N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD: (N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD, "first"),
        N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD: (N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD, "first"),
        "total_coauthors_across_publications": ("total_coauthors_across_publications", "first"),
        MEAN_COAUTHORS_PER_PUBLICATION: (MEAN_COAUTHORS_PER_PUBLICATION, "first"),
        MEDIAN_COAUTHORS_PER_PUBLICATION: (MEDIAN_COAUTHORS_PER_PUBLICATION, "first"),
        PRIMARY_FIELD: (PRIMARY_FIELD, "first"),
        PRIMARY_FIELD_SHARE: (PRIMARY_FIELD_SHARE, "first"),
        FIRST_YEAR: (FIRST_YEAR, "first"),
        DI1: (DI1, "median"),
        DI5: (DI5, "median"),
    }
    if N_UNIQUE not in author_articles.columns and EID in author_articles.columns:
        aggregation[N_PUBLIC] = (EID, "nunique")
    if EID in author_articles.columns:
        aggregation["n_public_impact"] = ("_impact_eligible_eid", "nunique")
        aggregation["_first_impact_year"] = ("_impact_year", "min")
        aggregation["_last_impact_year"] = ("_impact_year", "max")
    aggregation.update({column: (column, "first") for column in subject_count_columns})
    existing = {
        output: spec
        for output, spec in aggregation.items()
        if output != grouping_column and spec[0] in aggregation_data.columns
    }
    result = aggregation_data.groupby(grouping_column).agg(**existing)
    for period_column in (N_AWAY_YEARS_DOMESTIC_PERIOD, N_AWAY_YEARS_ABROAD_PERIOD):
        if period_column not in result.columns:
            continue
        period_values = pd.to_numeric(result[period_column], errors="raise")
        if period_values.isna().any() or not period_values.mod(1).eq(0).all():
            raise ValueError(
                f"Regression mobility period field '{period_column}' must be integral."
            )
        result[period_column] = period_values.astype("int64")
    for author_mobility_column in (
        N_AUTHOR_AWAY_YEARS_DOMESTIC,
        N_AUTHOR_AWAY_YEARS_ABROAD,
        N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
        N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    ):
        if author_mobility_column not in result.columns:
            continue
        mobility_values = pd.to_numeric(result[author_mobility_column], errors="raise")
        if (
            mobility_values.isna().any()
            or not mobility_values.mod(1).eq(0).all()
            or mobility_values.lt(0).any()
        ):
            raise ValueError(
                f"Regression mobility field '{author_mobility_column}' must be "
                "a nonnegative integer."
            )
        result[author_mobility_column] = mobility_values.astype("int64")
    if {"_first_impact_year", "_last_impact_year"}.issubset(result.columns):
        impact_span = result["_last_impact_year"] - result["_first_impact_year"] + 1
        result["public_prod_impact"] = result["n_public_impact"].div(
            impact_span.where(impact_span.gt(0))
        )
        result = result.drop(columns=["_first_impact_year", "_last_impact_year"])
    else:
        result["public_prod_impact"] = np.nan
    return add_derived_regression_columns(result).reset_index()


def regression_grouping_column(author_articles: pd.DataFrame) -> str:
    """Select the available researcher key for regression grouping.

    :param author_articles: Publication-author records.
    :return: Researcher identifier column name.
    :raises KeyError: If no supported researcher key is present.
    """
    for column in (RESEARCHER_ID, SELECTED_CLUSTER_ID, AUTHOR_IDS):
        if column in author_articles.columns:
            return column
    raise KeyError(
        "Regression input requires sc_id, selected_disambiguated_cluster_id, or author_ids."
    )


def regression_field_share_source_column(author_articles: pd.DataFrame) -> str:
    """Choose the preferred available article field column for share calculation.

    :param author_articles: Publication-author records.
    :return: Impact ASJC field column when available, otherwise general ASJC field column.
    """
    return (
        IMPACT_ASJC_FIELD_COLUMN
        if IMPACT_ASJC_FIELD_COLUMN in author_articles.columns
        else ARTICLE_ASJC_FIELD_COLUMN
    )


def add_derived_regression_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Add logarithmic, rate, and squared-age regression features.

    :param data: Aggregated regression records.
    :return: Copy with derived columns for available source fields.
    """
    result = data.copy()
    if {N_PUBLIC, ACADEMIC_AGE}.issubset(result.columns):
        result["publication_rate"] = result[N_PUBLIC] / result[ACADEMIC_AGE]
        result["log_publication_rate"] = np.log1p(result[N_PUBLIC] / result[ACADEMIC_AGE])
    if N_PUBLIC in result.columns:
        result["log_n_public"] = np.log1p(result[N_PUBLIC])
    if "n_affiliations" in result.columns:
        result["log_n_affiliations"] = np.log1p(result["n_affiliations"])
    if ACADEMIC_AGE in result.columns:
        result["academic_age_sq"] = result[ACADEMIC_AGE] ** 2
    return result


def broad_subject_publication_counts(value: Any) -> dict[str, int]:
    """Aggregate detailed subject publication counts into broad ASJC columns.

    :param value: Parsed or serialized ASJC publication-count mapping.
    :return: Mapping from generated count-column name to summed publication count.
    """
    counts: dict[str, int] = {}
    for code, category, count in parse_subject_publication_count_entries(value):
        broad_code = code // 100 if code >= 100 else code
        broad_category = BROAD_ASJC_DESCRIPTIONS.get(broad_code, category)
        column = f"n_public_{slugify_subject_category(broad_category)}"
        counts[column] = counts.get(column, 0) + count
    return counts


def safe_divide(numerator: Any, denominator: Any) -> pd.Series:
    """Divide numeric values while treating zero-over-zero as zero.

    :param numerator: Numeric numerator values.
    :param denominator: Numeric denominator values.
    :return: Aligned quotient series with zero denominators handled as missing except 0/0.
    """
    numerator_series = pd.to_numeric(numerator, errors="coerce")
    denominator_series = pd.to_numeric(denominator, errors="coerce")
    if not isinstance(denominator_series, pd.Series):
        denominator_series = pd.Series([denominator_series])
    if not isinstance(numerator_series, pd.Series):
        numerator_series = pd.Series(numerator_series, index=denominator_series.index)
    else:
        numerator_series = numerator_series.reindex(denominator_series.index)
    result = numerator_series / denominator_series.replace(0, np.nan)
    return result.mask(denominator_series.eq(0) & numerator_series.fillna(0).eq(0), 0.0)


def primary_asjc_field(value: Any) -> tuple[str | None, float | None]:
    """Find the most prevalent detailed ASJC category and its share.

    :param value: Parsed or serialized ASJC publication-count mapping.
    :return: Primary category and its fraction of all counted publications.
    """
    entries = parse_subject_publication_count_entries(value)
    if not entries:
        return None, None
    total = sum(count for _, _, count in entries)
    if total <= 0:
        return None, None
    _, category, count = max(entries, key=lambda item: (item[2], item[1]))
    return category, count / total


def parse_subject_publication_count_entries(value: Any) -> list[tuple[int, str, int]]:
    """Parse valid code/category/count entries from a subject-count mapping.

    :param value: Parsed or serialized mapping.
    :return: Entries as ``(ASJC code, category, count)`` tuples.
    """
    parsed = parse_python_literal(value)
    if not isinstance(parsed, dict):
        return []
    result: list[tuple[int, str, int]] = []
    for code, entry in parsed.items():
        if not isinstance(entry, dict):
            continue
        try:
            code_int = int(code)
            count = int(entry.get("n", 0))
        except (TypeError, ValueError):
            continue
        category = str(entry.get("category", "")).strip()
        if category:
            result.append((code_int, category, count))
    return result
