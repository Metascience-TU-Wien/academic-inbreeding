# Copyright © 2026 TU Wien

"""Infer mobility spells from publication affiliation observations."""

from __future__ import annotations

from itertools import (
    pairwise,
)
from typing import Any

import pandas as pd

from acib.common.geography import AUSTRIA_ISO3, normalize_iso_country, resolve_country
from acib.constants import (
    EID as EID_COLUMN,
)
from acib.mobility.constants import (
    AFFILIATION_COUNTRY_CODE,
    ARTICLE_COVER_DATE as ARTICLE_COVER_DATE_COLUMN,
    CITY,
    COAFFILIATION_PUBLICATION_SHARE,
    COUNTRY as COUNTRY_COLUMN,
    HAS_ANY_COAFFILIATION,
    HAS_PUBLICATION_MOBILITY,
    LONG_PUBLICATION_MOBILITY,
    MAX_AWAY_SPELL_YEARS,
    MOBILITY_INSTITUTION_KEY as MOBILITY_INSTITUTION_KEY_COLUMN,
    N_AUTHOR_AWAY_YEARS_ABROAD,
    N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
    N_AWAY_PUBLICATIONS,
    N_AWAY_YEARS,
    N_AWAY_YEARS_ABROAD,
    N_AWAY_YEARS_ABROAD_PERIOD,
    N_AWAY_YEARS_DOMESTIC,
    N_AWAY_YEARS_DOMESTIC_PERIOD,
    N_COAFFILIATION_PUBLICATIONS,
    N_COAFFILIATIONS,
    N_UNIQUE_AFFILIATIONS,
    RESOLVED_AFFILIATION_ISO3,
    SHORT_PUBLICATION_MOBILITY,
    UNIQUE_AFFILIATIONS,
)
from acib.name_disambiguation.constants import (
    ARTICLE_AFFILIATION_COUNTRY as ARTICLE_AFFILIATION_COUNTRY_COLUMN,
)

_COUNTRY_SET_COLUMN = "country_set"
_AUTHOR_COUNTRY_SET_COLUMN = "_author_country_set"
_HAS_HOME_COLUMN = "has_home"
_INSTITUTION_SET_COLUMN = "inst_set"
_IS_AUTHOR_ABROAD_AWAY_COLUMN = "_is_author_abroad_away"
_IS_AUTHOR_DOMESTIC_AWAY_COLUMN = "_is_author_domestic_away"
_IS_ABROAD_AWAY_COLUMN = "is_abroad_away"
_IS_AWAY_COLUMN = "is_away"
_IS_COAFFILIATED_COLUMN = "is_coaffiliated"
_MOBILITY_COUNTRY_SET_COLUMN = "_mobility_country_set"
_N_AFFILIATIONS_ON_PAPER_COLUMN = "n_affiliations_on_paper"
_YEAR_COLUMN = "year"


def detect_publication_mobility_spell(
    prepared_group: pd.DataFrame,
    home_inst_set: Any = None,
    *,
    eid_column: str = EID_COLUMN,
    inst_column: str = MOBILITY_INSTITUTION_KEY_COLUMN,
    date_column: str = ARTICLE_COVER_DATE_COLUMN,
    long_stay_threshold_years: int = 2,
) -> dict[Any, Any]:
    """
    Detect publication-affiliation mobility for one researcher.

    General outputs:
    - unique affiliations observed in the publication history
    - number of unique affiliations
    - number of author-specific co-affiliated publications
    - number of author-specific co-affiliation instances

    ``prepared_group`` must contain only rows for the focal author. Affiliation
    sets are collapsed at the harmonized parent-organization level before
    co-affiliations are counted.

    If home_inst_set is provided:
    - strict mobility is counted only when the home institution is absent
      from a publication.
    - co-affiliations like {A, B} do not count as away if A is home.
    - domestic away years are away years without a non-Austrian country.
    - author-affiliation measures use each focal author's joined affiliation
      country metadata, separately from publication-level country evidence.
    - short mobility: max away spell <= threshold years.
    - long mobility:  max away spell > threshold years.
    """

    empty_result = {
        HAS_PUBLICATION_MOBILITY: False,
        SHORT_PUBLICATION_MOBILITY: False,
        LONG_PUBLICATION_MOBILITY: False,
        MAX_AWAY_SPELL_YEARS: 0,
        N_AWAY_PUBLICATIONS: 0,
        N_AWAY_YEARS: 0,
        N_AWAY_YEARS_DOMESTIC: 0,
        N_AWAY_YEARS_ABROAD: 0,
        N_AWAY_YEARS_ABROAD_PERIOD: 0,
        N_AWAY_YEARS_DOMESTIC_PERIOD: 0,
        N_AUTHOR_AWAY_YEARS_ABROAD: 0,
        N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD: 0,
        N_AUTHOR_AWAY_YEARS_DOMESTIC: 0,
        N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD: 0,
        HAS_ANY_COAFFILIATION: False,
        N_COAFFILIATION_PUBLICATIONS: 0,
        N_COAFFILIATIONS: 0,
        COAFFILIATION_PUBLICATION_SHARE: pd.NA,
        N_UNIQUE_AFFILIATIONS: 0,
        UNIQUE_AFFILIATIONS: [],
    }

    required_columns = [eid_column, inst_column, date_column]
    missing_columns = [col for col in required_columns if col not in prepared_group.columns]
    if missing_columns:
        raise KeyError(f"Missing required columns: {missing_columns}")

    tmp = prepared_group.dropna(subset=required_columns).copy()
    if tmp.empty:
        return empty_result.copy()

    tmp[date_column] = pd.to_datetime(tmp[date_column], errors="coerce")
    tmp = tmp.dropna(subset=[date_column])
    if tmp.empty:
        return empty_result.copy()

    tmp[_AUTHOR_COUNTRY_SET_COLUMN] = _author_country_sets(tmp)
    country_column = publication_country_column(tmp)
    tmp[_MOBILITY_COUNTRY_SET_COLUMN] = (
        tmp[country_column].map(normalized_country_set)
        if country_column == ARTICLE_AFFILIATION_COUNTRY_COLUMN
        else tmp[_AUTHOR_COUNTRY_SET_COLUMN]
    )

    paper_sets = (
        tmp.groupby(eid_column)
        .agg(
            **{
                ARTICLE_COVER_DATE_COLUMN: (date_column, "min"),
                _INSTITUTION_SET_COLUMN: (
                    inst_column,
                    lambda values: set(values.dropna()),
                ),
                _COUNTRY_SET_COLUMN: (_MOBILITY_COUNTRY_SET_COLUMN, union_sets),
                _AUTHOR_COUNTRY_SET_COLUMN: (_AUTHOR_COUNTRY_SET_COLUMN, union_sets),
            }
        )
        .sort_values(ARTICLE_COVER_DATE_COLUMN)
        .reset_index()
    )

    if paper_sets.empty:
        return empty_result.copy()

    paper_sets[_YEAR_COLUMN] = paper_sets[ARTICLE_COVER_DATE_COLUMN].dt.year

    unique_affiliations = sorted(
        {aff for inst_set in paper_sets[_INSTITUTION_SET_COLUMN] for aff in inst_set}
    )

    n_unique_affiliations = len(unique_affiliations)

    paper_sets[_N_AFFILIATIONS_ON_PAPER_COLUMN] = paper_sets[_INSTITUTION_SET_COLUMN].apply(len)

    paper_sets[_IS_COAFFILIATED_COLUMN] = paper_sets[_N_AFFILIATIONS_ON_PAPER_COLUMN] > 1

    n_coaffiliation_publications = int(paper_sets[_IS_COAFFILIATED_COLUMN].sum())

    n_coaffiliations = int(
        paper_sets.loc[paper_sets[_IS_COAFFILIATED_COLUMN], _N_AFFILIATIONS_ON_PAPER_COLUMN]
        .sub(1)
        .sum()
    )
    n_publications_with_known_affiliations = len(paper_sets)

    base_result = {
        **empty_result,
        HAS_ANY_COAFFILIATION: n_coaffiliation_publications > 0,
        N_COAFFILIATION_PUBLICATIONS: n_coaffiliation_publications,
        N_COAFFILIATIONS: n_coaffiliations,
        COAFFILIATION_PUBLICATION_SHARE: safe_ratio(
            n_coaffiliation_publications,
            n_publications_with_known_affiliations,
        ),
        N_UNIQUE_AFFILIATIONS: n_unique_affiliations,
        UNIQUE_AFFILIATIONS: unique_affiliations,
    }

    if not home_inst_set:
        return base_result

    home_inst_set = set(home_inst_set)

    paper_sets[_HAS_HOME_COLUMN] = paper_sets[_INSTITUTION_SET_COLUMN].apply(
        lambda s: bool(set(s) & home_inst_set)
    )

    paper_sets[_IS_AWAY_COLUMN] = ~paper_sets[_HAS_HOME_COLUMN]

    n_away_publications = int(paper_sets[_IS_AWAY_COLUMN].sum())

    away_years = sorted(paper_sets.loc[paper_sets[_IS_AWAY_COLUMN], _YEAR_COLUMN].dropna().unique())

    n_away_years = len(away_years)
    paper_sets[_IS_ABROAD_AWAY_COLUMN] = paper_sets[_IS_AWAY_COLUMN] & paper_sets[
        _COUNTRY_SET_COLUMN
    ].map(has_non_austrian_country)
    away_abroad_years = sorted(
        paper_sets.loc[paper_sets[_IS_ABROAD_AWAY_COLUMN], _YEAR_COLUMN].dropna().unique()
    )
    n_away_years_abroad = len(away_abroad_years)
    n_away_years_domestic = len(set(away_years) - set(away_abroad_years))
    domestic_away_years = sorted(set(away_years) - set(away_abroad_years))
    contradictory_years = set(
        paper_sets.loc[
            paper_sets[_HAS_HOME_COLUMN]
            | (paper_sets[_IS_AWAY_COLUMN] & ~paper_sets[_IS_ABROAD_AWAY_COLUMN]),
            _YEAR_COLUMN,
        ].dropna()
    )
    n_away_years_abroad_period = _inferred_period_year_count(
        observed_years=away_abroad_years,
        contradictory_years=contradictory_years,
    )
    contradictory_domestic_years = set(
        paper_sets.loc[
            paper_sets[_HAS_HOME_COLUMN] | paper_sets[_IS_ABROAD_AWAY_COLUMN],
            _YEAR_COLUMN,
        ].dropna()
    )
    n_away_years_domestic_period = _inferred_period_year_count(
        observed_years=domestic_away_years,
        contradictory_years=contradictory_domestic_years,
    )

    paper_sets[_IS_AUTHOR_ABROAD_AWAY_COLUMN] = paper_sets[_IS_AWAY_COLUMN] & paper_sets[
        _AUTHOR_COUNTRY_SET_COLUMN
    ].map(has_non_austrian_country)
    paper_sets[_IS_AUTHOR_DOMESTIC_AWAY_COLUMN] = (
        paper_sets[_IS_AWAY_COLUMN]
        & paper_sets[_AUTHOR_COUNTRY_SET_COLUMN].map(has_austrian_country)
        & ~paper_sets[_IS_AUTHOR_ABROAD_AWAY_COLUMN]
    )
    author_abroad_years = sorted(
        paper_sets.loc[paper_sets[_IS_AUTHOR_ABROAD_AWAY_COLUMN], _YEAR_COLUMN].dropna().unique()
    )
    author_domestic_years = sorted(
        paper_sets.loc[paper_sets[_IS_AUTHOR_DOMESTIC_AWAY_COLUMN], _YEAR_COLUMN].dropna().unique()
    )
    author_abroad_contradictory_years = set(
        paper_sets.loc[
            paper_sets[_HAS_HOME_COLUMN] | paper_sets[_IS_AUTHOR_DOMESTIC_AWAY_COLUMN],
            _YEAR_COLUMN,
        ].dropna()
    )
    author_domestic_contradictory_years = set(
        paper_sets.loc[
            paper_sets[_HAS_HOME_COLUMN] | paper_sets[_IS_AUTHOR_ABROAD_AWAY_COLUMN],
            _YEAR_COLUMN,
        ].dropna()
    )
    n_author_away_years_abroad = len(author_abroad_years)
    n_author_away_years_domestic = len(author_domestic_years)
    n_author_away_years_abroad_period = _inferred_period_year_count(
        observed_years=author_abroad_years,
        contradictory_years=author_abroad_contradictory_years,
    )
    n_author_away_years_domestic_period = _inferred_period_year_count(
        observed_years=author_domestic_years,
        contradictory_years=author_domestic_contradictory_years,
    )

    result = {
        **base_result,
        N_AWAY_PUBLICATIONS: n_away_publications,
        N_AWAY_YEARS: n_away_years,
        N_AWAY_YEARS_DOMESTIC: n_away_years_domestic,
        N_AWAY_YEARS_ABROAD: n_away_years_abroad,
        N_AWAY_YEARS_ABROAD_PERIOD: n_away_years_abroad_period,
        N_AWAY_YEARS_DOMESTIC_PERIOD: n_away_years_domestic_period,
        N_AUTHOR_AWAY_YEARS_ABROAD: n_author_away_years_abroad,
        N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD: n_author_away_years_abroad_period,
        N_AUTHOR_AWAY_YEARS_DOMESTIC: n_author_away_years_domestic,
        N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD: n_author_away_years_domestic_period,
    }

    if n_away_publications == 0:
        return result

    max_spell = 1
    current_spell = 1

    for previous_year, current_year in pairwise(away_years):
        if current_year == previous_year + 1:
            current_spell += 1
        else:
            max_spell = max(max_spell, current_spell)
            current_spell = 1

    max_spell = max(max_spell, current_spell)

    result.update(
        {
            HAS_PUBLICATION_MOBILITY: True,
            SHORT_PUBLICATION_MOBILITY: max_spell <= long_stay_threshold_years,
            LONG_PUBLICATION_MOBILITY: max_spell > long_stay_threshold_years,
            MAX_AWAY_SPELL_YEARS: int(max_spell),
        }
    )

    return result


def _inferred_period_year_count(
    *,
    observed_years: list[int],
    contradictory_years: set[int],
) -> int:
    """Count observed mobility years and compatible interpolated years.

    Years without publications are inferred only between consecutive observed
    years of the same mobility type. Contradictory affiliation evidence in the
    candidate interval, including an endpoint year, interrupts interpolation.

    :param observed_years: Distinct years observed for the mobility type.
    :param contradictory_years: Years with evidence incompatible with that type.
    :return: Number of distinct years in inferred mobility periods.
    """
    ordered_observed_years = sorted(set(observed_years))
    period_years = set(ordered_observed_years)
    for previous_year, current_year in pairwise(ordered_observed_years):
        candidate_period = set(range(previous_year, current_year + 1))
        if not candidate_period.intersection(contradictory_years):
            period_years.update(range(previous_year, current_year + 1))
    return len(period_years)


def publication_country_column(frame: pd.DataFrame) -> str | None:
    """Choose the available publication-level country field for mobility analysis.

    :param frame: Publication-affiliation rows.
    :return: Preferred country column, or ``None`` when absent.
    """
    if ARTICLE_AFFILIATION_COUNTRY_COLUMN in frame.columns:
        return ARTICLE_AFFILIATION_COUNTRY_COLUMN
    if COUNTRY_COLUMN in frame.columns:
        return COUNTRY_COLUMN
    return None


def safe_ratio(numerator: int, denominator: int) -> Any:
    """Divide values, returning pandas' missing marker for a zero denominator.

    :param numerator: Value to divide.
    :param denominator: Divisor.
    :return: Ratio or ``pd.NA``.
    """
    if denominator == 0:
        return pd.NA
    return numerator / denominator


def normalized_country_set(value: Any) -> set[str]:
    """Normalize one or more publication-wide country values to current ISO-3 codes.

    :param value: Scalar or collection of country names.
    :return: Recognized ISO-3 codes; unknown values provide no evidence.
    """
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = str(value).split(";")

    countries = set()
    for country in values:
        if country is None or pd.isna(country):
            continue
        if normalized := normalize_iso_country(str(country)):
            countries.add(normalized)
    return countries


def _author_country_sets(frame: pd.DataFrame) -> pd.Series:
    """Use focal affiliation metadata, never the publication-wide country field.

    :param frame: Prepared focal rows, possibly without cached affiliation metadata.
    :return: At most one resolved country per row.
    """
    if RESOLVED_AFFILIATION_ISO3 in frame:
        return frame[RESOLVED_AFFILIATION_ISO3].map(normalized_country_set)
    location = frame.reindex(columns=[CITY, COUNTRY_COLUMN, AFFILIATION_COUNTRY_CODE])
    codes = (
        resolve_country(*(str(value) if pd.notna(value) else None for value in row)).iso3
        for row in location.itertuples(index=False, name=None)
    )
    return pd.Series(({iso3} if iso3 else set() for iso3 in codes), index=frame.index)


def union_sets(values: pd.Series) -> set[Any]:
    """Combine set-valued entries from a series.

    :param values: Series containing iterable set values.
    :return: Union of all values.
    """
    result: set[Any] = set()
    for value in values:
        result |= set(value)
    return result


def has_non_austrian_country(countries: set[str]) -> bool:
    """Check whether a country set includes a country other than Austria.

    :param countries: Validated ISO-3 country codes.
    :return: Whether any country is not Austria.
    """
    return any(country != AUSTRIA_ISO3 for country in countries)


def has_austrian_country(countries: set[str]) -> bool:
    """Check whether a country set includes Austria.

    :param countries: Validated ISO-3 country codes.
    :return: Whether Austria is present.
    """
    return AUSTRIA_ISO3 in countries
