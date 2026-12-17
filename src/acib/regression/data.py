# Copyright © 2026 TU Wien

"""Prepare regression data and calculate dependent-variable descriptives."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from acib.constants import ACADEMIC_AGE, IS_INBRED, PRIMARY_FIELD, TITLE
from acib.mobility.constants import (
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_AUTHOR_AWAY_YEARS_ABROAD,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    PUBLICATION_HISTORY_YEARS,
)
from acib.regression.constants import (
    DOMESTIC_MOBILITY_PER_INCLUSIVE_YEAR,
    DOMESTIC_MOBILITY_SHARE,
    INTERNATIONAL_MOBILITY_PER_INCLUSIVE_YEAR,
    INTERNATIONAL_MOBILITY_SHARE,
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    LOG1P_N_COAUTHORS_50,
    N_COAUTHORS_50,
)
from acib.regression.transformations import (
    add_transformed_columns,
    validate_transformations,
)

_MOBILITY_RATIO_NUMERATORS = {
    DOMESTIC_MOBILITY_PER_INCLUSIVE_YEAR: N_AUTHOR_AWAY_YEARS_DOMESTIC,
    INTERNATIONAL_MOBILITY_PER_INCLUSIVE_YEAR: N_AUTHOR_AWAY_YEARS_ABROAD,
}
_MOBILITY_SHARE_NUMERATORS = {
    DOMESTIC_MOBILITY_SHARE: N_AUTHOR_AWAY_YEARS_DOMESTIC,
    INTERNATIONAL_MOBILITY_SHARE: N_AUTHOR_AWAY_YEARS_ABROAD,
}
_DERIVED_MOBILITY_TERMS = _MOBILITY_RATIO_NUMERATORS.keys() | _MOBILITY_SHARE_NUMERATORS.keys()


def log1p_median_coauthors(values: pd.Series) -> pd.Series:
    """Transform observed median coauthor counts without changing the source values.

    :param values: Professor-level median coauthor counts.
    :return: Natural logarithms of one plus each count, missing for invalid counts.
    """
    counts = pd.to_numeric(values, errors="coerce")
    return np.log1p(counts.where(counts.ge(0) & np.isfinite(counts)))


def prepare_regression_data(
    data: pd.DataFrame,
    *,
    exclude_titles: tuple[str, ...] = (),
    transformations: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Normalize regression input columns before formula fitting.

    :param data: Raw regression input data.
    :param exclude_titles: Title classes removed from the regression sample.
    :param transformations: Optional transformations keyed by original input column.
    :return: Data prepared for statsmodels formula fitting.
    """
    result = data.copy()
    if transformations:
        validate_transformations(transformations)
        add_transformed_columns(result, transformations)
    numeric_columns = result.select_dtypes(include=[np.number]).columns
    result.loc[:, numeric_columns] = result.loc[:, numeric_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    if MEDIAN_COAUTHORS_PER_PUBLICATION in result and MEDIAN_COAUTHORS_PER_PUBLICATION not in (
        transformations or {}
    ):
        result[LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION] = log1p_median_coauthors(
            result[MEDIAN_COAUTHORS_PER_PUBLICATION]
        )
    if N_COAUTHORS_50 in result and N_COAUTHORS_50 not in (transformations or {}):
        result[LOG1P_N_COAUTHORS_50] = np.log1p(
            pd.to_numeric(result[N_COAUTHORS_50], errors="coerce")
        )
    if exclude_titles and TITLE in result:
        result = result[~result[TITLE].isin(exclude_titles)].copy()
    for column in (TITLE, PRIMARY_FIELD):
        if column in result:
            result[column] = result[column].fillna("").astype("category")
    if IS_INBRED in result:
        result[IS_INBRED] = result[IS_INBRED].astype("category")
    return result


def model_frame(data: pd.DataFrame, *, formula: str, drop_missing: bool) -> pd.DataFrame:
    """Select and validate the columns needed for one model formula.

    :param data: Prepared regression input data.
    :param formula: Statsmodels formula used to identify required columns.
    :param drop_missing: Whether to drop rows with missing formula-column values.
    :return: Model-specific data frame containing only formula columns.
    :raises KeyError: If a formula column or required ratio input is missing.
    :raises ValueError: If a ratio input contains invalid observed values.
    """
    columns = required_columns_from_formula(formula)
    source_columns = [column for column in columns if column not in _DERIVED_MOBILITY_TERMS]
    missing = [column for column in source_columns if column not in data]
    if missing:
        raise KeyError(f"Missing regression input column(s) for formula {formula!r}: {missing}")
    frame = data.loc[:, source_columns].copy()
    if len(source_columns) != len(columns):
        for numerators, age_column in (
            (_MOBILITY_RATIO_NUMERATORS, ACADEMIC_AGE),
            (_MOBILITY_SHARE_NUMERATORS, PUBLICATION_HISTORY_YEARS),
        ):
            terms = [term for term in columns if term in numerators]
            if not terms:
                continue
            span = _mobility_ratio_input(data, age_column) + 1
            for term in terms:
                values = _mobility_ratio_input(data, numerators[term]) / span
                if term in _MOBILITY_SHARE_NUMERATORS and values.gt(1).any():
                    raise ValueError(f"{term!r} exceeds the inclusive mobility publication span.")
                frame[term] = values
        frame = frame.loc[:, columns]
    return frame.dropna() if drop_missing else frame


def add_zinb_inflation_columns(
    frame: pd.DataFrame, *, data: pd.DataFrame, inflation_formula: str, drop_missing: bool
) -> pd.DataFrame:
    """Complete an existing count-model frame with aligned ZINB predictors.

    :param frame: Model data to extend, retaining its row and column order.
    :param data: Prepared source data with the inflation predictors.
    :param inflation_formula: Already transformed inflation formula.
    :param drop_missing: Whether to discard incomplete rows after extending the frame.
    :return: Extended frame, filtered if requested.
    :raises KeyError: If the prepared data lacks a required inflation column.
    """
    columns = required_columns_from_formula(inflation_formula)
    missing = sorted(column for column in columns if column not in data)
    if missing:
        raise KeyError(
            f"Missing regression input column(s) for ZINB inflation formula {inflation_formula!r}: "
            f"{missing}"
        )
    for column in columns:
        if column not in frame:
            frame[column] = data.loc[frame.index, column]
    return frame.dropna() if drop_missing else frame


def _mobility_ratio_input(data: pd.DataFrame, column: str) -> pd.Series:
    """Validate an original count or duration without truncating ratios above one."""
    raw = data[column]
    values = pd.to_numeric(raw, errors="coerce").astype(float)
    invalid = raw.notna() & (~np.isfinite(values) | values.lt(0))
    if invalid.any():
        raise ValueError(f"Mobility ratios require nonnegative finite {column!r} values.")
    return values


def required_columns_from_formula(formula: str) -> list[str]:
    """Extract source data-frame column names from a statsmodels formula.

    :param formula: Statsmodels formula string.
    :return: Sorted source data-frame column names required by the formula.
    """
    tokens = set()
    clean = formula.replace("C(", "(").replace("I(", "(")
    for token in (
        clean.replace("~", "+")
        .replace("**", "+")
        .replace("*", "+")
        .replace(":", "+")
        .replace("(", "+")
        .replace(")", "+")
        .split("+")
    ):
        token = token.strip()
        if token and not token.replace(".", "", 1).isdigit():
            tokens.add(token)
    return sorted(tokens)


def dependent_variable_descriptives(
    data: pd.DataFrame,
    dependent_variables: tuple[str, ...],
) -> pd.DataFrame:
    """Build mean, median, and standard-deviation rows for outcomes.

    :param data: Prepared regression data.
    :param dependent_variables: Dependent variables to summarize.
    :return: Descriptive-statistics table.
    """
    rows = []
    for dependent_variable in dependent_variables:
        series = pd.to_numeric(data[dependent_variable], errors="coerce")
        rows.append(
            {
                "dependent_variable": dependent_variable,
                "mean": series.mean(),
                "median": series.median(),
                "std": series.std(ddof=1),
                "n": int(series.notna().sum()),
            }
        )
    return pd.DataFrame(rows)
