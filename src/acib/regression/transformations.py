# Copyright © 2026 TU Wien

"""Resolve configured regression transformations from original input columns."""

from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np
import pandas as pd

from acib.constants import PP_TOP_1, PP_TOP_5, PP_TOP_10
from acib.mobility.constants import (
    COAFFILIATION_PUBLICATION_SHARE,
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_AUTHOR_AWAY_YEARS_ABROAD,
    N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
    N_AWAY_YEARS_ABROAD,
    N_AWAY_YEARS_ABROAD_PERIOD,
    N_AWAY_YEARS_DOMESTIC,
    N_AWAY_YEARS_DOMESTIC_PERIOD,
)
from acib.regression.constants import (
    ABSOLUTE_P_TOP_1,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_10,
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    LOG1P_N_COAUTHORS_50,
    N_COAUTHORS_50,
    OUTCOME_DISPLAY_LABELS,
)
from acib.regression.presentation import (
    COAFFILIATION_SHARE_LABEL,
    COAUTHOR_CORE_LABEL,
    DOMESTIC_MOBILITY_LABEL,
    INTERNATIONAL_MOBILITY_LABEL,
    MEDIAN_COAUTHORS_LABEL,
)

_LOG10_PREFIX = "log10_1p_"
_SOURCE_ALIASES = {
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION: MEDIAN_COAUTHORS_PER_PUBLICATION,
    LOG1P_N_COAUTHORS_50: N_COAUTHORS_50,
}
_LABELS = {
    **{
        outcome: OUTCOME_DISPLAY_LABELS[outcome]
        for outcome in (
            PP_TOP_10,
            PP_TOP_5,
            PP_TOP_1,
            ABSOLUTE_P_TOP_10,
            ABSOLUTE_P_TOP_5,
            ABSOLUTE_P_TOP_1,
        )
    },
    COAFFILIATION_PUBLICATION_SHARE: COAFFILIATION_SHARE_LABEL,
    MEDIAN_COAUTHORS_PER_PUBLICATION: MEDIAN_COAUTHORS_LABEL,
    N_COAUTHORS_50: COAUTHOR_CORE_LABEL.replace("$", ""),
    N_AWAY_YEARS_DOMESTIC: DOMESTIC_MOBILITY_LABEL,
    N_AWAY_YEARS_ABROAD: INTERNATIONAL_MOBILITY_LABEL,
    N_AWAY_YEARS_DOMESTIC_PERIOD: DOMESTIC_MOBILITY_LABEL,
    N_AWAY_YEARS_ABROAD_PERIOD: INTERNATIONAL_MOBILITY_LABEL,
    N_AUTHOR_AWAY_YEARS_DOMESTIC: DOMESTIC_MOBILITY_LABEL,
    N_AUTHOR_AWAY_YEARS_ABROAD: INTERNATIONAL_MOBILITY_LABEL,
    N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD: DOMESTIC_MOBILITY_LABEL,
    N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD: INTERNATIONAL_MOBILITY_LABEL,
}
_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
LOG10_NOTE = (
    r"Variables marked $\log_{10}[1+x]$ use the base-10 logarithm of one plus "
    r"their original values, without rescaling. "
)


def validate_transformations(transformations: Mapping[str, str]) -> None:
    """Reject unsupported source columns or transformations.

    :param transformations: Configured transformation by original column.
    :raises ValueError: If a column or transformation name is unsupported.
    """
    for column, method in transformations.items():
        if column not in _LABELS or method != "log10":
            raise ValueError(f"Unsupported regression transformation: {column!r} = {method!r}")


def transformed_column(column: str, transformations: Mapping[str, str]) -> str:
    """Resolve an original or legacy term to its configured analysis column.

    :param column: Formula identifier.
    :param transformations: Configured transformation by original column.
    :return: Transformed column name, or the unchanged identifier.
    """
    source = _SOURCE_ALIASES.get(column, column)
    return f"{_LOG10_PREFIX}{source}" if source in transformations else column


def transform_formula(formula: str, transformations: Mapping[str, str]) -> str:
    """Replace configured formula identifiers, including within interactions.

    :param formula: A regression formula or individual formula term.
    :param transformations: Configured transformation by original column.
    :return: Formula referencing the analysis columns.
    """
    if not transformations:
        return formula
    return _IDENTIFIER.sub(lambda match: transformed_column(match[0], transformations), formula)


def add_transformed_columns(data: pd.DataFrame, transformations: Mapping[str, str]) -> None:
    """Populate analysis columns from raw inputs, never from derived columns.

    :param data: Working data copy to augment in place.
    :param transformations: Configured transformation by original column.
    :raises ValueError: If a selected input contains a negative or invalid value.
    """
    for source in transformations:
        target = transformed_column(source, transformations)
        if source not in data:
            if target in data:
                del data[target]
            continue
        raw = data[source]
        values = pd.to_numeric(raw, errors="coerce").astype(float)
        invalid = raw.notna() & (values.isna() | ~np.isfinite(values) | values.lt(0))
        if invalid.any():
            raise ValueError(
                f"Cannot apply log10 to {source!r}: {invalid.sum()} negative or nonfinite/"
                "nonnumeric value(s)."
            )
        data[target] = np.log10(1 + values)


def log10_label(column: str, *, figure: bool = False) -> str | None:
    """Format the actual derived column for LaTeX or Matplotlib mathtext.

    :param column: Fitted formula identifier.
    :param figure: Use mathtext-compatible characters where necessary.
    :return: Label for a fitted base-10 column, otherwise no label.
    """
    if not column.startswith(_LOG10_PREFIX):
        return None
    label = _LABELS.get(column.removeprefix(_LOG10_PREFIX))
    if label is None:
        return None
    if figure:
        label = label.replace(r"\%", "%")
    return rf"$\log_{{10}}[1+\text{{{label}}}]$"
