# Copyright © 2026 TU Wien

"""Resolve configured regression transformations from original input columns."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass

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

_PP_OUTCOMES = (PP_TOP_10, PP_TOP_5, PP_TOP_1)
_SOURCE_ALIASES = {
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION: MEDIAN_COAUTHORS_PER_PUBLICATION,
    LOG1P_N_COAUTHORS_50: N_COAUTHORS_50,
}
_LABELS = {
    **{
        outcome: OUTCOME_DISPLAY_LABELS[outcome]
        for outcome in (
            *_PP_OUTCOMES,
            ABSOLUTE_P_TOP_10,
            ABSOLUTE_P_TOP_5,
            ABSOLUTE_P_TOP_1,
        )
    },
    COAFFILIATION_PUBLICATION_SHARE: COAFFILIATION_SHARE_LABEL,
    MEDIAN_COAUTHORS_PER_PUBLICATION: MEDIAN_COAUTHORS_LABEL,
    N_COAUTHORS_50: COAUTHOR_CORE_LABEL,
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
_LOG10_PERCENT_NOTE = (
    r"PP outcomes marked $\log_{10}[1+100x]$ use the original proportion $x$ "
    r"multiplied by 100 before adding one and taking the base-10 logarithm. "
)


@dataclass(frozen=True, slots=True)
class _Log10Transformation:
    """Keep the computation scale, derived name, and reporting semantics together."""

    prefix: str
    scale: int
    allowed_sources: Collection[str]
    note: str

    @property
    def multiplier(self) -> str:
        """Return the printed multiplier, omitting the identity multiplier."""
        return str(self.scale) if self.scale != 1 else ""


_LOG10_TRANSFORMATIONS = {
    "log10": _Log10Transformation("log10_1p_", 1, _LABELS, LOG10_NOTE),
    "log10_percent": _Log10Transformation("log10_1p_100x_", 100, _PP_OUTCOMES, _LOG10_PERCENT_NOTE),
}


def validate_transformations(transformations: Mapping[str, str]) -> None:
    """Reject unsupported source columns or transformations.

    :param transformations: Configured transformation by original column.
    :raises ValueError: If a column or transformation name is unsupported.
    """
    for column, method in transformations.items():
        transform = _LOG10_TRANSFORMATIONS.get(method) if isinstance(method, str) else None
        if transform is None or column not in transform.allowed_sources:
            raise ValueError(f"Unsupported regression transformation: {column!r} = {method!r}")


def transformed_column(column: str, transformations: Mapping[str, str]) -> str:
    """Resolve an original or legacy term to its configured analysis column.

    :param column: Formula identifier.
    :param transformations: Configured transformation by original column.
    :return: Transformed column name, or the unchanged identifier.
    """
    source = _SOURCE_ALIASES.get(column, column)
    method = transformations.get(source)
    if method is None:
        return column
    return f"{_LOG10_TRANSFORMATIONS[method].prefix}{source}"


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
    for source, method in transformations.items():
        transform = _LOG10_TRANSFORMATIONS[method]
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
        if method == "log10_percent" and values.gt(1).any():
            raise ValueError(
                f"log10_percent requires original PP proportions in [0, 1]: {source!r}"
            )
        data[target] = np.log10(1 + transform.scale * values)


def _resolve_log10_column(column: str) -> tuple[_Log10Transformation, str] | None:
    """Find the registered scale and raw variable represented by a fitted column."""
    for transform in _LOG10_TRANSFORMATIONS.values():
        if column.startswith(transform.prefix):
            source = column.removeprefix(transform.prefix)
            if source in transform.allowed_sources:
                return transform, source
    return None


def log10_description(column: str) -> str | None:
    """Describe the exact formula applied to an analysis column.

    :param column: Fitted formula identifier.
    :return: Machine-readable transformation description, if registered.
    """
    resolved = _resolve_log10_column(column)
    if resolved is None:
        return None
    transform, _ = resolved
    return f"log10(1 + {transform.multiplier}x)"


def log10_notes(columns: Collection[str]) -> str:
    """Explain only the log10 scales used in the fitted formulas.

    :param columns: Fitted formula identifiers represented in the report.
    :return: Publication-ready notes for the applicable transformations.
    """
    used = {resolved[0].prefix for column in columns if (resolved := _resolve_log10_column(column))}
    return "".join(t.note for t in _LOG10_TRANSFORMATIONS.values() if t.prefix in used)


def log10_label(column: str, *, figure: bool = False) -> str | None:
    """Format the actual derived column for LaTeX or Matplotlib mathtext.

    :param column: Fitted formula identifier.
    :param figure: Use mathtext-compatible characters where necessary.
    :return: Label for a fitted base-10 column, otherwise no label.
    """
    resolved = _resolve_log10_column(column)
    if resolved is None:
        return None
    transform, source = resolved
    label = _LABELS[source]
    if figure:
        label = label.replace("$", "").replace(r"\%", "%")
    return rf"$\log_{{10}}[1+{transform.multiplier}\text{{{label}}}]$"


def log10_heading_label(column: str) -> str | None:
    """Render a transformed outcome heading in LaTeX text mode.

    :param column: Fitted response identifier.
    :return: Text-mode label suitable for bold headings, or no label for an untransformed outcome.
    """
    resolved = _resolve_log10_column(column)
    if resolved is None:
        return None
    transform, source = resolved
    return rf"log\textsubscript{{10}}[1 + {transform.multiplier}{_LABELS[source]}]"
