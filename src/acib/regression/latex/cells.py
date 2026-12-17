# Copyright © 2026 TU Wien

"""Shared LaTeX cells and fitted coefficient views."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from acib.common.significance import format_latex_p_value
from acib.constants import (
    HAZEN_PERCENTILE,
    PP_TOP_1,
    PP_TOP_5,
    PP_TOP_10,
)
from acib.regression.constants import OUTCOME_DISPLAY_LABELS
from acib.regression.data import required_columns_from_formula
from acib.regression.models.fitted import FittedRegressionModel
from acib.regression.transformations import (
    log10_label,
    transform_formula,
)

RESEARCH_PERFORMANCE_OUTCOMES: tuple[str, ...] = (
    HAZEN_PERCENTILE,
    PP_TOP_10,
    PP_TOP_5,
    PP_TOP_1,
)


PERCENTAGE_POINT_OUTCOMES: set[str] = {PP_TOP_10, PP_TOP_5, PP_TOP_1}


TITLE_REFERENCE = "Full Prof."


TITLE_ORDER: tuple[str, ...] = (
    "Ao. Prof.",
    "Ass. Prof.",
    "FH-Ass. Prof.",
    "FH-Prof.",
)


LATEX_ROW_END = r"\\"


_MISSING_NUMERIC_CELL = "{--}"


_ESTIMATOR_DISPLAY_NAMES = {
    "frac": "Fractional logit",
    "huber": "Huber",
    "nb": "NB",
    "ols": "OLS",
    "olshc3": "OLS",
    "ppml": "PPML",
    "pr": "Poisson",
    "zinb": "ZINB",
}


def outcome_label(outcome: str, aliases: Mapping[str, str] | None = None) -> str:
    if aliases is not None and outcome in aliases:
        return aliases[outcome]
    return OUTCOME_DISPLAY_LABELS.get(outcome, latex_escape(outcome))


@dataclass(frozen=True, slots=True)
class LatexCoefficient:
    estimate: float
    std_error: float
    p_value: float
    digits: int = 2


@dataclass(frozen=True, slots=True)
class LatexModelColumn:
    dependent_variable: str
    model: FittedRegressionModel

    @property
    def scale(self) -> float:
        if self.transformed_outcome_label is not None:
            return 1.0
        return 100.0 if self.dependent_variable in PERCENTAGE_POINT_OUTCOMES else 1.0

    @property
    def digits(self) -> int:
        """Use additional decimal places for effects on the log10 outcome scale."""
        return 4 if self.transformed_outcome_label else 2

    @property
    def transformed_outcome_label(self) -> str | None:
        """Return the response label only when the fitted response uses log10."""
        return log10_label(self.model.response_column)

    def predictor_label(self, term: str, original_label: str) -> str:
        """Label the predictor on the scale actually used by this model.

        :param term: Predictor term in the original specification.
        :param original_label: Label to retain when there is no log10 transformation.
        :return: Label for the fitted predictor.
        """
        fitted_term = transform_formula(term, self.model.transformations)
        if label := log10_label(fitted_term):
            return label
        if fitted_term != term:
            labels = [
                log10_label(token) or latex_escape(token.replace("_", " "))
                for token in required_columns_from_formula(fitted_term)
            ]
            return r" $\times$ ".join(labels)
        return original_label

    def term(self, term_name: str) -> LatexCoefficient | None:
        term_name = transform_formula(term_name, self.model.transformations)
        if self.model.model_type in {"frac", "ppml", "nb"}:
            row = self.model.reportable_effect(term_name)
            if row is None:
                return None
            return LatexCoefficient(
                estimate=float(row["estimate"]),
                std_error=float(row["std_error"]),
                p_value=float(row["p_value"]),
                digits=self.digits,
            )
        fit = self.model.fit
        if term_name not in fit.params.index:
            return None
        return LatexCoefficient(
            estimate=float(fit.params[term_name]) * self.scale,
            std_error=float(fit.bse[term_name]) * self.scale,
            p_value=float(fit.pvalues[term_name]),
            digits=self.digits,
        )

    def title_contrast(
        self, title: str, *, reference: str = TITLE_REFERENCE
    ) -> LatexCoefficient | None:
        if title == reference:
            return None
        categories = title_categories(self.model.model_data)
        if title not in categories or reference not in categories:
            return None
        if self.model.model_type in {"frac", "ppml", "nb"}:
            row = self.model.categorical_contrast(
                variable="title", level=title, reference=reference
            )
            if row is None:
                return None
            return LatexCoefficient(
                estimate=float(row["estimate"]),
                std_error=float(row["std_error"]),
                p_value=float(row["p_value"]),
                digits=self.digits,
            )
        weights = title_contrast_weights(self.model.fit, title=title, reference=reference)
        if not np.any(weights):
            return LatexCoefficient(estimate=0.0, std_error=0.0, p_value=1.0, digits=self.digits)
        test = self.model.fit.t_test(weights)
        return LatexCoefficient(
            estimate=float(np.ravel(test.effect)[0]) * self.scale,
            std_error=float(np.ravel(test.sd)[0]) * self.scale,
            p_value=float(np.ravel(test.pvalue)[0]),
            digits=self.digits,
        )


def join_labels(labels: tuple[str, ...]) -> str:
    if len(labels) < 2:
        return labels[0] if labels else ""
    if len(labels) == 2:
        return " and ".join(labels)
    return f"{', '.join(labels[:-1])}, and {labels[-1]}"


def latex_sample_size_caption(sample_sizes: tuple[int, ...] | None) -> str:
    """Format sample size information for a table caption.

    :param sample_sizes: Sample size for each outcome or model column.
    :return: LaTeX caption suffix, empty when no sizes are available.
    """
    if not sample_sizes:
        return ""
    unique_sizes = sorted(set(sample_sizes))
    if len(unique_sizes) == 1:
        return rf" (\(n={latex_integer(unique_sizes[0])}\))"
    low, high = unique_sizes[0], unique_sizes[-1]
    return rf" (\(n={latex_integer(low)}\)–\(n={latex_integer(high)}\))"


def latex_integer(value: int) -> str:
    """Format an integer with LaTeX-safe thousands separators."""
    return f"{value:,}".replace(",", "{,}")


def latex_row(cells: list[str]) -> str:
    return "\n".join([cells[0], *[f"& {cell}" for cell in cells[1:]]]) + f" {LATEX_ROW_END}"


def format_coefficient_cells(coefficient: LatexCoefficient | None) -> list[str]:
    if coefficient is None:
        return [_MISSING_NUMERIC_CELL] * 3
    return [
        _format_numeric_cell(coefficient.estimate, coefficient.digits),
        _format_numeric_cell(coefficient.std_error, coefficient.digits),
        format_p_value_cell(coefficient.p_value),
    ]


def _format_numeric_cell(value: float, digits: int) -> str:
    return f"{value:.{digits}f}" if np.isfinite(value) else _MISSING_NUMERIC_CELL


def format_p_value_cell(value: float | None) -> str:
    """Render a regression table's p-value and its unrounded significance symbol.

    :param value: Original p-value, or missing.
    :return: Formatted LaTeX table cell.
    """
    return format_latex_p_value(value, missing=_MISSING_NUMERIC_CELL)


def title_rows_for_columns(columns: list[LatexModelColumn]) -> list[str]:
    available = set().union(*(set(title_categories(column.model.model_data)) for column in columns))
    return [title for title in TITLE_ORDER if title in available]


def title_categories(data: pd.DataFrame) -> tuple[str, ...]:
    if "title" not in data:
        return ()
    series = data["title"]
    if hasattr(series.dtype, "categories"):
        return tuple(str(category) for category in series.cat.categories)
    return tuple(str(value) for value in sorted(series.dropna().unique()))


def title_contrast_weights(fit: Any, *, title: str, reference: str) -> np.ndarray:
    params = list(fit.params.index)
    weights = np.zeros(len(params), dtype=float)
    add_title_weight(weights=weights, params=params, title=title, weight=1.0)
    add_title_weight(weights=weights, params=params, title=reference, weight=-1.0)
    return weights


def add_title_weight(
    *,
    weights: np.ndarray,
    params: list[str],
    title: str,
    weight: float,
) -> None:
    term = f"C(title)[T.{title}]"
    if term in params:
        weights[params.index(term)] += weight


def latex_title_label(title: str) -> str:
    return title.replace(". ", r".\ ")


def latex_escape(value: str) -> str:
    return value.replace("_", r"\_")


def model_comparison_row(cells: list[str], *, row_spacing: str = "") -> str:
    return " & ".join(cells) + f" {LATEX_ROW_END}{row_spacing}"
