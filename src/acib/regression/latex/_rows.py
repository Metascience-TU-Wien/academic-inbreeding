# Copyright © 2026 TU Wien

"""Shared regression row labels, coefficient selection, and fit summaries."""

from __future__ import annotations

import numpy as np

from acib.constants import (
    DOMAIN_SHARE_COLUMNS,
    N_PUBLIC,
)
from acib.mobility.constants import (
    COAFFILIATION_PUBLICATION_SHARE,
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_AUTHOR_AWAY_YEARS_ABROAD,
    N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
    N_AWAY_YEARS,
    N_AWAY_YEARS_ABROAD,
    N_AWAY_YEARS_ABROAD_PERIOD,
    N_AWAY_YEARS_DOMESTIC,
    N_AWAY_YEARS_DOMESTIC_PERIOD,
    PUBLICATION_HISTORY_YEARS,
)
from acib.regression.config import OLS_MODEL_TYPES
from acib.regression.constants import (
    ACADEMIC_AGE_MODEL_TERM,
    ACADEMIC_AGE_SQUARED_MODEL_TERM,
    ACADEMIC_TITLE_MODEL_TERM,
    COAUTHORS_50_REACHABLE,
    DOMESTIC_MOBILITY_PER_INCLUSIVE_YEAR,
    DOMESTIC_MOBILITY_SHARE,
    FIRST_YEAR,
    INBREEDING_COEFFICIENT_TERM,
    INBREEDING_MODEL_TERM,
    INTERNATIONAL_MOBILITY_PER_INCLUSIVE_YEAR,
    INTERNATIONAL_MOBILITY_SHARE,
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_COAUTHORS_50,
)
from acib.regression.fields import ASJC_DOMAIN_NAMES
from acib.regression.models.fit_quality import (
    DEVIANCE_PSEUDO_R_SQUARED,
    HUBER_PSEUDO_R_SQUARED,
    pseudo_r_squared,
    pseudo_r_squared_method,
)
from acib.regression.models.fitted import FittedRegressionModel
from acib.regression.presentation import (
    ACADEMIC_INBREEDING_LABEL,
    COAFFILIATION_SHARE_LABEL,
    COAUTHOR_CORE_LABEL,
    COAUTHOR_COVERAGE_LABEL,
    DOMESTIC_MOBILITY_LABEL,
    INTERNATIONAL_MOBILITY_LABEL,
    LOG1P_MEDIAN_COAUTHORS_LABEL,
    MEDIAN_COAUTHORS_LABEL,
)
from acib.regression.transformations import transform_formula

from .cells import (
    LATEX_ROW_END,
    LatexCoefficient,
    LatexModelColumn,
    format_coefficient_cells,
    latex_escape,
    latex_integer,
    latex_row,
    latex_title_label,
    model_comparison_row,
)

_LATEX_PSEUDO_R_SQUARED_TYPES = frozenset({"frac", "ppml", "huber"})


_LATEX_PSEUDO_R_SQUARED_LABELS = {
    DEVIANCE_PSEUDO_R_SQUARED: r"Deviance-based pseudo-$R^2$",
    HUBER_PSEUDO_R_SQUARED: r"Huber loss-based pseudo-$R^2$",
}


_BROAD_AGE_SQUARED = f"I({PUBLICATION_HISTORY_YEARS} ** 2)"


_AGE_TERMS = (
    ACADEMIC_AGE_MODEL_TERM,
    ACADEMIC_AGE_SQUARED_MODEL_TERM,
    PUBLICATION_HISTORY_YEARS,
    _BROAD_AGE_SQUARED,
)


_DISPLAYED_COEFFICIENT_TERMS: tuple[tuple[str, str, str], ...] = (
    (INBREEDING_MODEL_TERM, ACADEMIC_INBREEDING_LABEL, INBREEDING_COEFFICIENT_TERM),
    (ACADEMIC_AGE_MODEL_TERM, "Academic age", ACADEMIC_AGE_MODEL_TERM),
    (ACADEMIC_AGE_SQUARED_MODEL_TERM, r"Academic age$^2$", ACADEMIC_AGE_SQUARED_MODEL_TERM),
    (PUBLICATION_HISTORY_YEARS, "Academic age (mobility window)", PUBLICATION_HISTORY_YEARS),
    (_BROAD_AGE_SQUARED, r"Academic age (mobility window)$^2$", _BROAD_AGE_SQUARED),
    (N_AWAY_YEARS, "Total mobility", N_AWAY_YEARS),
    (N_AWAY_YEARS_DOMESTIC, DOMESTIC_MOBILITY_LABEL, N_AWAY_YEARS_DOMESTIC),
    (N_AWAY_YEARS_ABROAD, INTERNATIONAL_MOBILITY_LABEL, N_AWAY_YEARS_ABROAD),
    (N_AWAY_YEARS_DOMESTIC_PERIOD, DOMESTIC_MOBILITY_LABEL, N_AWAY_YEARS_DOMESTIC_PERIOD),
    (N_AWAY_YEARS_ABROAD_PERIOD, INTERNATIONAL_MOBILITY_LABEL, N_AWAY_YEARS_ABROAD_PERIOD),
    (N_AUTHOR_AWAY_YEARS_DOMESTIC, DOMESTIC_MOBILITY_LABEL, N_AUTHOR_AWAY_YEARS_DOMESTIC),
    (N_AUTHOR_AWAY_YEARS_ABROAD, INTERNATIONAL_MOBILITY_LABEL, N_AUTHOR_AWAY_YEARS_ABROAD),
    (
        DOMESTIC_MOBILITY_PER_INCLUSIVE_YEAR,
        f"{DOMESTIC_MOBILITY_LABEL} ratio",
        DOMESTIC_MOBILITY_PER_INCLUSIVE_YEAR,
    ),
    (
        INTERNATIONAL_MOBILITY_PER_INCLUSIVE_YEAR,
        f"{INTERNATIONAL_MOBILITY_LABEL} ratio",
        INTERNATIONAL_MOBILITY_PER_INCLUSIVE_YEAR,
    ),
    (DOMESTIC_MOBILITY_SHARE, f"{DOMESTIC_MOBILITY_LABEL} share", DOMESTIC_MOBILITY_SHARE),
    (
        INTERNATIONAL_MOBILITY_SHARE,
        f"{INTERNATIONAL_MOBILITY_LABEL} share",
        INTERNATIONAL_MOBILITY_SHARE,
    ),
    (
        N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
        f"{DOMESTIC_MOBILITY_LABEL} period",
        N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
    ),
    (
        N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
        f"{INTERNATIONAL_MOBILITY_LABEL} period",
        N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    ),
    (
        COAFFILIATION_PUBLICATION_SHARE,
        COAFFILIATION_SHARE_LABEL,
        COAFFILIATION_PUBLICATION_SHARE,
    ),
    (
        MEDIAN_COAUTHORS_PER_PUBLICATION,
        MEDIAN_COAUTHORS_LABEL,
        MEDIAN_COAUTHORS_PER_PUBLICATION,
    ),
    (
        LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
        LOG1P_MEDIAN_COAUTHORS_LABEL,
        LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    ),
    (N_COAUTHORS_50, COAUTHOR_CORE_LABEL, N_COAUTHORS_50),
    (COAUTHORS_50_REACHABLE, COAUTHOR_COVERAGE_LABEL, COAUTHORS_50_REACHABLE),
    (FIRST_YEAR, "First publication year", FIRST_YEAR),
)


def coefficient_row(label: str, columns: list[LatexModelColumn], *, term_name: str) -> str:
    cells = [label]
    for column in columns:
        cells.extend(format_coefficient_cells(column.term(term_name)))
    return latex_row(cells)


def _scaled_predictor_rows(
    label: str,
    columns: list[LatexModelColumn],
    terms: list[str | None],
) -> dict[str, list[LatexCoefficient | None]]:
    """Split coefficients when models use different scales for a display row."""
    rows: dict[str, list[LatexCoefficient | None]] = {}
    for index, (column, term) in enumerate(zip(columns, terms, strict=True)):
        if term is None:
            continue
        scaled_label = column.predictor_label(term, label)
        rows.setdefault(scaled_label, [None] * len(columns))[index] = column.term(term)
    return rows


def _model_uses_term(model: FittedRegressionModel, formula_term: str) -> bool:
    """Return whether a fitted model's specification includes a formula term.

    :param model: Fitted model whose configured specification is inspected.
    :param formula_term: Formula term to check.
    :return: Whether the term is present before or after dynamic share expansion.
    """
    return formula_term in model.spec.terms or formula_term in model.spec.expanded_terms(
        data=model.model_data
    )


def active_coefficient_rows(
    columns: list[LatexModelColumn],
    *,
    formula_terms: tuple[str, ...],
) -> list[str]:
    """Render only the known coefficient rows included by the fitted models.

    :param columns: Model columns represented in the table.
    :param formula_terms: Ordered formula terms considered in this section.
    :return: LaTeX rows and their standard separating blank lines.
    """
    rows: list[str] = []
    for formula_term in formula_terms:
        if not any(_model_uses_term(column.model, formula_term) for column in columns):
            continue
        label, coefficient_term = _displayed_term_label(formula_term)
        terms = [
            coefficient_term if _model_uses_term(column.model, formula_term) else None
            for column in columns
        ]
        for scaled_label, values in _scaled_predictor_rows(label, columns, terms).items():
            cells = [scaled_label]
            for value in values:
                cells.extend(format_coefficient_cells(value))
            rows.extend([latex_row(cells), ""])
    return rows


def _displayed_term_label(formula_term: str) -> tuple[str, str]:
    """Return the established label and fitted coefficient name for a term.

    :param formula_term: Formula term in a regression specification.
    :return: The display label and corresponding fitted term name.
    """
    for term, label, coefficient_term in _DISPLAYED_COEFFICIENT_TERMS:
        if term == formula_term:
            return label, coefficient_term
    return _fallback_term_label(formula_term, formula_term), formula_term


def additional_coefficient_rows(columns: list[LatexModelColumn]) -> list[str]:
    """Render table rows for active model terms without a standard display row.

    Dynamic field-share columns are represented by the existing share summary,
    while other formula terms receive a readable fallback label.

    :param columns: Model columns represented in the table.
    :return: LaTeX rows for additional active formula terms.
    """
    known_terms = {formula_term for formula_term, _, _ in _DISPLAYED_COEFFICIENT_TERMS} | {
        ACADEMIC_TITLE_MODEL_TERM
    }
    ordered_terms: list[str] = []
    share_terms: set[str] = set()
    for column in columns:
        expanded_terms = column.model.spec.expanded_terms(data=column.model.model_data)
        for term in expanded_terms:
            if term not in column.model.spec.terms:
                share_terms.add(term)
            if term not in ordered_terms:
                ordered_terms.append(term)

    rows: list[str] = []
    for formula_term in ordered_terms:
        if formula_term in known_terms or formula_term in share_terms:
            continue
        coefficient_names = _coefficient_names_for_formula_term(columns, formula_term)
        for coefficient_name in coefficient_names:
            label = _fallback_term_label(formula_term, coefficient_name)
            terms = [
                coefficient_name if _model_uses_term(column.model, formula_term) else None
                for column in columns
            ]
            for scaled_label, values in _scaled_predictor_rows(label, columns, terms).items():
                cells = [scaled_label]
                for value in values:
                    cells.extend(format_coefficient_cells(value))
                rows.extend([latex_row(cells), ""])
    return rows


def _coefficient_names_for_formula_term(
    columns: list[LatexModelColumn],
    formula_term: str,
) -> list[str]:
    """Find fitted coefficient names represented by a formula term.

    :param columns: Model columns in the rendered table.
    :param formula_term: Formula term whose fitted parameter names are wanted.
    :return: Ordered unique parameter names for this term.
    """
    names: list[str] = []
    categorical_prefix = f"{formula_term}[" if formula_term.startswith("C(") else None
    for column in columns:
        parameters = column.model.fit.params
        fitted_term = transform_formula(formula_term, column.model.transformations)
        if fitted_term in parameters.index and formula_term not in names:
            names.append(formula_term)
        elif categorical_prefix is not None:
            names.extend(
                name
                for name in parameters.index
                if str(name).startswith(categorical_prefix) and name not in names
            )
    return names


def _fallback_term_label(formula_term: str, coefficient_name: str) -> str:
    """Create a readable LaTeX label for a predictor without a registered label.

    :param formula_term: Formula expression used by the model.
    :param coefficient_name: Encoded fitted parameter name.
    :return: Human-readable and LaTeX-escaped label.
    """
    if formula_term.startswith("C(") and coefficient_name.startswith(f"{formula_term}[T."):
        variable = formula_term[2:-1]
        level = coefficient_name[len(formula_term) + 3 : -1]
        return f"{latex_escape(variable.replace('_', ' '))}: {latex_escape(level)}"
    variable = formula_term
    if variable.startswith("I(") and variable.endswith(")"):
        variable = variable[2:-1]
    return latex_escape(variable.replace("_", " "))


def title_row(title: str, columns: list[LatexModelColumn]) -> str:
    cells = [rf"\quad {latex_title_label(title)}"]
    for column in columns:
        cells.extend(format_coefficient_cells(column.title_contrast(title)))
    return latex_row(cells)


def included_row(label: str) -> str:
    return "\n".join(
        [
            label,
            r"& \multicolumn{3}{c}{Included}",
            r"& \multicolumn{3}{c}{Included}",
            r"& \multicolumn{3}{c}{Included}",
            rf"& \multicolumn{{3}}{{c}}{{Included}} {LATEX_ROW_END}",
        ]
    )


def discipline_control_rows(columns: list[LatexModelColumn]) -> list[str]:
    rows = []
    if any(column.model.share_control_type == "detailed_asjc_shares" for column in columns):
        rows.append(major_field_share_row(columns))
    return rows


def major_field_share_row(columns: list[LatexModelColumn]) -> str:
    value = shared_share_control_value(columns, control_type="detailed_asjc_shares")
    return latex_row(["ASJC field shares", rf"\multicolumn{{{3 * len(columns)}}}{{c}}{{{value}}}"])


def shared_share_control_value(
    columns: list[LatexModelColumn],
    *,
    control_type: str,
) -> str:
    values = {share_control_value(column.model, control_type=control_type) for column in columns}
    return values.pop() if len(values) == 1 else "Included"


def broad_field_share_rows(columns: list[LatexModelColumn]) -> list[str]:
    if not any(column.model.share_control_type == "broad_asjc_shares" for column in columns):
        return []
    reference = next(
        (
            column.model.field_share_reference
            for column in columns
            if column.model.share_control_type == "broad_asjc_shares"
            and column.model.field_share_reference
        ),
        None,
    )
    reference_label = latex_domain_label(reference)
    rows = [
        broad_field_share_header(reference_label, column_count=1 + 3 * len(columns)),
        "",
    ]
    for share_column in DOMAIN_SHARE_COLUMNS:
        if share_column == reference:
            continue
        if any(column.term(share_column) is not None for column in columns):
            label = rf"\quad {latex_domain_label(share_column)}"
            rows.append(
                coefficient_row(
                    label,
                    columns,
                    term_name=share_column,
                )
            )
            rows.append("")
    return rows


def broad_field_share_header(reference_label: str, *, column_count: int = 13) -> str:
    return (
        rf"\multicolumn{{{column_count}}}{{@{{}}l}}{{\textit{{ASJC field "
        rf"(ref.: {reference_label})}}}} \\[2pt]"
    )


def broad_field_share_summary_row(columns: list[LatexModelColumn]) -> str:
    cells = ["Broad ASJC shares"]
    for column in columns:
        value = share_control_value(column.model, control_type="broad_asjc_shares")
        cells.append(rf"\multicolumn{{3}}{{c}}{{{value}}}")
    return latex_row(cells)


def share_control_value(model: FittedRegressionModel, *, control_type: str) -> str:
    if model.share_control_type != control_type:
        return "Not included"
    reference = model.field_share_reference
    if control_type == "detailed_asjc_shares" and reference == "med_share":
        return "27 major fields; Medicine as reference"
    return f"Included; ref.: {latex_field_label(reference)}" if reference else "Included"


def latex_field_label(value: str | None) -> str:
    if not value:
        return ""
    if value == "med_share":
        return "Medicine"
    return value.replace("_", r"\_")


def latex_domain_label(value: str | None) -> str:
    if not value:
        return ""
    domain = value.removesuffix("_share")
    label = ASJC_DOMAIN_NAMES.get(domain, value)
    return label.replace("&", r"\&").replace("_", r"\_")


def observations_row(columns: list[LatexModelColumn]) -> str:
    cells = ["Observations"]
    for column in columns:
        cells.append(rf"\multicolumn{{3}}{{c}}{{{latex_integer(int(column.model.fit.nobs))}}}")
    return latex_row(cells)


def adjusted_r_squared_row(columns: list[LatexModelColumn]) -> str:
    cells = [r"Adjusted $R^2$"]
    for column in columns:
        value = (
            getattr(column.model.fit, "rsquared_adj", np.nan)
            if column.model.model_type in OLS_MODEL_TYPES | {"huber"}
            else np.nan
        )
        formatted = f"{float(value):.2f}" if np.isfinite(value) else "---"
        cells.append(rf"\multicolumn{{3}}{{c}}{{{formatted}}}")
    return latex_row(cells)


def _latex_pseudo_r_squared_method(
    column: LatexModelColumn, *, include_nb_publications: bool = False
) -> str | None:
    model_type = column.model.model_type
    if model_type in _LATEX_PSEUDO_R_SQUARED_TYPES or (
        include_nb_publications and column.dependent_variable == N_PUBLIC and model_type == "nb"
    ):
        return pseudo_r_squared_method(model_type)
    return None


def pseudo_r_squared_rows(
    columns: list[LatexModelColumn],
    *,
    comparison: bool = False,
    include_nb_publications: bool = False,
) -> list[str]:
    """Render estimator-specific rows alongside any existing adjusted R-squared row.

    :param columns: Fitted model columns in display order.
    :param comparison: Whether the table uses the model-comparison cell format.
    :param include_nb_publications: Show the NB Publications measure in a mixed table.
    :return: Rows for the pseudo-R-squared measures shown in the table.
    """
    methods = [
        _latex_pseudo_r_squared_method(column, include_nb_publications=include_nb_publications)
        for column in columns
    ]
    rows = []
    for method, label in _LATEX_PSEUDO_R_SQUARED_LABELS.items():
        if method not in methods:
            continue
        cells = [label]
        for column, actual in zip(columns, methods, strict=True):
            value = (
                pseudo_r_squared(column.model.fit, column.model.model_type)
                if actual == method
                else np.nan
            )
            digits = 2 if column.model.model_type == "nb" else 3
            text = f"{value:.{digits}f}" if np.isfinite(value) else "---"
            cells.append(rf"\txt{{{text}}}" if comparison else rf"\multicolumn{{3}}{{c}}{{{text}}}")
        rows.append(model_comparison_row(cells) if comparison else latex_row(cells))
    return rows


def pseudo_r_squared_note(
    columns: list[LatexModelColumn], *, include_nb_publications: bool = False
) -> str:
    """Explain only the pseudo-R-squared measures shown in the table.

    :param columns: Fitted model columns represented in the table.
    :param include_nb_publications: Show the NB Publications measure in a mixed table.
    :return: LaTeX note suffix, or an empty string when no measure is shown.
    """
    methods = {
        _latex_pseudo_r_squared_method(column, include_nb_publications=include_nb_publications)
        for column in columns
    }
    note = ""
    if DEVIANCE_PSEUDO_R_SQUARED in methods:
        note += " Deviance-based pseudo-$R^2$ is one minus the fitted-to-null deviance ratio."
    if HUBER_PSEUDO_R_SQUARED in methods:
        note += (
            " Huber loss-based pseudo-$R^2$ is one minus the fitted-to-null Huber loss ratio,"
            " using the fitted residual scale in both losses."
        )
    if note:
        note += " The null model contains only an intercept and uses the same estimation sample."
        if include_nb_publications:
            note += " For Publications, both deviances use the fitted negative binomial dispersion."
    return note
