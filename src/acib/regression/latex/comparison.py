# Copyright © 2026 TU Wien

"""LaTeX tables comparing regression specifications."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from acib.common.significance import significance_code
from acib.constants import (
    HAZEN_PERCENTILE,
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
    N_AWAY_YEARS_DOMESTIC,
)
from acib.regression.config import OLS_MODEL_TYPES
from acib.regression.constants import (
    ABSOLUTE_PERFORMANCE_OUTCOMES,
    ABSOLUTE_TOP_PERCENTILE_OUTCOMES,
    ACADEMIC_TITLE_MODEL_TERM,
    COAUTHORS_50_REACHABLE,
    FIRST_YEAR,
    INBREEDING_MODEL_TERM,
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    MOBILITY_RATIO_TERMS,
    MOBILITY_SHARE_TERMS,
    N_COAUTHORS_50,
)
from acib.regression.data import required_columns_from_formula
from acib.regression.models.fitted import FittedRegressionModel
from acib.regression.presentation import (
    DOMESTIC_MOBILITY_LABEL,
    INTERNATIONAL_MOBILITY_LABEL,
)
from acib.regression.transformations import log10_label

from ._comparison_notes import model_comparison_postamble
from ._rows import (
    _AGE_TERMS,
    _DISPLAYED_COEFFICIENT_TERMS,
    _coefficient_names_for_formula_term,
    _displayed_term_label,
    _fallback_term_label,
    _model_uses_term,
    _scaled_predictor_rows,
    pseudo_r_squared_rows,
)
from .cells import (
    PERCENTAGE_POINT_OUTCOMES,
    RESEARCH_PERFORMANCE_OUTCOMES,
    LatexCoefficient,
    LatexModelColumn,
    join_labels,
    latex_integer,
    latex_title_label,
    model_comparison_row,
    outcome_label,
    title_rows_for_columns,
)
from .notes import estimator_description

MODEL_COMPARISON_MODEL_IDS: tuple[str, ...] = tuple(f"m{index}" for index in range(1, 11))


def append_additional_comparison_rows(
    lines: list[str],
    columns: list[LatexModelColumn],
) -> None:
    """Append rows for nonstandard formula terms to a model-comparison table.

    :param lines: LaTeX lines being assembled.
    :param columns: Model columns represented in the comparison.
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

    for formula_term in ordered_terms:
        if formula_term in known_terms or formula_term in share_terms:
            continue
        for coefficient_name in _coefficient_names_for_formula_term(columns, formula_term):
            label = _fallback_term_label(formula_term, coefficient_name)
            append_active_comparison_coefficient_row(
                lines,
                label,
                columns,
                formula_term=formula_term,
                coefficient_term=coefficient_name,
            )


def renderable_model_comparison_outcomes(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    model_ids: tuple[str, ...] = MODEL_COMPARISON_MODEL_IDS,
    outcomes: tuple[str, ...] = (
        *RESEARCH_PERFORMANCE_OUTCOMES,
        *ABSOLUTE_PERFORMANCE_OUTCOMES,
    ),
) -> tuple[str, ...]:
    """Return outcomes with all model specifications needed for comparison tables."""
    if len(model_ids) < 2:
        return ()
    available_outcomes = {outcome for outcome, _ in models}
    return tuple(
        outcome
        for outcome in dict.fromkeys(outcomes)
        if outcome in available_outcomes
        and all((outcome, model_id) in models for model_id in model_ids)
    )


def split_decimal(value: float, *, digits: int = 2) -> tuple[str, str]:
    """Split a value at the decimal point for the comparison table's alignment.

    :param value: Number to format.
    :param digits: Number of decimal places.
    :return: Whole and fractional strings.
    """
    formatted = f"{value:.{digits}f}"
    whole, decimal = formatted.split(".", maxsplit=1)
    return whole, decimal


def latex_label_slug(value: str) -> str:
    return value.replace("_", "")


def model_comparison_preamble(
    *,
    dependent_variable: str,
    model_ids: tuple[str, ...],
    sample_size: int | None = None,
    outcome_aliases: Mapping[str, str] | None = None,
    transformed_label: str | None = None,
    has_transformed_predictors: bool = False,
) -> list[str]:
    label = transformed_label or outcome_label(dependent_variable, outcome_aliases)
    predictor_width = "5.2cm" if has_transformed_predictors else "2.8cm"
    sample_note = f" (\\(n={latex_integer(sample_size)}\\))" if sample_size is not None else ""
    return [
        r"\providecommand{\coef}[3]{#1 & .#2\textsuperscript{#3}}",
        r"\providecommand{\coefn}[2]{#1 & .#2}",
        r"\providecommand{\se}[2]{(#1 & .#2)}",
        r"\providecommand{\na}{\multicolumn{2}{c}{--}}",
        r"\providecommand{\txt}[1]{\multicolumn{2}{c}{#1}}",
        r"\providecommand{\fit}[1]{\multicolumn{2}{c}{\scriptsize #1}}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        (
            rf"\caption{{Association between academic inbreeding and {label} "
            rf"across regression model specifications{sample_note}}}"
        ),
        rf"\label{{tab:supp_{latex_label_slug(dependent_variable)}_models}}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{@{{}}p{{{predictor_width}}}*{{{len(model_ids)}}}{{r@{{}}l}}@{{}}}}",
        r"\toprule",
        model_comparison_header(model_ids),
    ]


def model_comparison_header(model_ids: tuple[str, ...]) -> str:
    cells = ["{}"] + [
        rf"\multicolumn{{2}}{{c}}{{\textbf{{{model_id.upper()}}}}}" for model_id in model_ids
    ]
    return model_comparison_row(cells)


def model_comparison_effect_header(columns: list[LatexModelColumn]) -> str:
    """Label each model column with its reported coefficient or AME scale.

    :param columns: Outcome-specific model columns in table order.
    :return: LaTeX row identifying coefficient versus AME entries per model.
    """
    cells = ["{}"]
    for column in columns:
        effect_heading = "AME" if column.model.model_type in {"frac", "ppml", "nb"} else "Coef."
        cells.append(rf"\multicolumn{{2}}{{c}}{{\textit{{{effect_heading}}}}}")
    return model_comparison_row(cells)


def append_comparison_coefficient_rows(
    lines: list[str],
    label: str,
    columns: list[LatexModelColumn],
    *,
    term_name: str,
) -> None:
    coefficients = [column.term(term_name) for column in columns]
    append_comparison_rows(lines, label, coefficients)


def append_active_comparison_coefficient_row(
    lines: list[str],
    label: str,
    columns: list[LatexModelColumn],
    *,
    formula_term: str,
    coefficient_term: str | None = None,
) -> None:
    """Add a comparison row only when at least one displayed model uses it.

    :param lines: LaTeX lines being assembled.
    :param label: Human-readable coefficient label.
    :param columns: Model columns represented in the comparison.
    :param formula_term: Formula term controlling row inclusion.
    :param coefficient_term: Fitted term name, if different from the formula term.
    """
    terms = [
        (coefficient_term or formula_term) if _model_uses_term(column.model, formula_term) else None
        for column in columns
    ]
    for scaled_label, values in _scaled_predictor_rows(label, columns, terms).items():
        append_comparison_rows(lines, scaled_label, values)


def _append_comparison_mobility_row(
    lines: list[str],
    label: str,
    columns: list[LatexModelColumn],
    *,
    publication_term: str,
    author_term: str,
) -> tuple[str, ...]:
    """Combine alternate mobility measures when no model uses both.

    :param lines: LaTeX lines being assembled.
    :param label: Shared domestic or international mobility label.
    :param columns: Fitted model columns in display order.
    :param publication_term: Predictor based on publication-level affiliations.
    :param author_term: Predictor based on the professor's own affiliations.
    :return: Model labels using author affiliations when both measures share the row.
    """
    publication_used = [_model_uses_term(column.model, publication_term) for column in columns]
    author_used = [_model_uses_term(column.model, author_term) for column in columns]
    if any(pub and author for pub, author in zip(publication_used, author_used, strict=True)):
        append_active_comparison_coefficient_row(
            lines, f"Publication-based {label.lower()}", columns, formula_term=publication_term
        )
        append_active_comparison_coefficient_row(lines, label, columns, formula_term=author_term)
        return ()
    if any(publication_used) or any(author_used):
        terms = [
            author_term if author else publication_term if pub else None
            for pub, author in zip(publication_used, author_used, strict=True)
        ]
        for scaled_label, values in _scaled_predictor_rows(label, columns, terms).items():
            append_comparison_rows(lines, scaled_label, values)
    if not any(publication_used):
        return ()
    return tuple(
        column.model.model_id.upper()
        for column, author in zip(columns, author_used, strict=True)
        if author
    )


def append_comparison_title_rows(
    lines: list[str],
    title: str,
    columns: list[LatexModelColumn],
) -> None:
    coefficients = [column.title_contrast(title) for column in columns]
    append_comparison_rows(lines, rf"\quad {latex_title_label(title)}", coefficients)


def append_comparison_rows(
    lines: list[str],
    label: str,
    coefficients: list[LatexCoefficient | None],
) -> None:
    lines.append(
        model_comparison_row([label, *[format_comparison_estimate(coef) for coef in coefficients]])
    )
    lines.append(
        model_comparison_row(
            ["{}", *[format_comparison_std_error(coef) for coef in coefficients]],
            row_spacing=r"[2pt]",
        )
    )


def format_comparison_estimate(coefficient: LatexCoefficient | None) -> str:
    if coefficient is None:
        return r"\na"
    stars = significance_code(coefficient.p_value)
    whole, decimal = split_decimal(coefficient.estimate, digits=coefficient.digits)
    return (
        rf"\coef{{{whole}}}{{{decimal}}}{{{stars}}}"
        if stars
        else rf"\coefn{{{whole}}}{{{decimal}}}"
    )


def format_comparison_std_error(coefficient: LatexCoefficient | None) -> str:
    if coefficient is None:
        return r"\na"
    whole, decimal = split_decimal(coefficient.std_error, digits=coefficient.digits)
    return rf"\se{{{whole}}}{{{decimal}}}"


def model_comparison_inclusion_row(label: str, columns: list[LatexModelColumn]) -> str:
    cells = [label]
    for column in columns:
        value = "Yes" if column.model.share_control_type else "No"
        cells.append(rf"\txt{{{value}}}")
    return model_comparison_row(cells)


def model_comparison_adjusted_r_squared_row(columns: list[LatexModelColumn]) -> str:
    cells = [r"Adjusted $R^2$"]
    for column in columns:
        value = getattr(column.model.fit, "rsquared_adj", np.nan)
        formatted = f"{float(value):.2f}" if np.isfinite(value) else "---"
        cells.append(rf"\txt{{{formatted}}}")
    return model_comparison_row(cells)


def model_comparison_aic_row(columns: list[LatexModelColumn]) -> str:
    cells = ["AIC"]
    for column in columns:
        cells.append(rf"\fit{{{float(column.model.fit_statistics['aic']):,.0f}}}")
    return model_comparison_row(cells)


def model_comparison_bic_row(columns: list[LatexModelColumn]) -> str:
    cells = ["BIC"]
    for column in columns:
        cells.append(rf"\fit{{{float(column.model.fit_statistics['bic']):,.0f}}}")
    return model_comparison_row(cells)


def model_comparison_observations_row(columns: list[LatexModelColumn]) -> str:
    """Render per-specification sample sizes when they differ.

    :param columns: Fitted model columns ordered as they appear in the table.
    :return: LaTeX observations row.
    """
    cells = ["Observations"]
    cells.extend(
        rf"\multicolumn{{2}}{{c}}{{{latex_integer(int(column.model.fit.nobs))}}}"
        for column in columns
    )
    return model_comparison_row(cells)


def model_comparison_estimator_row(columns: list[LatexModelColumn]) -> str:
    """Render the estimator used by each specification.

    :param columns: Fitted model columns ordered as they appear in the table.
    :return: LaTeX estimator row.
    """
    cells = ["Estimator"]
    cells.extend(
        rf"\multicolumn{{2}}{{c}}{{{estimator_description(column.model.model_type)}}}"
        for column in columns
    )
    return model_comparison_row(cells)


def model_comparison_latex_table(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    dependent_variable: str,
    model_ids: tuple[str, ...] = MODEL_COMPARISON_MODEL_IDS,
    outcome_aliases: Mapping[str, str] | None = None,
) -> str:
    """Render one supplementary table comparing model specifications for one outcome."""
    columns = [
        LatexModelColumn(
            dependent_variable=dependent_variable,
            model=models[(dependent_variable, model_id)],
        )
        for model_id in model_ids
    ]
    lines = model_comparison_preamble(
        dependent_variable=dependent_variable,
        model_ids=model_ids,
        sample_size=int(columns[0].model.fit.nobs) if columns else None,
        outcome_aliases=outcome_aliases,
        transformed_label=columns[0].transformed_outcome_label if columns else None,
        has_transformed_predictors=any(
            log10_label(term) and term != column.model.response_column
            for column in columns
            for term in required_columns_from_formula(column.model.formula)
        ),
    )
    if any(column.model.model_type in {"frac", "ppml", "nb"} for column in columns) or (
        dependent_variable
        not in {
            HAZEN_PERCENTILE,
            *PERCENTAGE_POINT_OUTCOMES,
            *ABSOLUTE_TOP_PERCENTILE_OUTCOMES,
            N_PUBLIC,
        }
    ):
        lines.append(model_comparison_effect_header(columns))
    lines.append(r"\midrule")
    for formula_term in (
        INBREEDING_MODEL_TERM,
        *_AGE_TERMS,
    ):
        label, coefficient_term = _displayed_term_label(formula_term)
        append_active_comparison_coefficient_row(
            lines,
            label,
            columns,
            formula_term=formula_term,
            coefficient_term=coefficient_term,
        )
    if any(_model_uses_term(column.model, ACADEMIC_TITLE_MODEL_TERM) for column in columns):
        lines.append(r"\addlinespace[4pt]")
        lines.append(
            rf"\multicolumn{{{len(columns) * 2 + 1}}}{{@{{}}l}}"
            r"{\textit{Academic title (ref.: Full Prof.)}} \\[1pt]"
        )
        for title in title_rows_for_columns(columns):
            append_comparison_title_rows(lines, title, columns)
    label, coefficient_term = _displayed_term_label(N_AWAY_YEARS)
    append_active_comparison_coefficient_row(
        lines, label, columns, formula_term=N_AWAY_YEARS, coefficient_term=coefficient_term
    )
    domestic_author_models = _append_comparison_mobility_row(
        lines,
        DOMESTIC_MOBILITY_LABEL,
        columns,
        publication_term=N_AWAY_YEARS_DOMESTIC,
        author_term=N_AUTHOR_AWAY_YEARS_DOMESTIC,
    )
    international_author_models = _append_comparison_mobility_row(
        lines,
        INTERNATIONAL_MOBILITY_LABEL,
        columns,
        publication_term=N_AWAY_YEARS_ABROAD,
        author_term=N_AUTHOR_AWAY_YEARS_ABROAD,
    )
    mobility_rows: tuple[tuple[str, tuple[str, ...]], ...]
    if domestic_author_models == international_author_models:
        mobility_rows = (("Domestic and international mobility", domestic_author_models),)
    else:
        mobility_rows = (
            (DOMESTIC_MOBILITY_LABEL, domestic_author_models),
            (INTERNATIONAL_MOBILITY_LABEL, international_author_models),
        )
    mobility_notes = tuple(
        f"The estimates for {label.lower()} use author affiliations in "
        f"{join_labels(author_models)} and publication-level affiliations in the other "
        "specifications that report these measures."
        for label, author_models in mobility_rows
        if author_models
    )
    for formula_term in (
        N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
        N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
        *MOBILITY_RATIO_TERMS,
        *MOBILITY_SHARE_TERMS,
        COAFFILIATION_PUBLICATION_SHARE,
        MEDIAN_COAUTHORS_PER_PUBLICATION,
        LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
        N_COAUTHORS_50,
        COAUTHORS_50_REACHABLE,
        FIRST_YEAR,
    ):
        label, coefficient_term = _displayed_term_label(formula_term)
        append_active_comparison_coefficient_row(
            lines,
            label,
            columns,
            formula_term=formula_term,
            coefficient_term=coefficient_term,
        )
    append_additional_comparison_rows(lines, columns)
    if any(column.model.share_control_type is not None for column in columns):
        lines.append(r"\addlinespace[4pt]")
        lines.append(model_comparison_inclusion_row("ASJC field shares", columns))
    lines.append(r"\midrule")
    if all(column.model.model_type in OLS_MODEL_TYPES for column in columns):
        lines.append(model_comparison_adjusted_r_squared_row(columns))
    lines.extend(pseudo_r_squared_rows(columns, comparison=True))
    lines.append(model_comparison_aic_row(columns))
    lines.append(model_comparison_bic_row(columns))
    if len({int(column.model.fit.nobs) for column in columns}) > 1:
        lines.append(model_comparison_observations_row(columns))
    lines.extend(
        model_comparison_postamble(
            dependent_variable=dependent_variable,
            columns=columns,
            outcome_aliases=outcome_aliases,
            mobility_notes=mobility_notes,
        )
    )
    return "\n".join(lines)
