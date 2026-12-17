# Copyright © 2026 TU Wien

"""Compact LaTeX tables for Model 10 without international mobility."""

from __future__ import annotations

from collections.abc import Mapping

from acib.common.significance import SIGNIFICANCE_NOTE_LATEX
from acib.constants import N_PUBLIC
from acib.regression.constants import INBREEDING_MODEL_TERM
from acib.regression.models.fitted import FittedRegressionModel
from acib.regression.presentation import (
    ACADEMIC_INBREEDING_LABEL,
    AME_SANDWICH_SE_NOTE,
    PROFESSOR_TITLES_TABLE,
    VARIABLE_DEFINITIONS_NOTE,
)
from acib.regression.transformations import log10_heading_label

from ._rows import _model_uses_term
from .cells import (
    _ESTIMATOR_DISPLAY_NAMES,
    _MISSING_NUMERIC_CELL,
    LatexCoefficient,
    LatexModelColumn,
    _format_numeric_cell,
    format_p_value_cell,
    latex_integer,
    latex_row,
    latex_sample_size_caption,
    outcome_label,
)
from .notes import (
    _NORMAL_TESTS,
    _transformation_note,
    performance_table_note,
)


def can_render_model10_without_international_mobility_table(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    relative_outcomes: tuple[str, ...],
    absolute_outcomes: tuple[str, ...],
) -> bool:
    outcomes = (*relative_outcomes, *absolute_outcomes)
    return bool(relative_outcomes and absolute_outcomes) and all(
        (outcome, "m10") in models
        and _model_uses_term(models[(outcome, "m10")], INBREEDING_MODEL_TERM)
        for outcome in outcomes
    )


def model10_without_international_mobility_latex_table(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    relative_outcomes: tuple[str, ...],
    absolute_outcomes: tuple[str, ...],
    outcome_aliases: Mapping[str, str] | None = None,
) -> str:
    """Render Model 10 in the compact relative/absolute outcome layout.

    :param models: Fitted models keyed by outcome and model ID.
    :param relative_outcomes: Outcomes in the relative citation impact block.
    :param absolute_outcomes: Outcomes in the absolute research performance block.
    :param outcome_aliases: Optional display labels for the outcomes.
    :return: Complete LaTeX table fragment.
    """
    outcomes = (*relative_outcomes, *absolute_outcomes)
    columns = [
        LatexModelColumn(dependent_variable=outcome, model=models[(outcome, "m10")])
        for outcome in outcomes
    ]
    sample_sizes = tuple(int(column.model.fit.nobs) for column in columns)
    split = len(relative_outcomes)

    def grouped_row(label: str, values: list[str]) -> str:
        return latex_row([label, *values[:split], "", *values[split:]]).replace("\n& \n", "\n&\n")

    numeric_column = (
        "S[\n"
        "    table-format=-1.4,\n"
        r"    table-space-text-post={\textsuperscript{**}}"
        "\n"
        "]"
    )
    caption = (
        r"\caption{Association between academic inbreeding and research performance excluding "
        rf"international mobility{latex_sample_size_caption(sample_sizes)}}}"
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        caption,
        r"\label{tab:without_international_mobility}",
        "",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\setlength{\tabcolsep}{3.5pt}",
        "",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{",
        "@{}",
        "l",
        f"*{{{split}}}{{{numeric_column}}}",
        r"@{}p{1.05cm}@{}",
        f"*{{{len(absolute_outcomes)}}}{{{numeric_column}}}",
        "@{}",
        "}",
        "",
        r"\toprule",
        grouped_row(
            "{}",
            [
                (
                    rf"\multicolumn{{{len(relative_outcomes)}}}"
                    r"{c}{\textbf{Relative citation impact}}"
                ),
                (
                    rf"\multicolumn{{{len(absolute_outcomes)}}}"
                    r"{c}{\textbf{Absolute research performance}}"
                ),
            ],
        ),
        "",
        rf"\cmidrule(lr){{2-{1 + split}}}",
        rf"\cmidrule(lr){{{3 + split}-{2 + len(outcomes)}}}",
        "",
        grouped_row(
            "{}",
            [
                model10_outcome_header_cell(
                    column.dependent_variable,
                    aliases=outcome_aliases,
                    transformed_label=log10_heading_label(column.model.response_column),
                )
                for column in columns
            ],
        ),
        "",
        r"\midrule",
        "",
    ]

    estimates = [column.term("C(is_inbred)[T.True]") for column in columns]
    lines.extend(
        [
            grouped_row(
                ACADEMIC_INBREEDING_LABEL,
                [format_model10_estimate(value) for value in estimates],
            ),
            "",
            grouped_row(
                (
                    "Robust SE"
                    if all(column_uses_robust_standard_errors(column) for column in columns)
                    else "SE"
                ),
                [format_model10_standard_error(value) for value in estimates],
            ),
            "",
            grouped_row(r"\textit{P}", [format_model10_p_value(value) for value in estimates]),
        ]
    )
    if len(set(sample_sizes)) > 1:
        lines.append(
            grouped_row(
                "Observations",
                [
                    rf"\multicolumn{{1}}{{c}}{{{latex_integer(sample_size)}}}"
                    for sample_size in sample_sizes
                ],
            )
        )
    lines.extend(
        [
            "",
            r"\midrule",
            "",
            grouped_row("Estimator", [model10_estimator_cell(column) for column in columns]),
            "",
            grouped_row("Effect", [model10_effect_cell(column) for column in columns]),
            "",
            r"\bottomrule",
            r"\end{tabular}%",
            "}",
            "",
            r"\vspace{2mm}",
            "",
            r"\begin{minipage}{\textwidth}",
            r"\footnotesize",
            model10_without_international_mobility_note(
                columns=columns,
                outcomes=outcomes,
                outcome_aliases=outcome_aliases,
            ),
            r"\end{minipage}",
            "",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def format_model10_estimate(coefficient: LatexCoefficient | None) -> str:
    if coefficient is None:
        return _MISSING_NUMERIC_CELL
    return _format_numeric_cell(coefficient.estimate, coefficient.digits)


def model10_without_international_mobility_note(
    *,
    columns: list[LatexModelColumn],
    outcomes: tuple[str, ...],
    outcome_aliases: Mapping[str, str] | None,
) -> str:
    """Return estimator-appropriate notes for the Model 10 robustness table.

    :param columns: Fitted outcome/model columns in the table.
    :param outcomes: Outcome keys in display order.
    :param outcome_aliases: Optional dependent-variable labels.
    :return: LaTeX note describing estimators, outcomes, inference, and controls.
    """
    models_by_outcome = {column.dependent_variable: column.model for column in columns}
    canonical_model_10 = all(
        models_by_outcome[outcome].model_type == ("nb" if outcome == N_PUBLIC else "olshc3")
        for outcome in outcomes
    )
    if not canonical_model_10 or any(column.transformed_outcome_label for column in columns):
        return performance_table_note(
            columns=columns,
            outcomes=outcomes,
            performance_type="mixed",
            model_id="m10",
            outcome_aliases=outcome_aliases,
            has_p_column=True,
        )
    return (
        r"\textit{Notes.} Reported are regression coefficients (Coef.) or average marginal "
        r"effects (AMEs); estimators are ordinary least squares (OLS) and negative binomial "
        r"regression (NB). AME denotes average marginal effect; P denotes p-value. "
        r"The dependent variables are the mean weighted percentile "
        r"rank (mwPR) and the proportions of publications in the respective citation-impact "
        r"percentiles (PP(top 10\%), PP(top 5\%), and PP(top 1\%)) and the number of "
        r"publications (Publications) and fractionally counted numbers of highly cited "
        r"publications (P(top 10\%), P(top 5\%), and P(top 1\%)). mwPR effects are expressed "
        r"in percentile points; PP denotes proportions of publications in the respective "
        r"citation-impact percentiles; their effects are expressed in percentage points. AMEs "
        r"for Publications represent changes in the expected number of publications, whereas "
        r"coefficients for P(top 10\%), P(top 5\%), and P(top 1\%) represent changes in "
        r"fractionally counted numbers of highly cited publications. OLS coefficients use HC3 "
        r"heteroskedasticity-robust standard errors (Robust SE). "
        rf"{AME_SANDWICH_SE_NOTE}$p$-values are from {_NORMAL_TESTS}. "
        r"AMEs are average derivatives for continuous "
        r"predictors and average discrete differences for categorical predictors. Full Prof. "
        r"(Full Professor) is the reference category for academic title; all academic-title "
        f"abbreviations are defined in {PROFESSOR_TITLES_TABLE}. Research-field composition "
        r"is represented by fractional publication shares across 27 major fields of the All "
        r"Science Journal Classification (ASJC), with Medicine as the reference field because "
        r"it has the largest overall publication share. All models include the explanatory "
        r"variables of the full specification except international mobility. "
        f"{SIGNIFICANCE_NOTE_LATEX} "
        f"{_transformation_note(columns)}{VARIABLE_DEFINITIONS_NOTE}"
    )


def format_model10_standard_error(coefficient: LatexCoefficient | None) -> str:
    if coefficient is None:
        return _MISSING_NUMERIC_CELL
    return _format_numeric_cell(coefficient.std_error, coefficient.digits)


def format_model10_p_value(coefficient: LatexCoefficient | None) -> str:
    return format_p_value_cell(coefficient.p_value if coefficient is not None else None)


def model10_outcome_header_cell(
    outcome: str,
    *,
    aliases: Mapping[str, str] | None = None,
    transformed_label: str | None = None,
) -> str:
    """Format an outcome heading, wrapping log-transformed labels onto two lines.

    :param outcome: Outcome key.
    :param aliases: Optional display labels.
    :param transformed_label: Formatted label for a transformed outcome, if present.
    :return: Centered LaTeX header cell.
    """
    if transformed_label is not None:
        first, separator, second = transformed_label.partition(" + ")
        if separator:
            return (
                "\\multicolumn{1}{c}{\\shortstack[c]{\n"
                rf"    \textbf{{{first} +}}\\"
                "\n"
                rf"    \textbf{{{second}}}"
                "\n"
                "}}"
            )
    label = transformed_label or outcome_label(outcome, aliases)
    return rf"\multicolumn{{1}}{{c}}{{\textbf{{{label}}}}}"


def model10_estimator_cell(column: LatexModelColumn) -> str:
    """Render the configured estimator name for one Model 10 outcome.

    :param column: Outcome/model column in the supplementary table.
    :return: Centered LaTeX cell containing the estimator label.
    """
    model_type = column.model.model_type
    label = _ESTIMATOR_DISPLAY_NAMES.get(model_type, model_type)
    return rf"\multicolumn{{1}}{{c}}{{{label}}}"


def model10_effect_cell(column: LatexModelColumn) -> str:
    """Render whether one Model 10 outcome reports an AME or coefficient.

    :param column: Outcome/model column in the supplementary table.
    :return: Centered LaTeX cell containing the effect label.
    """
    effect = "AME" if column.model.model_type in {"frac", "ppml", "nb"} else "Coef."
    return rf"\multicolumn{{1}}{{c}}{{{effect}}}"


def column_uses_robust_standard_errors(column: LatexModelColumn) -> bool:
    """Return whether a fitted model uses a robust covariance estimator.

    Huber RLM results expose their H1 covariance type on the model metadata
    rather than as ``fit.cov_type``.

    :param column: Fitted model column in the Model 10 table.
    :return: Whether the model uses a covariance estimator other than nonrobust.
    """
    fit = column.model.fit
    covariance_estimator = getattr(fit.model, "_acib_covariance_estimator", None)
    if covariance_estimator is None:
        covariance_estimator = getattr(fit, "cov_type", "nonrobust")
    return str(covariance_estimator).upper() != "NONROBUST"
