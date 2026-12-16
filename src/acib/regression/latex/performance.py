# Copyright © 2026 TU Wien

"""LaTeX tables for relative and absolute research performance."""

from __future__ import annotations

from collections.abc import Mapping

from acib.common.significance import (
    LATEX_P_VALUE_COLUMN,
    SIGNIFICANCE_NOTE_LATEX,
)
from acib.constants import N_PUBLIC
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
from acib.regression.models.fitted import FittedRegressionModel
from acib.regression.presentation import VARIABLE_DEFINITIONS_NOTE
from acib.regression.transformations import log10_heading_label

from ._rows import (
    _AGE_TERMS,
    _model_uses_term,
    active_coefficient_rows,
    additional_coefficient_rows,
    adjusted_r_squared_row,
    discipline_control_rows,
    observations_row,
    pseudo_r_squared_note,
    pseudo_r_squared_rows,
    title_row,
)
from .cells import (
    RESEARCH_PERFORMANCE_OUTCOMES,
    LatexModelColumn,
    latex_row,
    latex_sample_size_caption,
    outcome_label,
    title_rows_for_columns,
)
from .notes import (
    _NORMAL_TESTS,
    absolute_performance_note,
    is_nb_publications_with_ols_percentile_counts,
    model_inference_note,
    performance_table_note,
    relative_performance_note,
)


def research_performance_latex_table(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    model_id: str = "m9",
    outcomes: tuple[str, ...] = RESEARCH_PERFORMANCE_OUTCOMES,
    outcome_aliases: Mapping[str, str] | None = None,
) -> str:
    """
    Render the paper research-performance table for one model specification.

    :param models: Fitted models keyed by ``(dependent_variable, model_id)``.
    :param model_id: Model specification to render, usually ``m9``.
    :return: Complete LaTeX table.
    """
    return performance_latex_table(
        models,
        model_id=model_id,
        outcomes=outcomes,
        performance_type="relative",
        outcome_aliases=outcome_aliases,
    )


def absolute_performance_latex_table(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    model_id: str = "m9",
    outcomes: tuple[str, ...] = ABSOLUTE_PERFORMANCE_OUTCOMES,
    outcome_aliases: Mapping[str, str] | None = None,
) -> str:
    """Render the absolute-performance analogue of the relative-performance table."""
    return performance_latex_table(
        models,
        model_id=model_id,
        outcomes=outcomes,
        performance_type="absolute",
        outcome_aliases=outcome_aliases,
    )


def performance_latex_table(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    model_id: str,
    outcomes: tuple[str, ...],
    performance_type: str,
    outcome_aliases: Mapping[str, str] | None = None,
) -> str:
    columns = [
        LatexModelColumn(dependent_variable=outcome, model=models[(outcome, model_id)])
        for outcome in outcomes
    ]
    lines = table_preamble(
        model_id=model_id,
        outcomes=outcomes,
        performance_type=performance_type,
        sample_sizes=tuple(int(column.model.fit.nobs) for column in columns),
        effect_digits=tuple(column.digits for column in columns),
    )
    lines.extend(
        outcome_header(
            outcomes,
            models=models,
            model_id=model_id,
            outcome_aliases=outcome_aliases,
        )
    )
    lines.append(r"\midrule")
    lines.append("")
    lines.extend(
        active_coefficient_rows(
            columns,
            formula_terms=(
                INBREEDING_MODEL_TERM,
                *_AGE_TERMS,
            ),
        )
    )
    if any(_model_uses_term(column.model, ACADEMIC_TITLE_MODEL_TERM) for column in columns):
        lines.extend(
            [
                r"\addlinespace[3pt]",
                "",
                (
                    rf"\multicolumn{{{1 + 3 * len(columns)}}}"
                    r"{@{}l}{\textit{Academic title (ref.: Full Prof.)}} \\[2pt]"
                ),
                "",
            ]
        )
        for title in title_rows_for_columns(columns):
            lines.extend([title_row(title, columns), ""])
    lines.extend(
        active_coefficient_rows(
            columns,
            formula_terms=(
                COAFFILIATION_PUBLICATION_SHARE,
                MEDIAN_COAUTHORS_PER_PUBLICATION,
                LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
                N_COAUTHORS_50,
                COAUTHORS_50_REACHABLE,
                N_AWAY_YEARS,
                N_AWAY_YEARS_DOMESTIC,
                N_AWAY_YEARS_ABROAD,
                N_AUTHOR_AWAY_YEARS_DOMESTIC,
                N_AUTHOR_AWAY_YEARS_ABROAD,
                *MOBILITY_RATIO_TERMS,
                *MOBILITY_SHARE_TERMS,
                N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
                N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
                N_AWAY_YEARS_DOMESTIC_PERIOD,
                N_AWAY_YEARS_ABROAD_PERIOD,
                FIRST_YEAR,
            ),
        )
    )
    lines.extend(additional_coefficient_rows(columns))
    lines.append(r"\addlinespace[3pt]")
    lines.append("")
    lines.extend(discipline_control_rows(columns))
    lines.append("")
    lines.append(r"\midrule")
    lines.append("")
    sample_sizes = {int(column.model.fit.nobs) for column in columns}
    if len(sample_sizes) > 1:
        lines.append(observations_row(columns))
    lines.append("")
    ols_columns = [column.model.model_type in OLS_MODEL_TYPES for column in columns]
    if all(ols_columns) or (performance_type == "absolute" and any(ols_columns)):
        lines.append(adjusted_r_squared_row(columns))
    lines.extend(
        pseudo_r_squared_rows(
            columns,
            include_nb_publications=is_nb_publications_with_ols_percentile_counts(
                columns, performance_type
            ),
        )
    )
    lines.extend(
        table_postamble(
            model_id=model_id,
            outcomes=outcomes,
            performance_type=performance_type,
            outcome_aliases=outcome_aliases,
            model_types={column.dependent_variable: column.model.model_type for column in columns},
            columns=columns,
        )
    )
    return "\n".join(lines)


def can_render_research_performance_latex_table(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    model_id: str = "m9",
    outcomes: tuple[str, ...] = RESEARCH_PERFORMANCE_OUTCOMES,
) -> bool:
    """
    Check whether all outcome models needed for the paper table are available.

    :param models: Fitted models keyed by ``(dependent_variable, model_id)``.
    :param model_id: Model specification to render.
    :return: Whether the complete table can be rendered.
    """
    return can_render_performance_latex_table(
        models,
        outcomes=outcomes,
        model_id=model_id,
    )


def can_render_performance_latex_table(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    outcomes: tuple[str, ...],
    model_id: str,
) -> bool:
    return bool(outcomes) and all((outcome, model_id) in models for outcome in outcomes)


def renderable_research_performance_model_ids(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    outcomes: tuple[str, ...] = RESEARCH_PERFORMANCE_OUTCOMES,
) -> tuple[str, ...]:
    """
    Return model ids with all outcome models needed for the paper table.

    :param models: Fitted models keyed by ``(dependent_variable, model_id)``.
    :return: Sorted model ids that can be rendered as complete performance tables.
    """
    model_ids = sorted({model_id for _, model_id in models})
    return tuple(
        model_id
        for model_id in model_ids
        if can_render_research_performance_latex_table(
            models,
            model_id=model_id,
            outcomes=outcomes,
        )
    )


def renderable_absolute_performance_model_ids(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    outcomes: tuple[str, ...] = ABSOLUTE_PERFORMANCE_OUTCOMES,
) -> tuple[str, ...]:
    model_ids = sorted({model_id for _, model_id in models})
    return tuple(
        model_id
        for model_id in model_ids
        if can_render_performance_latex_table(
            models,
            model_id=model_id,
            outcomes=outcomes,
        )
    )


def table_preamble(
    *,
    model_id: str,
    outcomes: tuple[str, ...] = RESEARCH_PERFORMANCE_OUTCOMES,
    performance_type: str = "relative",
    sample_sizes: tuple[int, ...] | None = None,
    effect_digits: tuple[int, ...] | None = None,
) -> list[str]:
    label_prefix = (
        "research_performance" if performance_type == "relative" else "absolute_performance"
    )
    caption_suffix = (
        "relative citation impact"
        if performance_type == "relative"
        else "absolute research performance"
    )
    integer_digits = 2 if performance_type == "absolute" else 1
    columns = [
        value
        for digits in effect_digits or (2,) * len(outcomes)
        for value in (
            f"S[table-format=-{integer_digits}.{digits}]",
            f"S[table-format={integer_digits}.{digits}]",
            LATEX_P_VALUE_COLUMN,
        )
    ]
    sample_caption = latex_sample_size_caption(sample_sizes)
    return [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            rf"\caption{{Association between academic inbreeding and {caption_suffix}"
            rf"{sample_caption}}}"
        ),
        rf"\label{{tab:{label_prefix}_{model_id}}}",
        "",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\setlength{\tabcolsep}{5.5pt}",
        "",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{",
        "@{}",
        "l",
        *columns,
        "@{}",
        "}",
        "",
        r"\toprule",
    ]


def outcome_header(
    outcomes: tuple[str, ...],
    *,
    models: Mapping[tuple[str, str], FittedRegressionModel],
    model_id: str,
    outcome_aliases: Mapping[str, str] | None = None,
) -> list[str]:
    header = latex_row(
        [
            "{}",
            *[
                outcome_header_cell(
                    outcome,
                    outcome_aliases=outcome_aliases,
                    transformed_label=log10_heading_label(
                        models[(outcome, model_id)].response_column
                    ),
                )
                for outcome in outcomes
            ],
        ]
    )
    cmidrules = [
        rf"\cmidrule(lr){{{2 + 3 * index}-{4 + 3 * index}}}" for index in range(len(outcomes))
    ]
    columns = [r"\textbf{Variable}"]
    for outcome in outcomes:
        model_type = models[(outcome, model_id)].model_type
        effect_heading = "AME" if model_type in {"frac", "ppml", "nb"} else "Coef."
        robust = model_type in {"olshc3", "huber", "frac", "ppml", "nb"}
        error_heading = r"\shortstack{\textbf{Robust}\\\textbf{SE}}" if robust else r"\textbf{SE}"
        columns.extend(
            [
                rf"\multicolumn{{1}}{{c}}{{\textbf{{{effect_heading}}}}}",
                rf"\multicolumn{{1}}{{c}}{{{error_heading}}}",
                r"\multicolumn{1}{c}{\textbf{\textit{P}}}",
            ]
        )
    return [header, "", *cmidrules, "", latex_row(columns), ""]


def outcome_header_cell(
    outcome: str,
    *,
    outcome_aliases: Mapping[str, str] | None = None,
    transformed_label: str | None = None,
) -> str:
    label = transformed_label or outcome_label(outcome, outcome_aliases)
    return rf"\multicolumn{{3}}{{c}}{{\textbf{{{label}}}}}"


def table_postamble(
    *,
    model_id: str,
    outcomes: tuple[str, ...] = RESEARCH_PERFORMANCE_OUTCOMES,
    performance_type: str = "relative",
    model_types: dict[str, str] | None = None,
    outcome_aliases: Mapping[str, str] | None = None,
    columns: list[LatexModelColumn] | None = None,
) -> list[str]:
    if columns is not None:
        notes = performance_table_note(
            columns=columns,
            outcomes=outcomes,
            performance_type=performance_type,
            model_id=model_id,
            outcome_aliases=outcome_aliases,
        )
        return [
            "",
            r"\bottomrule",
            r"\end{tabular}%",
            "}",
            "",
            r"\vspace{2mm}",
            "",
            r"\begin{minipage}{\textwidth}",
            r"\footnotesize",
            notes
            + pseudo_r_squared_note(
                columns,
                include_nb_publications=is_nb_publications_with_ols_percentile_counts(
                    columns, performance_type
                ),
            ),
            r"\end{minipage}",
            "",
            r"\end{table}",
        ]
    model_number = model_id[1:] if model_id.lower().startswith("m") else model_id
    if performance_type == "relative":
        outcome_note = relative_performance_note(
            outcomes=outcomes,
            outcome_aliases=outcome_aliases,
        )
        if set((model_types or {}).values()).intersection({"frac", "ppml", "nb"}):
            outcome_note = outcome_note.replace(
                "Coefficients and standard errors", "AMEs and robust standard errors"
            )
    else:
        outcome_note = absolute_performance_note(
            outcomes=outcomes,
            model_types=model_types or {},
            outcome_aliases=outcome_aliases,
        )
    inference_note = model_inference_note(
        {outcome: (model_types or {}).get(outcome, "ols") for outcome in outcomes}
    )
    outcome_labels = ", ".join(outcome_label(outcome, outcome_aliases) for outcome in outcomes)
    absolute_nb_ols_hc3_specification = (
        performance_type == "absolute"
        and (model_types or {}).get(N_PUBLIC) == "nb"
        and set(ABSOLUTE_TOP_PERCENTILE_OUTCOMES).issubset(outcomes)
        and all(
            (model_types or {}).get(outcome) == "olshc3"
            for outcome in ABSOLUTE_TOP_PERCENTILE_OUTCOMES
        )
    )
    if performance_type == "relative" and set((model_types or {}).values()) == {"olshc3"}:
        notes = (
            r"\textit{Notes.} Reported are coefficients (Coef.), robust standard errors "
            r"(Robust SE), and $p$-values ($P$). The dependent variables are the mean "
            r"weighted percentile rank (mwPR) and the proportions of publications in the "
            r"top 10\%, top 5\%, and top 1\% (PP(top 10\%), PP(top 5\%), and "
            r"PP(top 1\%), respectively). Coefficients and standard errors for mwPR are "
            r"reported in percentile points; those for the PP indicators are reported in "
            rf"percentage points. {SIGNIFICANCE_NOTE_LATEX} "
            r"Academic-title abbreviations are defined in "
            r"Table~\ref{tab:prof_titles}. "
            f"{VARIABLE_DEFINITIONS_NOTE} "
            r"Full Prof.\ is the reference category for academic title. OLS $p$-values are "
            rf"from {_NORMAL_TESTS}; HC3 standard errors are heteroskedasticity-robust. ASJC "
            r"field composition is represented by fractional publication shares across 27 "
            r"ASJC major fields, with Medicine as the reference field because it has the "
            r"largest overall publication share."
        )
    elif absolute_nb_ols_hc3_specification:
        notes = (
            r"\textit{Notes.} Reported are average marginal effects (AMEs) or coefficients "
            r"(Coef.), robust standard errors (Robust SE), and $p$-values ($P$). The dependent "
            r"variables are the total number of publications (Publications) and the fractionally "
            r"counted numbers of publications in the top 10\%, top 5\%, and top 1\% "
            r"(P(top 10\%), P(top 5\%), and P(top 1\%), respectively). Total publication "
            r"output is "
            r"estimated using negative binomial regression, with AMEs expressed in publication-"
            r"count units. AMEs represent average changes in predicted publication counts, "
            r"calculated as discrete differences for categorical variables and derivatives for "
            r"continuous variables. The three highly cited publication indicators are estimated "
            r"using ordinary least squares (OLS), with coefficients expressed in fractional "
            r"publication-count units. All models use HC3 heteroskedasticity-robust standard "
            r"errors. Negative binomial AME standard errors are calculated using the delta method, "
            rf"and all $p$-values are from {_NORMAL_TESTS}. "
            rf"{SIGNIFICANCE_NOTE_LATEX} Academic-title abbreviations are defined "
            r"in Table~\ref{tab:prof_titles}. "
            f"{VARIABLE_DEFINITIONS_NOTE} "
            r"Full Prof.\ is the reference category for "
            r"academic title. ASJC field composition is represented by fractional publication "
            r"shares across 27 ASJC major fields, with Medicine as the reference field because it "
            r"has the largest overall publication share."
        )
    else:
        selected_types = {(model_types or {}).get(outcome, "ols") for outcome in outcomes}
        nonlinear_types = selected_types.intersection({"frac", "ppml", "nb"})
        linear_types = selected_types - {"frac", "ppml", "nb"}
        if nonlinear_types and linear_types:
            effect_description = (
                "estimator-specific coefficients or average marginal effects (AMEs), their "
                "standard errors, and $p$-values"
            )
        elif nonlinear_types:
            effect_description = (
                "average marginal effects (AMEs), robust standard errors, and $p$-values"
            )
        else:
            effect_description = "estimated coefficients, standard errors, and $p$-values"
        nonlinear_note = ""
        if nonlinear_types:
            nonlinear_note = (
                " For nonlinear estimators, continuous effects are average derivatives and "
                "categorical effects are average discrete changes versus the reference category. "
                "Fractional-logit AMEs are restored to the original outcome scale; PPML and NB "
                "AMEs use outcome units. HC3 robust standard errors and delta-method inference "
                "are used for these AMEs."
            )
        if nonlinear_types and linear_types:
            estimator_descriptions = []
            for outcome in outcomes:
                model_type = (model_types or {}).get(outcome, "ols")
                effect_name = "AMEs" if model_type in {"frac", "ppml", "nb"} else "coefficients"
                estimator_descriptions.append(
                    f"{outcome_label(outcome, outcome_aliases)} uses {model_type} ({effect_name})"
                )
            nonlinear_note += " Estimators by outcome: " + "; ".join(estimator_descriptions) + "."
        if "nb" in selected_types and performance_type == "absolute":
            nonlinear_note += (
                " Negative-binomial estimation of fractional P(top x%) counts uses nearest-integer "
                "half-up rounding where such fractional outcomes are configured."
            )
        notes = (
            r"\textit{Notes.} Reported are "
            f"{effect_description}. {outcome_note}Outcomes: {outcome_labels}."
            f"{nonlinear_note} "
            rf"{SIGNIFICANCE_NOTE_LATEX} Academic-title abbreviations are defined in "
            r"Table~\ref{tab:prof_titles}. "
            f"{VARIABLE_DEFINITIONS_NOTE} "
            r"Full Prof.\ is the reference category for academic "
            f"title. {inference_note} "
            r"ASJC field composition is represented by "
            r"fractional publication shares across 27 ASJC major fields, with Medicine "
            r"as the reference field because it has the largest overall publication share. "
            f"{'Effects' if nonlinear_types else 'Coefficients'} "
            f"shown are from Model~{model_number}."
        )
    return [
        "",
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        "",
        r"\vspace{2mm}",
        "",
        r"\begin{minipage}{\textwidth}",
        r"\footnotesize",
        notes,
        r"\end{minipage}",
        "",
        r"\end{table}",
    ]
