# Copyright © 2026 TU Wien

"""LaTeX robustness tables for absolute top-percentile outcomes."""

from __future__ import annotations

from collections.abc import Mapping

from acib.common.significance import LATEX_P_VALUE_COLUMN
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
from acib.regression.transformations import log10_heading_label

from ._rows import (
    _AGE_TERMS,
    _model_uses_term,
    active_coefficient_rows,
    additional_coefficient_rows,
    adjusted_r_squared_row,
    observations_row,
    pseudo_r_squared_note,
    pseudo_r_squared_rows,
    shared_share_control_value,
    title_row,
)
from .cells import (
    LatexModelColumn,
    latex_row,
    latex_sample_size_caption,
    outcome_label,
    title_rows_for_columns,
)
from .notes import performance_table_note
from .performance import can_render_performance_latex_table


def absolute_top_percentile_latex_table(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    model_id: str = "m9",
    outcome_aliases: Mapping[str, str] | None = None,
) -> str:
    """Render the Model 9 robustness table for fractional absolute top-x% counts."""
    columns = [
        LatexModelColumn(dependent_variable=outcome, model=models[(outcome, model_id)])
        for outcome in ABSOLUTE_TOP_PERCENTILE_OUTCOMES
    ]
    sample_sizes = tuple(int(column.model.fit.nobs) for column in columns)
    field_share_description = shared_share_control_value(
        columns,
        control_type="detailed_asjc_shares",
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            r"\caption{Robustness regressions for fractional counts of highly cited "
            rf"publications (Model {model_id.removeprefix('m')})"
            rf"{latex_sample_size_caption(sample_sizes)}}}"
        ),
        r"\label{tab:absolute_top_percentile_model9}",
        "",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{",
        "@{}",
        "l",
        *[
            field
            for column in columns
            for field in (
                f"S[table-format=-3.{column.digits}]",
                f"S[table-format=2.{column.digits}]",
                LATEX_P_VALUE_COLUMN,
            )
        ],
        "@{}",
        "}",
        r"\toprule",
        absolute_top_percentile_outcome_header(
            columns,
            outcome_aliases=outcome_aliases,
        ),
        r"\midrule",
        "",
    ]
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
                r"\multicolumn{10}{@{}l}{\textit{Academic title (ref.: Full Prof.)}} \\[2pt]",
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
                FIRST_YEAR,
            ),
        )
    )
    lines.extend(additional_coefficient_rows(columns))
    if any(column.model.share_control_type == "detailed_asjc_shares" for column in columns):
        lines.extend(
            [
                r"\addlinespace[3pt]",
                "",
                latex_row(
                    [
                        "ASJC field shares",
                        (rf"\multicolumn{{9}}{{c}}{{" f"{field_share_description}}}"),
                    ]
                ),
                "",
            ]
        )
    lines.extend([r"\midrule", ""])
    if len(set(sample_sizes)) > 1:
        lines.extend([observations_row(columns), ""])
    if all(column.model.model_type in OLS_MODEL_TYPES for column in columns):
        lines.append(adjusted_r_squared_row(columns))
    lines.extend(pseudo_r_squared_rows(columns))
    lines.extend(
        absolute_top_percentile_table_postamble(
            model_id=model_id,
            columns=columns,
            outcome_aliases=outcome_aliases,
        )
    )
    return "\n".join(lines)


def absolute_top_percentile_outcome_header(
    columns: list[LatexModelColumn],
    *,
    outcome_aliases: Mapping[str, str] | None = None,
) -> str:
    labels = [
        log10_heading_label(column.model.response_column)
        or outcome_label(column.dependent_variable, outcome_aliases)
        for column in columns
    ]
    groups = [rf"\multicolumn{{3}}{{c}}{{\textbf{{{label}}}}}" for label in labels]
    header = latex_row(["{}", *groups])
    subheader_cells = [r"\textbf{Variable}"]
    for column in columns:
        effect_heading = "AME" if column.model.model_type in {"frac", "ppml", "nb"} else "Coef."
        robust = column.model.model_type in {"olshc3", "huber", "frac", "ppml", "nb"}
        error_heading = (
            r"\shortstack{\textbf{Robust}\\\textbf{std. err.}}" if robust else r"\textbf{SE}"
        )
        subheader_cells.extend(
            [
                rf"\multicolumn{{1}}{{c}}{{\textbf{{{effect_heading}}}}}",
                rf"\multicolumn{{1}}{{c}}{{{error_heading}}}",
                r"\multicolumn{1}{c}{\textbf{\textit{P}}}",
            ]
        )
    subheader = latex_row(subheader_cells)
    return (
        f"{header}\n"
        r"\cmidrule(lr){2-4}"
        "\n"
        r"\cmidrule(lr){5-7}"
        "\n"
        r"\cmidrule(lr){8-10}"
        "\n\n"
        f"{subheader}"
    )


def absolute_top_percentile_table_postamble(
    *,
    model_id: str,
    columns: list[LatexModelColumn],
    outcome_aliases: Mapping[str, str] | None = None,
) -> list[str]:
    notes = performance_table_note(
        columns=columns,
        outcomes=ABSOLUTE_TOP_PERCENTILE_OUTCOMES,
        performance_type="absolute",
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
        r"\begin{minipage}{\textwidth}",
        r"\scriptsize",
        notes + pseudo_r_squared_note(columns),
        r"\end{minipage}",
        "",
        r"\end{table}",
    ]


def can_render_absolute_top_percentile_latex_table(
    models: dict[tuple[str, str], FittedRegressionModel],
    *,
    model_id: str = "m9",
) -> bool:
    return can_render_performance_latex_table(
        models,
        outcomes=ABSOLUTE_TOP_PERCENTILE_OUTCOMES,
        model_id=model_id,
    )
