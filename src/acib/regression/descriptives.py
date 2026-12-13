# Copyright © 2026 TU Wien

"""Descriptive-statistics LaTeX report for the regression analytical sample."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from acib.constants import (
    ABSOLUTE_P_TOP_1,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_10,
    ACADEMIC_AGE,
    FIRST_YEAR,
    HAZEN_PERCENTILE,
    N_PUBLIC,
    PP_TOP_1,
    PP_TOP_5,
    PP_TOP_10,
)
from acib.mobility.constants import (
    COAFFILIATION_PUBLICATION_SHARE,
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_AUTHOR_AWAY_YEARS_ABROAD,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    PUBLICATION_HISTORY_YEARS,
)
from acib.regression.constants import (
    ABSOLUTE_PERFORMANCE_OUTCOMES,
    COAUTHORS_50_REACHABLE,
    DOMESTIC_MOBILITY_SHARE,
    IMPACT_PUBLICATION_YEAR_RANGE,
    INTERNATIONAL_MOBILITY_SHARE,
    MOBILITY_SHARE_TERMS,
    N_COAUTHORS_50,
)
from acib.regression.data import model_frame
from acib.regression.model import FittedRegressionModel
from acib.regression.presentation import (
    COAFFILIATION_SHARE_LABEL,
    COAUTHOR_CORE_LABEL,
    COAUTHOR_COVERAGE_LABEL,
    DOMESTIC_MOBILITY_LABEL,
    INTERNATIONAL_MOBILITY_LABEL,
    MEDIAN_COAUTHORS_LABEL,
    VARIABLE_DEFINITIONS_NOTE,
)

LATEX_ROW_END = r"\\"


@dataclass(frozen=True, slots=True)
class ContinuousVariable:
    """Describe a continuous table row and its displayed scale."""

    column: str
    label: str
    scale: float = 1.0
    digits: int = 2
    mean_sd_digits: int | None = None
    range_digits: int | None = None


DESCRIPTIVE_OUTCOME_VARIABLES = (
    ContinuousVariable(HAZEN_PERCENTILE, "mwPR", digits=1),
    ContinuousVariable(PP_TOP_10, r"PP(top 10\%) (\%)", 100.0, 1),
    ContinuousVariable(PP_TOP_5, r"PP(top 5\%) (\%)", 100.0, 1),
    ContinuousVariable(PP_TOP_1, r"PP(top 1\%) (\%)", 100.0, 1),
)
DESCRIPTIVE_ABSOLUTE_OUTCOME_VARIABLES = (
    ContinuousVariable(N_PUBLIC, "Publications", digits=0),
    ContinuousVariable(ABSOLUTE_P_TOP_10, r"P(top 10\%)", digits=1),
    ContinuousVariable(ABSOLUTE_P_TOP_5, r"P(top 5\%)", digits=1),
    ContinuousVariable(ABSOLUTE_P_TOP_1, r"P(top 1\%)", digits=1),
)
DESCRIPTIVE_EXPLANATORY_VARIABLES = (
    ContinuousVariable(
        COAFFILIATION_PUBLICATION_SHARE,
        rf"{COAFFILIATION_SHARE_LABEL} (\%)",
        100.0,
        1,
    ),
    ContinuousVariable(
        MEDIAN_COAUTHORS_PER_PUBLICATION,
        MEDIAN_COAUTHORS_LABEL,
    ),
    ContinuousVariable(N_COAUTHORS_50, COAUTHOR_CORE_LABEL, digits=0, mean_sd_digits=1),
    ContinuousVariable(
        N_AUTHOR_AWAY_YEARS_DOMESTIC,
        f"{DOMESTIC_MOBILITY_LABEL} (years)",
        digits=0,
        mean_sd_digits=1,
    ),
    ContinuousVariable(
        N_AUTHOR_AWAY_YEARS_ABROAD,
        f"{INTERNATIONAL_MOBILITY_LABEL} (years)",
        digits=0,
        mean_sd_digits=1,
    ),
    ContinuousVariable(DOMESTIC_MOBILITY_SHARE, rf"{DOMESTIC_MOBILITY_LABEL} share (\%)", 100.0, 1),
    ContinuousVariable(
        INTERNATIONAL_MOBILITY_SHARE, rf"{INTERNATIONAL_MOBILITY_LABEL} share (\%)", 100.0, 1
    ),
    ContinuousVariable(FIRST_YEAR, "First publication year", digits=0),
)
TITLE_ORDER = ("Full Prof.", "Ao. Prof.", "Ass. Prof.", "FH-Prof.", "FH-Ass. Prof.")


def descriptive_statistics_sample(
    *,
    data: pd.DataFrame,
    models: dict[tuple[str, str], FittedRegressionModel] | None,
    model_id: str,
    absolute_performance_outcomes: tuple[str, ...] = ABSOLUTE_PERFORMANCE_OUTCOMES,
) -> pd.DataFrame:
    """Use complete selected-model cases for a common comparison sample.

    :param data: Prepared input frame.
    :param models: Fitted suite models, if available.
    :param model_id: Model identifier defining the analytical cases.
    :param absolute_performance_outcomes: Absolute outcome columns in scope.
    :return: Input rows complete for all eligible selected-model outcomes.
    """
    if not models:
        return data.copy()
    outcomes = {item.column for item in DESCRIPTIVE_OUTCOME_VARIABLES} | set(
        absolute_performance_outcomes
    )
    frames = [
        model.model_data
        for (outcome, key), model in models.items()
        if key == model_id and outcome in outcomes
    ]
    if not frames:
        return data.copy()
    index = frames[0].index
    for frame in frames[1:]:
        index = index.intersection(frame.index)
    return data.loc[index].copy()


def descriptive_statistics_latex_table(
    data: pd.DataFrame,
    *,
    models: dict[tuple[str, str], FittedRegressionModel] | None = None,
    model_id: str = "m9",
    absolute_performance_outcomes: tuple[str, ...] = ABSOLUTE_PERFORMANCE_OUTCOMES,
) -> str:
    """Render descriptive statistics by academic-inbreeding status.

    :param data: Prepared regression data.
    :param models: Optional fitted models used to determine the analytical sample.
    :param model_id: Model identifying complete analytical cases.
    :param absolute_performance_outcomes: Absolute outcome columns to render.
    :return: Complete LaTeX table source.
    """
    sample = descriptive_statistics_sample(
        data=data,
        models=models,
        model_id=model_id,
        absolute_performance_outcomes=absolute_performance_outcomes,
    )
    if {PUBLICATION_HISTORY_YEARS, N_AUTHOR_AWAY_YEARS_DOMESTIC, N_AUTHOR_AWAY_YEARS_ABROAD} <= set(
        sample.columns
    ):
        shares = model_frame(sample, formula=" + ".join(MOBILITY_SHARE_TERMS), drop_missing=False)
        for column in MOBILITY_SHARE_TERMS:
            sample[column] = shares[column]
    non_inbred, inbred = group_sample(sample, False), group_sample(sample, True)
    age_column = PUBLICATION_HISTORY_YEARS if PUBLICATION_HISTORY_YEARS in sample else ACADEMIC_AGE
    covariates = (
        ContinuousVariable(age_column, "Academic age (years)", digits=0),
        *DESCRIPTIVE_EXPLANATORY_VARIABLES,
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            rf"\caption{{Descriptive statistics of the professor-level analytical "
            rf"sample by academic inbreeding status (\(n={latex_count(len(sample))}\))}}"
        ),
        r"\label{tab:descriptive_statistics}",
        "",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\setlength{\tabcolsep}{3.2pt}",
        "",
        r"\begin{tabularx}{\textwidth}{",
        r"    @{}",
        r"    >{\raggedright\arraybackslash}X",
        r"    *{8}{>{\raggedleft\arraybackslash}p{0.07\textwidth}}",
        r"    @{}",
        "}",
        r"\toprule",
        r"\textbf{Variable}",
        r"& \multicolumn{4}{c}{\textbf{Non-inbred}}",
        rf"& \multicolumn{{4}}{{c}}{{\textbf{{Inbred}}}} {LATEX_ROW_END}",
        "",
        r"& \textbf{Mean} & \textbf{SD} & \textbf{Min} & \textbf{Max}",
        r"& \textbf{Mean} & \textbf{SD} & \textbf{Min} & \textbf{Max} \\",
        "",
        r"\midrule",
        "",
        grouped_value_row(
            r"Professors, \(n\)",
            format_integer(len(non_inbred)),
            format_integer(len(inbred)),
        ),
    ]
    has_coverage = COAUTHORS_50_REACHABLE in sample
    sections = (
        ("Relative citation-impact indicators", DESCRIPTIVE_OUTCOME_VARIABLES),
        (
            "Absolute publication-output indicators",
            tuple(
                variable
                for variable in DESCRIPTIVE_ABSOLUTE_OUTCOME_VARIABLES
                if variable.column in absolute_performance_outcomes
            ),
        ),
        ("Covariates", covariates),
    )
    for heading, section_variables in sections:
        available = tuple(variable for variable in section_variables if variable.column in sample)
        if not available and not (heading == "Covariates" and has_coverage):
            continue
        lines.extend(
            [
                "",
                r"\addlinespace[4pt]",
                rf"\multicolumn{{9}}{{@{{}}l}}{{\textbf{{{heading}}}}} \\[2pt]",
            ]
        )
        for index, variable in enumerate(available):
            left = " & ".join(format_continuous_stats(non_inbred[variable.column], variable))
            right = " & ".join(format_continuous_stats(inbred[variable.column], variable))
            row_end = r"\\[3pt]" if index < len(available) - 1 else LATEX_ROW_END
            lines.extend(["", variable.label, f"& {left}", f"& {right} {row_end}"])
    if has_coverage:
        lines.extend(
            [
                "",
                r"\addlinespace[4pt]",
                "",
                grouped_value_row(
                    rf"{COAUTHOR_COVERAGE_LABEL}, \(n\) (\%)",
                    _format_majority_coverage(non_inbred[COAUTHORS_50_REACHABLE]),
                    _format_majority_coverage(inbred[COAUTHORS_50_REACHABLE]),
                ),
            ]
        )
    if "title" in sample:
        lines.extend(
            [
                "",
                r"\addlinespace[4pt]",
                "",
                grouped_value_row(r"Academic title, \(n\) (\%)", "", "", row_end=r"\\[2pt]"),
            ]
        )
        titles = [title for title in TITLE_ORDER if (sample["title"] == title).any()]
        titles.extend(
            sorted(title for title in sample.title.dropna().unique() if title not in TITLE_ORDER)
        )
        for title in titles:
            escaped_title = latex_escape(title).replace(". ", r".\ ")
            lines.extend(
                [
                    "",
                    grouped_value_row(
                        rf"\quad {escaped_title}",
                        format_count_percent(non_inbred, title),
                        format_count_percent(inbred, title),
                    ),
                ]
            )
    lines.extend(
        [
            "",
            r"\bottomrule",
            r"\end{tabularx}",
            "",
            r"\vspace{2mm}",
            "",
            r"\begin{minipage}{\textwidth}",
            r"\footnotesize",
            r"\textit{Notes.}",
            *_descriptive_notes(sample),
            r"\end{minipage}",
            "",
            r"\end{table}",
        ]
    )
    return "\n".join(lines)


def _descriptive_notes(sample: pd.DataFrame) -> list[str]:
    """Describe the displayed measures, scales, and categorical denominators.

    :param sample: Analytical data with the measures available for display.
    :return: LaTeX note sentences.
    """
    note_parts = [
        (
            "Numerical variables are summarized by mean, standard deviation (SD), minimum, and "
            "maximum; categorical variables are summarized by counts and percentages."
        )
    ]
    if HAZEN_PERCENTILE in sample:
        note_parts.append(
            "The mean weighted Hazen percentile rank (mwPR) is reported in percentile points."
        )
    if any(column in sample for column in (PP_TOP_10, PP_TOP_5, PP_TOP_1)):
        note_parts.append(
            r"PP(top 10\%), PP(top 5\%), PP(top 1\%), and the co-affiliation share are "
            "reported as percentages."
        )
    if N_PUBLIC in sample:
        note_parts.append(
            "Publications denotes the total number of publications in the complete observed "
            "publication history."
        )
    has_fractional_counts = any(
        column in sample for column in (ABSOLUTE_P_TOP_10, ABSOLUTE_P_TOP_5, ABSOLUTE_P_TOP_1)
    )
    has_relative_indicators = any(
        variable.column in sample for variable in DESCRIPTIVE_OUTCOME_VARIABLES
    )
    if has_fractional_counts or has_relative_indicators:
        start_year, end_year = IMPACT_PUBLICATION_YEAR_RANGE
        note_parts.append(
            "All citation-impact indicators are based on publications with available "
            f"citation-impact data ({start_year}--{end_year})."
        )
    if has_fractional_counts:
        note_parts.append(
            r"P(top 10\%), P(top 5\%), and P(top 1\%) are fractional counts obtained by "
            "summing the corresponding publication-level fractional indicators."
        )
    if N_COAUTHORS_50 in sample:
        note_parts.append(
            "A coauthor core size of zero indicates that majority coverage is unattainable."
        )
    if COAUTHORS_50_REACHABLE in sample:
        note_parts.append(
            "Coauthor majority coverage is reported as the count and percentage of professors "
            "for whom majority coverage is attainable, among those with a nonmissing indicator "
            "in each group."
        )
    if "title" in sample:
        note_parts.append(
            r"Full Prof. is the reference category for academic title; academic-title "
            r"abbreviations are defined in Table~\ref{tab:prof_titles}."
        )
    note_parts.append(VARIABLE_DEFINITIONS_NOTE)
    return note_parts


def group_sample(sample: pd.DataFrame, is_inbred: bool) -> pd.DataFrame:
    """Select one inbreeding group, returning empty when unavailable."""
    if "is_inbred" not in sample:
        return sample.iloc[0:0]
    return sample.loc[sample.is_inbred.map(normalize_bool) == is_inbred]


def normalize_bool(value: Any) -> bool | None:
    """Parse the boolean spellings used by regression input data."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().casefold()
    return True if text in {"true", "1", "yes"} else False if text in {"false", "0", "no"} else None


def format_continuous_stats(series: pd.Series, variable: ContinuousVariable) -> list[str]:
    """Format mean, sample SD, minimum, and maximum for one variable."""
    values = pd.to_numeric(series, errors="coerce").dropna() * variable.scale
    if values.empty:
        return ["--"] * 4
    digits = variable.mean_sd_digits if variable.mean_sd_digits is not None else variable.digits
    range_digits = variable.range_digits if variable.range_digits is not None else variable.digits
    return [
        format_number(values.mean(), digits),
        format_number(values.std(), digits) if len(values) > 1 else "--",
        format_number(values.min(), range_digits),
        format_number(values.max(), range_digits),
    ]


def format_count_percent(sample: pd.DataFrame, title: str) -> str:
    """Format the count and within-group percentage for an academic title."""
    count = int((sample.title == title).sum()) if not sample.empty and "title" in sample else 0
    return (
        f"{format_integer(count)} ({format_number(count / len(sample) * 100, 1)})"
        if len(sample)
        else "0 (0.0)"
    )


def _format_majority_coverage(series: pd.Series) -> str:
    """Format the count and percentage with coverage among observed binary values."""
    values = pd.to_numeric(series, errors="coerce")
    values = values[values.isin((0, 1))]
    if values.empty:
        return "--"
    count = int(values.eq(1).sum())
    return f"{format_integer(count)} ({format_number(count / len(values) * 100, 1)})"


def grouped_value_row(
    label: str,
    non_inbred_value: str,
    inbred_value: str,
    *,
    row_end: str = LATEX_ROW_END,
) -> str:
    """Render values spanning each four-column inbreeding group."""
    return (
        f"{label}\n& \\multicolumn{{4}}{{l}}{{{non_inbred_value}}}\n"
        f"& \\multicolumn{{4}}{{l}}{{{inbred_value}}} {row_end}"
    )


def format_number(value: float, digits: int) -> str:
    """Format a number with the configured decimal precision."""
    text = f"{value:.{digits}f}"
    return text.rstrip("0").rstrip(".") if digits == 0 and "." in text else text


def format_integer(value: int) -> str:
    """Format an integer with thousands separators."""
    return f"{value:,}"


def latex_count(value: int) -> str:
    """Format a count using LaTeX-safe thousands separators."""
    return format_integer(value).replace(",", r"{,}")


def latex_escape(value: object) -> str:
    """Escape ampersand and percent characters in LaTeX text."""
    return str(value).replace("&", r"\&").replace("%", r"\%")
