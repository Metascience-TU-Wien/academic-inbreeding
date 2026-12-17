# Copyright © 2026 TU Wien

"""Render comparable tables and coefficient plots for M9 influence analyses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from acib.common.significance import SIGNIFICANCE_NOTE_LATEX, significance_code
from acib.constants import HAZEN_PERCENTILE, N_PUBLIC
from acib.mobility.constants import COAFFILIATION_PUBLICATION_SHARE
from acib.regression.config import RegressionOutputs
from acib.regression.constants import (
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_COAUTHORS_50,
)
from acib.regression.covariate.influence import (
    LEAVE_ONE_OUT,
    OUTCOME_ORDER,
    SINGLE_ADJUSTMENT,
)
from acib.regression.latex import latex_integer, latex_row, outcome_label
from acib.regression.presentation import (
    AME_SANDWICH_SE_NOTE,
    COAUTHOR_CORE_LABEL,
    VARIABLE_DEFINITIONS_NOTE,
)
from acib.regression.suite import RegressionSuiteResult
from acib.regression.transformations import (
    log10_description,
    log10_heading_label,
    log10_label,
    log10_notes,
    transformed_column,
)

SINGLE_COVARIATE_ATTENUATION_FILENAME = "single_covariate_attenuation.tex"
_MANUSCRIPT_ATTENUATION_NOTE = (
    r"For each model and outcome, reported are, from top to bottom, the regression coefficient "
    r"(Coef.) or average marginal effect (AME) for academic inbreeding, its standard error "
    r"in parentheses, and the signed attenuation (\%) relative to the unadjusted estimate. "
    r"OLS coefficients use HC3 heteroskedasticity-robust standard errors. "
    f"{AME_SANDWICH_SE_NOTE}"
    r"Estimators are ordinary least squares (OLS) and "
    r"negative binomial regression (NB). Each single-covariate model includes academic inbreeding "
    r"and the indicated covariate or covariate block; the fully adjusted model includes all "
    r"covariates. Attenuation is calculated as $100(1-\hat{\beta}_j/\hat{\beta}_0)$, where "
    r"$\hat{\beta}_0$ and $\hat{\beta}_j$ denote the unadjusted and adjusted estimates, "
    r"respectively. Negative values indicate a strengthening of the original association; "
    r"values above 100\% indicate a reversal of its direction. Attenuation is neither additive "
    r"nor interpretable as a causally explained proportion and is not reported for the unadjusted "
    r"model (---). All models use the same analytical sample. The outcomes are the mean weighted "
    r"percentile rank (mwPR), the proportions of publications in the top 10\%, 5\%, and 1\% of "
    r"citation impact (PP indicators), the number of publications (Publications), and the "
    r"corresponding fractional counts of highly cited publications (P indicators). mwPR "
    r"coefficients are expressed in percentile points, Publications AMEs in publication-count "
    r"units, and coefficients for log-transformed outcomes in transformed outcome units. "
    r"Variables marked $\log_{10}[1+x]$ use the base-10 logarithm of one plus their original "
    r"values, without rescaling. Standard errors and significance symbols refer to the regression "
    r"estimates, not to attenuation. "
)
_MANUSCRIPT_LABEL_WIDTH = "3.8cm"
_LOGGED_PREDICTOR_TERMS = (
    COAFFILIATION_PUBLICATION_SHARE,
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_COAUTHORS_50,
)
_UNSTABLE_ATTENUATION_MARKER = r"\textsuperscript{\ensuremath{\dagger}}"

_TITLES = {
    SINGLE_ADJUSTMENT: "Single-covariate adjustment",
    LEAVE_ONE_OUT: "Leave-one-covariate-out analysis",
}
_ATTENUATION_NOTE = (
    r"Signed attenuation is $100(1-\widehat{\beta}_j/\widehat{\beta}_{0})$, "
    r"where $\widehat{\beta}_{0}$ is the unadjusted association. It can be negative "
    r"or exceed 100\%. A dagger marks an unadjusted 95\% interval containing zero; "
    r"a dash indicates a numerically zero denominator. Attenuations are neither "
    r"additive nor causally explained proportions."
)
_INFERENCE_NOTE = (
    r"Cells report the academic-inbreeding OLS coefficient or Publications "
    r"negative-binomial average marginal effect, with standard errors in parentheses. "
    r"OLS coefficients use HC3 heteroskedasticity-robust standard errors. "
    f"{AME_SANDWICH_SE_NOTE}"
    r"Publications compares predicted counts; mwPR is in percentile points. "
    r"Log-transformed outcome effects are on their fitted scales. "
    f"{SIGNIFICANCE_NOTE_LATEX}"
)


def _column_label(result: RegressionSuiteResult, outcome: str, *, figure: bool = False) -> str:
    model = result.models[(outcome, "m9")]
    label = (
        log10_label(model.response_column, figure=True)
        if figure
        else log10_heading_label(model.response_column)
    )
    if label is not None:
        return label
    raw = outcome_label(outcome, result.outcome_aliases)
    return raw.replace(r"\%", "%") if figure else raw


def _coefficient_digits(outcome: str) -> int:
    return 2 if outcome in (HAZEN_PERCENTILE, N_PUBLIC) else 4


def _formatted_estimate(row: pd.Series, outcome: str) -> tuple[str, str, str]:
    digits = _coefficient_digits(outcome)
    p_value = row["p_value"]
    stars = significance_code(None if pd.isna(p_value) else float(p_value))
    superscript = rf"\textsuperscript{{{stars}}}" if stars else ""
    estimate = f"{row['estimate']:.{digits}f}"
    error = f"{row['std_error']:.{digits}f}"
    return estimate, error, superscript


def _coefficient_cell(row: pd.Series, outcome: str) -> str:
    estimate, error, superscript = _formatted_estimate(row, outcome)
    return rf"\shortstack[r]{{{estimate}{superscript}\\({error})}}"


def _attenuation_cell(row: pd.Series) -> str:
    if row["attenuation_status"] == "undefined":
        return "--"
    dagger = r"$^\dagger$" if row["attenuation_status"] == "unstable" else ""
    return f"{row['attenuation_pct']:.1f}{dagger}"


def _manuscript_adjustment_label(model_id: str, adjustment: str) -> str:
    if model_id == "m9":
        return "Fully adjusted"
    if model_id == "only_age":
        return "Academic age"
    if model_id == "only_coauthor_core":
        return rf"$\log_{{10}}[1+{{}}$ {COAUTHOR_CORE_LABEL}$]$ and majority coverage"
    label = adjustment.removesuffix(" only")
    if model_id in {"only_coaffiliation", "only_median_coauthors"}:
        return rf"$\log_{{10}}[1+{{}}$ {label}$]$"
    return label


def _manuscript_decimal(value: str, *, prefix: str = "", suffix: str = "") -> str:
    unsigned = value.removeprefix("-")
    if unsigned != value:
        prefix += r"\ensuremath{-}"
    whole, _, fraction = unsigned.partition(".")
    return f"{prefix}{whole} & {fraction}{suffix}"


def _manuscript_centered_cell(label: str) -> str:
    return rf"\multicolumn{{2}}{{c}}{{{label}}}"


def _manuscript_outcome_heading(outcome: str, aliases: Mapping[str, str]) -> str:
    label = outcome_label(outcome, aliases)
    if outcome not in {HAZEN_PERCENTILE, N_PUBLIC}:
        stacked = rf"\shortstack[c]{{\textbf{{log\textsubscript{{10}}[1 +}}\\\textbf{{{label}]}}}}"
        return _manuscript_centered_cell(stacked)
    return _manuscript_centered_cell(rf"\textbf{{{label}}}")


def _manuscript_attenuation_lines(
    row: pd.Series, outcome: str, *, reference: bool
) -> tuple[str, str, str]:
    estimate, error, superscript = _formatted_estimate(row, outcome)
    coefficient_line = _manuscript_decimal(estimate, suffix=superscript)
    error_line = _manuscript_decimal(error, prefix="(", suffix=")")
    if reference or row["attenuation_status"] == "undefined":
        attenuation_line = _manuscript_centered_cell(r"\textemdash")
    else:
        marker = _UNSTABLE_ATTENUATION_MARKER if row["attenuation_status"] == "unstable" else ""
        attenuation_line = _manuscript_decimal(
            f"{row['attenuation_pct']:.1f}", suffix=rf"\%{marker}"
        )
    return coefficient_line, error_line, attenuation_line


def single_covariate_attenuation_latex(
    effects: pd.DataFrame,
    *,
    transformations: Mapping[str, str],
    outcome_aliases: Mapping[str, str],
) -> str:
    r"""Render the manuscript's three-row model blocks using ``multirow``.

    :param effects: Full-precision influence records, possibly including the omission analysis.
    :param transformations: Transformations from the fitted regression profile.
    :param outcome_aliases: Outcome labels from the fitted regression profile.
    :return: Complete LaTeX table fragment.
    :raises ValueError: If the sample size or log10 profile is incompatible.
    """
    selected = effects.loc[effects["analysis"].eq(SINGLE_ADJUSTMENT)].sort_values(
        "display_order", kind="stable"
    )
    sizes = selected["n_obs"].unique()
    if len(sizes) != 1:
        raise ValueError("The single-adjustment table requires one common analytical sample size.")
    logged_terms = {*OUTCOME_ORDER} - {HAZEN_PERCENTILE, N_PUBLIC}
    logged_terms.update(_LOGGED_PREDICTOR_TERMS)
    if any(
        log10_description(transformed_column(term, transformations)) != "log10(1 + x)"
        for term in logged_terms
    ):
        raise ValueError("The manuscript table requires the plain log10 PP-and-P profile.")
    headings = [_manuscript_outcome_heading(o, outcome_aliases) for o in OUTCOME_ORDER]
    statuses = set(selected.loc[selected["model_id"].ne("unadjusted"), "attenuation_status"])
    caption = (
        "Associations between academic inbreeding and research performance after single-covariate "
        "and full adjustment, with attenuation relative to the unadjusted estimates "
        rf"(\(n={latex_integer(int(sizes[0]))}\))"
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        r"\label{tab:single_covariate_attenuation}",
        r"\renewcommand{\arraystretch}{1.00}",
        r"\setlength{\tabcolsep}{3.5pt}",
        "",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{",
        r"    @{}",
        rf"    >{{\raggedright\arraybackslash}}p{{{_MANUSCRIPT_LABEL_WIDTH}}}",
        r"    *{4}{r@{.}l}",
        r"    @{}p{1.05cm}@{}",
        r"    *{4}{r@{.}l}",
        r"    @{}",
        "}",
        r"\toprule",
        latex_row(
            [
                "",
                r"\multicolumn{8}{c}{\textbf{Relative citation impact}}",
                "",
                r"\multicolumn{8}{c}{\textbf{Absolute research performance}}",
            ]
        ).lstrip("\n"),
        r"\cmidrule(lr){2-9}\cmidrule(lr){11-18}",
        "",
        latex_row([r"\textbf{Adjustment}", *headings[:4], "", *headings[4:]]),
        r"\midrule",
        "",
    ]
    models = selected.groupby(["model_id", "display_order"], sort=False)
    for index, ((model_id, _), group) in enumerate(models):
        if model_id == "m9":
            lines.extend([r"\midrule", ""])
        elif index == 1:
            lines.extend([r"\addlinespace[8pt]", ""])
        elif index > 1:
            lines.extend([r"\addlinespace[4pt]", ""])
        adjustment = _manuscript_adjustment_label(str(model_id), str(group["adjustment"].iloc[0]))
        by_outcome = group.set_index("dependent_variable", verify_integrity=True)
        cells = [
            _manuscript_attenuation_lines(by_outcome.loc[o], o, reference=model_id == "unadjusted")
            for o in OUTCOME_ORDER
        ]
        estimate, error, attenuation = zip(*cells, strict=True)
        label = rf"\multirow{{3}}{{{_MANUSCRIPT_LABEL_WIDTH}}}{{{adjustment}}}"
        lines.extend(
            [
                latex_row([label, *estimate[:4], "", *estimate[4:]]),
                latex_row(["", *error[:4], "", *error[4:]]).lstrip("\n"),
                latex_row(["", *attenuation[:4], "", *attenuation[4:]]).lstrip("\n"),
            ]
        )
    note = _MANUSCRIPT_ATTENUATION_NOTE
    if "unstable" in statuses:
        note += "A dagger marks an unadjusted 95\\% confidence interval containing zero. "
    if "undefined" in statuses:
        note += "A dash in an adjusted row indicates a numerically zero denominator. "
    note += f"{SIGNIFICANCE_NOTE_LATEX} "
    estimators = [
        _manuscript_centered_cell("NB" if o == N_PUBLIC else "OLS") for o in OUTCOME_ORDER
    ]
    effect_types = [
        _manuscript_centered_cell("AME" if o == N_PUBLIC else "Coef.") for o in OUTCOME_ORDER
    ]
    lines.extend(
        [
            r"\midrule",
            "",
            latex_row(["Estimator", *estimators[:4], "", *estimators[4:]]),
            "",
            latex_row(["Effect", *effect_types[:4], "", *effect_types[4:]]),
            "",
            r"\bottomrule",
            r"\end{tabular}%",
            "}",
            "",
            r"\par\vspace{2mm}",
            r"\noindent\begin{minipage}{\textwidth}",
            r"\footnotesize",
            r"\textit{Notes.} " + note + VARIABLE_DEFINITIONS_NOTE,
            r"\end{minipage}",
            "",
            r"\end{table}",
        ]
    )
    return "\n".join(line.rstrip() for block in lines for line in block.split("\n")) + "\n"


def _table_body(
    result: RegressionSuiteResult, effects: pd.DataFrame, *, attenuation: bool = False
) -> list[str]:
    outcome_headings = [rf"\textbf{{{_column_label(result, o)}}}" for o in OUTCOME_ORDER]
    heading = latex_row([r"\textbf{Adjustment}", *outcome_headings])
    method = _attenuation_cell if attenuation else None
    lines = [r"\toprule", heading, r"\midrule"]
    for _, group in effects.groupby("display_order", sort=True):
        table_row = group.set_index("dependent_variable")
        adjustment = str(group["adjustment"].iloc[0])
        cells = [
            (
                method(table_row.loc[o])
                if method is not None
                else _coefficient_cell(table_row.loc[o], o)
            )
            for o in OUTCOME_ORDER
        ]
        lines.append(latex_row([adjustment, *cells]))
    return [*lines, r"\bottomrule"]


def _wrap_table(caption: str, label: str, bodies: list[tuple[str, list[str]]], note: str) -> str:
    """Render a resizable table with one or more aligned panels and a common note."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
    ]
    for title, body in bodies:
        if title:
            lines.extend([rf"\textbf{{{title}}}\par", r"\medskip"])
        lines.extend(
            [
                r"\resizebox{\linewidth}{!}{%",
                r"\begin{tabular}{@{}p{4.8cm}*{8}{r}@{}}",
                *body,
                r"\end{tabular}}",
                r"\par\medskip",
            ]
        )
    lines.extend(
        [
            r"\begin{minipage}{\linewidth}",
            r"\footnotesize",
            r"\textit{Notes.} " + note,
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_plots(
    result: RegressionSuiteResult, effects: pd.DataFrame, outputs: RegressionOutputs
) -> None:
    """Plot separate outcome scales with robust confidence intervals and a zero line."""
    for analysis, title in _TITLES.items():
        figure, axes = plt.subplots(4, 2, figsize=(12, 12), sharey=True)
        grid: Any = axes
        try:
            for position, outcome in enumerate(OUTCOME_ORDER):
                axis = grid.flat[position]
                rows = effects.loc[
                    effects["analysis"].eq(analysis) & effects["dependent_variable"].eq(outcome)
                ].sort_values("display_order")
                estimate = rows["estimate"].to_numpy(dtype=float)
                y = np.arange(len(estimate))
                axis.errorbar(
                    estimate,
                    y,
                    xerr=np.vstack((estimate - rows["conf_low"], rows["conf_high"] - estimate)),
                    fmt="o",
                    markersize=4,
                    color="#264766",
                    capsize=2,
                )
                axis.axvline(0, color="0.5", linestyle="--", linewidth=0.8)
                axis.set_title(_column_label(result, outcome, figure=True))
                axis.set_yticks(y, labels=rows["adjustment"])
                axis.tick_params(axis="y", labelleft=position % 2 == 0, labelsize=8)
                axis.grid(axis="x", alpha=0.18)
            grid.flat[0].invert_yaxis()
            figure.suptitle(title + ": academic inbreeding and 95% confidence intervals")
            figure.subplots_adjust(left=0.32, right=0.98, hspace=0.44, wspace=0.23)
            figure.savefig(outputs.plots_dir / f"{analysis}_coefficients.pdf")
        finally:
            plt.close(figure)


def write_influence_reports(
    result: RegressionSuiteResult, effects: pd.DataFrame, outputs: RegressionOutputs
) -> None:
    """Write the effect tables, both attenuation tables, and two plots.

    :param result: Fitted comparison suite, providing configuration-aware labels.
    :param effects: Ordered reportable contrasts and their uncertainty.
    :param outputs: Output paths for the isolated influence analysis.
    """
    outputs.latex_dir.mkdir(parents=True, exist_ok=True)
    outputs.plots_dir.mkdir(parents=True, exist_ok=True)
    note = (
        _INFERENCE_NOTE
        + " "
        + log10_notes({result.models[(o, "m9")].response_column for o in OUTCOME_ORDER})
    )
    note += f" All fits use the same {int(effects['n_obs'].iloc[0]):,} professors."
    panels = []
    for analysis, title in _TITLES.items():
        selected = effects.loc[effects["analysis"].eq(analysis)]
        table = _wrap_table(
            title + ": academic inbreeding and research performance",
            f"tab:covariate_influence_{analysis}",
            [("", _table_body(result, selected))],
            note,
        )
        (outputs.latex_dir / f"{analysis}.tex").write_text(table, encoding="utf-8")
        panels.append((title, _table_body(result, selected, attenuation=True)))
    attenuation = _wrap_table(
        "Attenuation of the unadjusted academic-inbreeding association",
        "tab:covariate_influence_attenuation",
        panels,
        _ATTENUATION_NOTE,
    )
    (outputs.latex_dir / "attenuation.tex").write_text(attenuation, encoding="utf-8")
    manuscript = single_covariate_attenuation_latex(
        effects,
        transformations=result.models[(HAZEN_PERCENTILE, "m9")].transformations,
        outcome_aliases=result.outcome_aliases,
    )
    (outputs.latex_dir / SINGLE_COVARIATE_ATTENUATION_FILENAME).write_text(
        manuscript, encoding="utf-8"
    )
    _write_plots(result, effects, outputs)
