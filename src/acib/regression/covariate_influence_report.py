# Copyright © 2026 TU Wien

"""Render comparable tables and coefficient plots for M9 influence analyses."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from acib.common.significance import SIGNIFICANCE_NOTE_LATEX, significance_code
from acib.constants import HAZEN_PERCENTILE, N_PUBLIC
from acib.regression.config import RegressionOutputs
from acib.regression.covariate_influence import (
    LEAVE_ONE_OUT,
    OUTCOME_ORDER,
    SINGLE_ADJUSTMENT,
)
from acib.regression.latex import latex_row, outcome_label
from acib.regression.suite import RegressionSuiteResult
from acib.regression.transformations import (
    log10_heading_label,
    log10_label,
    log10_notes,
)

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
    r"negative-binomial average marginal effect, with HC3 robust standard errors "
    r"in parentheses. Publications compares predicted counts; mwPR is in percentile points. "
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


def _coefficient_cell(row: pd.Series, outcome: str) -> str:
    digits = 2 if outcome in (HAZEN_PERCENTILE, N_PUBLIC) else 4
    p_value = row["p_value"]
    stars = significance_code(None if pd.isna(p_value) else float(p_value))
    superscript = rf"\textsuperscript{{{stars}}}" if stars else ""
    estimate = f"{row['estimate']:.{digits}f}"
    error = f"{row['std_error']:.{digits}f}"
    return rf"\shortstack[r]{{{estimate}{superscript}\\({error})}}"


def _attenuation_cell(row: pd.Series) -> str:
    if row["attenuation_status"] == "undefined":
        return "--"
    dagger = r"$^\dagger$" if row["attenuation_status"] == "unstable" else ""
    return f"{row['attenuation_pct']:.1f}{dagger}"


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
    """Write the two effect tables, a compact attenuation table, and two plots.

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
    _write_plots(result, effects, outputs)
