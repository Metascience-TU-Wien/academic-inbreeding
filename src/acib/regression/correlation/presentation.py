# Copyright © 2026 TU Wien

"""Render matrices with stable predictor numbering and configuration-aware labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from acib.constants import FIRST_YEAR
from acib.mobility.constants import (
    COAFFILIATION_PUBLICATION_SHARE,
    PUBLICATION_HISTORY_YEARS,
)
from acib.regression.constants import (
    ACADEMIC_TITLE_MODEL_TERM,
    COAUTHORS_50_REACHABLE,
    DOMESTIC_MOBILITY_SHARE,
    INBREEDING_COEFFICIENT_TERM,
    INTERNATIONAL_MOBILITY_SHARE,
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    LOG1P_N_COAUTHORS_50,
)
from acib.regression.fields import ASJC_FIELD_NAMES, ASJC_MAJOR_FIELDS
from acib.regression.latex import latex_field_label, latex_integer, latex_row
from acib.regression.plots.style import BACKGROUND_COLOR
from acib.regression.presentation import (
    ACADEMIC_INBREEDING_LABEL,
    COAFFILIATION_SHARE_LABEL,
    COAUTHOR_CORE_LABEL,
    COAUTHOR_COVERAGE_LABEL,
    DOMESTIC_MOBILITY_LABEL,
    INTERNATIONAL_MOBILITY_LABEL,
    MEDIAN_COAUTHORS_LABEL,
)
from acib.regression.transformations import log10_label

_COMPACT_PEARSON_NOTE = (
    r"Reported are unweighted, bivariate Pearson correlation coefficients \citep{Schober2018}, "
    r"calculated using the same analytical sample and variable definitions as in the fully "
    r"adjusted regression models. Co-affiliation share, median coauthors, and coauthor core size "
    r"are transformed using $\log_{10}[1+x]$, without rescaling. All other variables are "
    r"untransformed. Academic inbreeding and coauthor majority coverage are binary indicators "
    r"coded as 0 or 1. Academic-title indicators and ASJC field shares are omitted from this table."
)
_COMPACT_NOTE = (
    "Reported are pairwise {method} correlation coefficients calculated using the analytical "
    "sample and variable transformations of the comprehensive regression specification (M9). "
    "Academic inbreeding and coauthor majority coverage are binary indicators. Academic-title "
    "indicators and ASJC field shares are omitted from this compact matrix for readability but "
    "are included in the extended correlation analysis. A dash denotes an undefined correlation."
)
_EXTENDED_NOTE = (
    "Computed on one common M9 analytical sample. Omitted categories: {title} for academic title "
    "and {field} for ASJC field shares. A dash denotes an undefined correlation."
)
_PLAIN_LABELS = {
    INBREEDING_COEFFICIENT_TERM: ACADEMIC_INBREEDING_LABEL,
    PUBLICATION_HISTORY_YEARS: "Academic age",
    COAFFILIATION_PUBLICATION_SHARE: COAFFILIATION_SHARE_LABEL,
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION: rf"$\ln[1+\text{{{MEDIAN_COAUTHORS_LABEL}}}]$",
    LOG1P_N_COAUTHORS_50: rf"$\ln[1+\text{{{COAUTHOR_CORE_LABEL}}}]$",
    COAUTHORS_50_REACHABLE: COAUTHOR_COVERAGE_LABEL,
    DOMESTIC_MOBILITY_SHARE: f"{DOMESTIC_MOBILITY_LABEL} share",
    INTERNATIONAL_MOBILITY_SHARE: f"{INTERNATIONAL_MOBILITY_LABEL} share",
    FIRST_YEAR: "First publication year",
}
_PANEL_COLUMNS = 10
_FIGURE_DPI = 300
_FIELD_LABELS = {f"{key}_share": ASJC_MAJOR_FIELDS[code] for code, key in ASJC_FIELD_NAMES.items()}


def predictor_label(column: str, *, figure: bool = False) -> str:
    """Return a label for a fitted design column on its actual scale.

    :param column: Regression design identifier.
    :param figure: Use Matplotlib-compatible characters instead of LaTeX escapes.
    :return: Transformed or ordinary name for the predictor.
    """
    label = log10_label(column, figure=figure)
    if label is not None:
        return label
    title_prefix = f"{ACADEMIC_TITLE_MODEL_TERM}[T."
    if column.startswith(title_prefix):
        return column.removeprefix(title_prefix).removesuffix("]")
    label = _PLAIN_LABELS.get(column)
    if label is None:
        field = _FIELD_LABELS.get(column)
        label = "ASJC: " + (field.replace("&", r"\&") if field else latex_field_label(column))
    if figure and column == LOG1P_N_COAUTHORS_50:
        label = label.replace(COAUTHOR_CORE_LABEL, COAUTHOR_CORE_LABEL.replace("$", ""))
    return label.replace(r"\%", "%").replace(r"\&", "&") if figure else label


def _formatted(value: float) -> str:
    if not np.isfinite(value):
        return "--"
    return f"{value:.2f}" if abs(value) >= 0.005 else "0.00"


def correlation_latex(
    matrix: pd.DataFrame,
    *,
    method: str,
    observations: int,
    field_reference: str,
    title_reference: str | None = None,
) -> str:
    """Render the lower triangle in numbered column panels with identical row ordering.

    :param matrix: Compact or extended correlation matrix.
    :param method: Display name for the selected correlation measure.
    :param observations: Number of common analytical observations.
    :param field_reference: Omitted ASJC field identifier.
    :param title_reference: Omitted title; ``None`` denotes a compact matrix.
    :return: A LaTeX fragment using booktabs and graphicx.
    """
    compact = title_reference is None
    caption = (
        f"Pairwise {method} correlations among academic inbreeding and selected explanatory "
        f"variables (n = {observations:,})"
        if compact
        else f"Pairwise {method} correlations among the explanatory variables included in the "
        f"comprehensive regression specification (M9; title reference: {title_reference})"
    )
    note = (
        _COMPACT_NOTE.format(method=method)
        if compact
        else _EXTENDED_NOTE.format(title=title_reference, field=latex_field_label(field_reference))
    )
    if compact and method == "Pearson":
        caption = (
            "Pearson correlations among selected predictors used in the regression analyses "
            rf"(\(n={latex_integer(observations)}\))"
        )
        note = _COMPACT_PEARSON_NOTE
        if matrix.isna().to_numpy().any():
            note += " A dash denotes an undefined correlation."
    columns = matrix.columns.tolist()
    panels = []
    for start in range(0, len(columns), _PANEL_COLUMNS):
        end = min(start + _PANEL_COLUMNS, len(columns))
        subtitle = f" --- columns {start + 1}--{end}" if not compact else ""
        labels = (
            [r"\label{tab:correlation}"] if compact and method == "Pearson" and not start else []
        )
        panels.extend(
            [
                r"\begin{table}[p]" if not compact else r"\begin{table}[htbp]",
                r"\centering",
                rf"\caption{{{caption}{subtitle}}}",
                *labels,
                r"\scriptsize",
                r"\resizebox{\linewidth}{!}{%",
                rf"\begin{{tabular}}{{@{{}}l*{{{end - start}}}{{r}}@{{}}}}",
                r"\toprule",
                latex_row(["Variable", *(str(j + 1) for j in range(start, end))]),
                r"\midrule",
            ]
        )
        for i in range(start, len(columns)):
            cells = [_formatted(matrix.iat[i, j]) if j <= i else "" for j in range(start, end)]
            panels.append(latex_row([f"{i + 1}. {predictor_label(columns[i])}", *cells]))
        panels.extend(
            [
                r"\bottomrule",
                r"\end{tabular}}",
                r"\par\smallskip\begin{minipage}{\linewidth}",
                r"\footnotesize\textit{Notes.} " + note,
                r"\end{minipage}",
                r"\end{table}",
            ]
        )
    return "\n".join(panels) + "\n"


def write_correlation_heatmap(
    matrix: pd.DataFrame, path: Path, *, title: str, annotate: bool
) -> None:
    """Write PDF and 300 DPI PNG heatmaps on a fixed, zero-centered scale.

    :param matrix: Ordered correlation matrix to plot.
    :param path: Destination stem without extension.
    :param title: Measure, scope, and reference coding where applicable.
    :param annotate: Display numeric labels inside the cells.
    """
    extent = (10, 8) if annotate else (17, 15)
    fig, axis = plt.subplots(figsize=extent, facecolor=BACKGROUND_COLOR, layout="constrained")
    try:
        labels = [f"{i}. {predictor_label(col, figure=True)}" for i, col in enumerate(matrix, 1)]
        colormap = plt.get_cmap("RdBu_r").with_extremes(bad="#E6E6E6")
        image = axis.imshow(matrix, vmin=-1, vmax=1, cmap=colormap, interpolation="none")
        axis.set_xticks(np.arange(len(labels)), labels, rotation=90, fontsize=8)
        axis.set_yticks(np.arange(len(labels)), labels, fontsize=8)
        axis.set_title(title)
        fig.colorbar(image, ax=axis, label="Correlation", shrink=0.8)
        if annotate:
            for (i, j), value in np.ndenumerate(matrix.to_numpy()):
                color = "white" if abs(value) > 0.6 else "black"
                axis.text(j, i, _formatted(value), ha="center", va="center", color=color, size=9)
        fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(path.with_suffix(".png"), dpi=_FIGURE_DPI)
    finally:
        plt.close(fig)
