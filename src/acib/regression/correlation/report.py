# Copyright © 2026 TU Wien

"""Publish regression-design correlations, variance inflation, and context summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pandas as pd

from acib.regression.build import write_table
from acib.regression.config import RegressionConfig
from acib.regression.constants import (
    ACADEMIC_TITLE_MODEL_TERM,
    INBREEDING_COEFFICIENT_TERM,
)
from acib.regression.correlation.analysis import MODEL_ID, CorrelationDesign
from acib.regression.correlation.diagnostics import (
    DesignDiagnostics,
    correlation_matrix,
    design_diagnostics,
    pairwise_correlations,
)
from acib.regression.correlation.influence import (
    INFLUENCE_LINK_FILENAME,
    link_covariate_influence,
)
from acib.regression.correlation.presentation import (
    correlation_latex,
    predictor_label,
    write_correlation_heatmap,
)
from acib.regression.fields import field_share_columns
from acib.regression.latex import TITLE_REFERENCE, latex_field_label

_METHODS: tuple[Literal["pearson", "spearman"], ...] = ("pearson", "spearman")
_PAIR_KEYS = ["variable_1", "variable_2"]
_RAW_FILENAME = "correlation_raw_vs_transformed.csv"
_LONG_FILENAME = "correlation_pairwise_long.csv"
_VIF_FILENAME = "variance_inflation_factors.csv"
_DEPENDENCIES_FILENAME = "design_linear_dependencies.csv"
_METADATA_FILENAME = "analysis_metadata.json"
_SUMMARY_FILENAME = "diagnostics_summary.md"
_VARIABLES_FILENAME = "correlation_variables.csv"


def _anchor_rows(fitted: pd.DataFrame, anchor: str) -> str:
    pairs = fitted.loc[anchor].drop(index=anchor).dropna()
    strongest = pairs.loc[pairs.abs().sort_values(ascending=False, kind="stable").index].head(5)
    return ", ".join(f"`{other}` ({r:+.3f})" for other, r in strongest.items()) or "none defined"


def _summary(
    *,
    design: CorrelationDesign,
    pearson: pd.DataFrame,
    diagnostics: DesignDiagnostics,
    scales: pd.DataFrame,
    influence: pd.DataFrame | None,
    influence_status: str,
) -> str:
    """Report signed extrema, instability diagnostics, and descriptive influence context."""
    pairs = pairwise_correlations(pearson)
    off_diagonal = pairs.loc[pairs["variable_1"].ne(pairs["variable_2"]) & pairs["defined"]]
    changed = scales.loc[scales["variable_1"].ne(scales["variable_2"]), "difference"].abs().dropna()
    flags = diagnostics.vifs
    constants = flags.loc[flags["status"].eq("constant_predictor"), "variable"].tolist()
    undefined = int((~pairs["defined"]).sum())
    lines = [
        "# M9 explanatory-variable diagnostics",
        "",
        f"- Common sample: {len(design.fitted):,} professors.",
        (
            f"- Manuscript extended matrices use {TITLE_REFERENCE} as the title reference. "
            f"Internal matrices, raw comparisons, and VIFs use {design.fitted_title_reference}."
        ),
        f"- Omitted ASJC field: {latex_field_label(design.field_reference)}.",
        "- Statistics below use the fitted design unless stated otherwise.",
        "",
        "## Pairwise associations and scale sensitivity",
        "",
    ]
    for sign, subset, reducer in (
        ("positive", off_diagonal.loc[off_diagonal["correlation"].gt(0)], "idxmax"),
        ("negative", off_diagonal.loc[off_diagonal["correlation"].lt(0)], "idxmin"),
    ):
        if not subset.empty:
            row = subset.loc[getattr(subset["correlation"], reducer)()]
            lines.append(
                f"- Strongest {sign}: `{row['variable_1']}` and `{row['variable_2']}` "
                f"({row['correlation']:+.3f})."
            )
    _, age, coaffiliation, median, core, coverage, domestic, international, first_year = (
        design.compact
    )
    correlations_to_check = (
        (age, first_year),
        (coaffiliation, international),
        (domestic, international),
        (median, core),
        (core, coverage),
    )
    lines += [
        (
            "- Strongest correlations with inbreeding: "
            f"{_anchor_rows(pearson, INBREEDING_COEFFICIENT_TERM)}."
        ),
        (
            f"- Strongest correlations with international mobility: "
            f"{_anchor_rows(pearson, international)}."
        ),
        *(f"- `{x}` and `{y}`: {pearson.at[x, y]:+.3f}." for x, y in correlations_to_check),
    ]
    for label, columns in (
        ("ASJC", field_share_columns(pearson)),
        ("title dummy", [name for name in pearson if name.startswith(ACADEMIC_TITLE_MODEL_TERM)]),
    ):
        within = off_diagonal.loc[
            off_diagonal["variable_1"].isin(columns) & off_diagonal["variable_2"].isin(columns)
        ]
        if not within.empty:
            row = within.loc[within["correlation"].abs().idxmax()]
            lines.append(
                f"- Largest within-{label} association: `{row['variable_1']}` and "
                f"`{row['variable_2']}` ({row['correlation']:+.3f})."
            )
    lines += [
        (
            "- Raw comparison replaces only the three co-affiliation and coauthor columns; "
            "all other values are unchanged."
        ),
    ]
    if not changed.empty:
        row = scales.loc[changed.idxmax()]
        lines.append(
            f"- Largest raw-to-fitted change: `{row['variable_1']}` and `{row['variable_2']}` "
            f"({row['pearson_raw']:+.3f} to {row['pearson_fitted']:+.3f})."
        )
    lines += [
        "",
        "## Joint design and VIF",
        "",
        (
            f"- Intercept-inclusive scaled rank: {diagnostics.rank} of {diagnostics.columns}. "
            "The rank tolerance and any null-space relations are recorded separately."
        ),
        (
            f"- VIF >5: {flags['vif_above_5'].sum()}; VIF >10: {flags['vif_above_10'].sum()}. "
            "These thresholds are diagnostic, not exclusion rules."
        ),
        (
            f"- Constant columns: {', '.join(constants) or 'none'}; "
            f"undefined Pearson entries (unique pairs, including diagonal): {undefined}."
        ),
        (
            "- Majority coverage and coauthor core size use the same threshold: when the threshold "
            "is unattainable, coverage is zero and the core size is recorded as zero. "
            "Their relationship is partly structural, not an independent association."
        ),
        (
            "- ASJC shares are compositional, and title indicators are mutually exclusive. "
            "Their pairwise correlations and VIFs depend on the omitted categories."
        ),
    ]
    for _, row in flags.nlargest(5, "vif").dropna(subset=["vif"]).iterrows():
        lines.append(f"- `{row['variable']}`: VIF {row['vif']:.2f}.")
    lines.extend(["", "## Covariate-influence comparison", "", influence_status])
    if influence is not None:
        signals = influence.loc[
            influence["single_rank"].le(3)
            & influence["attenuation_pct"].ge(25)
            & influence["omission_rank"].ge(5)
        ]
        lines += [
            "",
            (
                "Descriptive screen: top-three stable single-adjustment attenuation of at least "
                "25%, but omission ranked fifth or lower by absolute change from M9. "
                "This is not an inference test or a common effect-size threshold."
            ),
        ]
        for adjustment, group in signals.groupby("adjustment", sort=False):
            example = group.iloc[0]
            r = example["pearson"]
            detail = (
                f"strongest external pair `{example['block_predictor']}` / "
                f"`{example['strongest_other_adjusting_predictor']}` ({r:+.3f})"
                if pd.notna(r)
                else "no defined external correlation"
            )
            lines.append(f"- {adjustment}: {len(group)} outcomes; {detail}.")
        if signals.empty:
            lines.append("- No adjustment/outcome pairs met this screen.")
    lines += [
        "",
        (
            "Pairwise predictor correlation, attenuation relative to unadjusted, a signed "
            "leave-one-out difference, and joint variance inflation answer different questions. "
            "None establishes causal mediation or additive contributions."
        ),
    ]
    return "\n".join(lines) + "\n"


def write_correlation_reports(
    design: CorrelationDesign,
    config: RegressionConfig,
    *,
    config_path: str | Path,
    input_digest: str,
) -> None:
    """Write all matrix variants, the diagnostic CSVs, and standalone report fragments.

    :param design: Checked M9 designs and title-reference metadata.
    :param config: Regression stage with canonical supplement output paths.
    :param config_path: Selected shared pipeline TOML.
    :param input_digest: SHA-256 of the canonical input used to fit M9.
    """
    outputs = config.outputs.correlation_analysis
    n = len(design.fitted)
    compact_columns = list(design.compact)
    matrices = {
        method: {
            "compact": correlation_matrix(design.fitted[compact_columns], method=method),
            "full": correlation_matrix(design.manuscript, method=method),
            "full_fitted": correlation_matrix(design.fitted, method=method),
        }
        for method in _METHODS
    }
    fitted_pearson = matrices["pearson"]["full_fitted"]
    raw_pearson = correlation_matrix(design.raw, method="pearson")
    diagnostics = design_diagnostics(design.fitted, fitted_pearson)
    raw_pairs = pairwise_correlations(raw_pearson).rename(
        columns={"correlation": "pearson_raw", "defined": "raw_defined"}
    )
    fitted_pairs = pairwise_correlations(fitted_pearson).rename(
        columns={"correlation": "pearson_fitted", "defined": "fitted_defined"}
    )
    scales = raw_pairs.merge(fitted_pairs, on=_PAIR_KEYS, validate="one_to_one", sort=False)
    scales["difference"] = scales["pearson_fitted"] - scales["pearson_raw"]
    influence, status = link_covariate_influence(
        design, fitted_pearson, config.outputs.covariate_influence, input_digest=input_digest
    )
    references = {
        "compact": None,
        "full": TITLE_REFERENCE,
        "full_fitted": design.fitted_title_reference,
    }

    outputs.directory.mkdir(parents=True, exist_ok=False)
    outputs.latex_dir.mkdir()
    outputs.plots_dir.mkdir()
    long_pairs: list[pd.DataFrame] = []
    variables: list[dict[str, object]] = []
    for method, variants in matrices.items():
        for scope, matrix in variants.items():
            stem = f"correlation_{method}_{scope}"
            reference = references[scope]
            write_table(
                matrix.rename_axis("variable").reset_index(), outputs.directory / f"{stem}.csv"
            )
            long_pairs.append(
                pairwise_correlations(matrix).assign(
                    method=method,
                    scope=scope,
                    title_reference=reference,
                    n_obs=n,
                )
            )
            if method == "pearson":
                variables.extend(
                    {
                        "scope": scope,
                        "position": i,
                        "variable": name,
                        "label": predictor_label(name),
                        "title_reference": reference,
                        "constant": bool(pd.isna(matrix.at[name, name])),
                    }
                    for i, name in enumerate(matrix, start=1)
                )
            if scope != "full_fitted":
                (outputs.latex_dir / f"{stem}.tex").write_text(
                    correlation_latex(
                        matrix,
                        method=method.title(),
                        observations=n,
                        title_reference=reference,
                        field_reference=design.field_reference,
                    ),
                    encoding="utf-8",
                )
            if scope == "compact" or (method == "pearson" and scope == "full"):
                caption = f"{method.title()} correlations — M9"
                if reference is not None:
                    caption += f" (title reference: {reference})"
                write_correlation_heatmap(
                    matrix,
                    outputs.plots_dir / f"correlation_heatmap_{method}_{scope}",
                    title=caption,
                    annotate=scope == "compact",
                )
    write_table(pd.concat(long_pairs, ignore_index=True), outputs.directory / _LONG_FILENAME)
    write_table(pd.DataFrame(variables), outputs.directory / _VARIABLES_FILENAME)
    write_table(
        scales.assign(n_obs=n, title_reference=design.fitted_title_reference),
        outputs.directory / _RAW_FILENAME,
    )
    write_table(
        diagnostics.vifs.assign(title_reference=design.fitted_title_reference, n_obs=n),
        outputs.directory / _VIF_FILENAME,
    )
    write_table(diagnostics.dependencies.reset_index(), outputs.directory / _DEPENDENCIES_FILENAME)
    if influence is not None:
        write_table(
            influence.assign(title_reference=design.fitted_title_reference, n_obs=n),
            outputs.directory / INFLUENCE_LINK_FILENAME,
        )
    (outputs.directory / _SUMMARY_FILENAME).write_text(
        _summary(
            design=design,
            pearson=fitted_pearson,
            diagnostics=diagnostics,
            scales=scales,
            influence=influence,
            influence_status=status,
        ),
        encoding="utf-8",
    )
    (outputs.directory / _METADATA_FILENAME).write_text(
        json.dumps(
            {
                "config_path": str(config_path),
                "regression_input": str(config.outputs.regression_input),
                "regression_input_sha256": input_digest,
                "model_id": MODEL_ID,
                "fitted_formula": design.fit.formula,
                "observations": n,
                "title_reference_by_scope": references,
                "field_reference": design.field_reference,
                "design_rank_including_intercept": diagnostics.rank,
                "design_columns_including_intercept": diagnostics.columns,
                "scaled_design_rank_tolerance": diagnostics.rank_tolerance,
                "covariate_influence_comparison": status,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
