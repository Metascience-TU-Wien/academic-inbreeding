# Copyright © 2026 TU Wien

"""Compute common-sample correlations and regression design diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement
from typing import Literal

import numpy as np
import pandas as pd

_CORRELATION_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class DesignDiagnostics:
    """Keep the intercept-inclusive rank, null-space relations, and predictor-level VIFs."""

    rank: int
    columns: int
    rank_tolerance: float
    dependencies: pd.DataFrame
    vifs: pd.DataFrame


def _finite_values(frame: pd.DataFrame) -> np.ndarray:
    values = frame.to_numpy(dtype=float)
    if len(frame) < 2 or not frame.columns.is_unique or not np.isfinite(values).all():
        raise ValueError(
            "A common sample of at least two finite rows and unique columns is required."
        )
    return values


def correlation_matrix(
    predictors: pd.DataFrame, *, method: Literal["pearson", "spearman"]
) -> pd.DataFrame:
    """Correlate the fixed cohort, leaving associations with constant columns undefined.

    :param predictors: Ordered finite predictor columns on identical rows.
    :param method: Pearson on values or Pearson on average ranks (Spearman).
    :return: Symmetric labeled matrix with unit diagonal for nonconstant columns.
    :raises ValueError: If rows are insufficient or any predictor value is missing or nonfinite.
    :raises ArithmeticError: If the matrix fails numerical validity checks.
    """
    values = _finite_values(predictors)
    active = np.any(values != values[0], axis=0)
    result = np.full((values.shape[1], values.shape[1]), np.nan)
    if active.any():
        x = predictors.iloc[:, active]
        if method == "spearman":
            x = x.rank(method="average")
        standardized = x.to_numpy(dtype=float, copy=True)
        standardized -= standardized.mean(axis=0)
        standardized /= np.linalg.norm(standardized, axis=0)
        corr = standardized.T @ standardized
        if (
            not np.isfinite(corr).all()
            or not np.allclose(corr, corr.T, atol=_CORRELATION_TOLERANCE, rtol=0)
            or not np.allclose(corr.diagonal(), 1, atol=_CORRELATION_TOLERANCE, rtol=0)
            or np.abs(corr).max() > 1 + _CORRELATION_TOLERANCE
        ):
            raise ArithmeticError(f"Invalid {method} correlation matrix.")
        corr = np.clip((corr + corr.T) / 2, -1, 1)
        np.fill_diagonal(corr, 1)
        result[np.ix_(active, active)] = corr
    return pd.DataFrame(result, index=predictors.columns, columns=predictors.columns)


def pairwise_correlations(matrix: pd.DataFrame) -> pd.DataFrame:
    """Return all unique pairs including the diagonal, in manuscript display order.

    :param matrix: Square labeled correlation matrix.
    :return: Pair identifiers, coefficients, and an explicit defined flag.
    """
    return pd.DataFrame.from_records(
        [
            {"variable_1": x, "variable_2": y, "correlation": r, "defined": pd.notna(r)}
            for x, y in combinations_with_replacement(matrix.columns, 2)
            for r in (matrix.at[x, y],)
        ]
    )


def design_diagnostics(predictors: pd.DataFrame, pearson: pd.DataFrame) -> DesignDiagnostics:
    """Calculate VIFs with an intercept, and identify numerical null-space relations.

    :param predictors: Actual design columns excluding the intercept.
    :param pearson: Pearson matrix for the same columns and sample.
    :return: Design rank and tolerance after column scaling, dependencies, and VIFs.
    :raises ValueError: If the cohort contains nonfinite or insufficient observations.
    """
    values = _finite_values(predictors)
    n, p = values.shape
    names = predictors.columns
    design = np.column_stack((np.ones(n), values))
    # Scaling (without centering) preserves rank while avoiding the units of
    # first publication year dominating the numerical rank threshold.
    norms = np.linalg.norm(design, axis=0)
    scales = np.where(norms > 0, norms, 1)
    normalized = design / scales
    _, singular, vh = np.linalg.svd(normalized, full_matrices=n < p + 1)
    tolerance = float(singular[0] * max(design.shape) * np.finfo(float).eps)
    rank = int(np.count_nonzero(singular > tolerance))
    relations = vh[rank:] / scales
    if len(relations):
        relations /= np.abs(relations).max(axis=1, keepdims=True)
    dependencies = pd.DataFrame(relations, columns=["Intercept", *names])
    dependencies.index.name = "dependency"

    # Centering the target and auxiliary predictors gives the same residual
    # sum of squares as fitting each auxiliary regression with an intercept.
    centered = values - values.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    active = np.any(values != values[0], axis=0)
    centered[:, active] /= norms[active]
    rows = []
    for i, name in enumerate(names):
        others = pearson.loc[name].drop(index=name).abs().dropna()
        if not active[i]:
            vif, tol, status = np.nan, np.nan, "constant_predictor"
        else:
            auxiliary = centered[:, active & (np.arange(p) != i)]
            target = centered[:, i]
            coef = np.linalg.lstsq(auxiliary, target, rcond=None)[0]
            residual = target - auxiliary @ coef
            tol = float(np.clip(residual @ residual, 0, 1))
            if np.linalg.norm(residual) <= max(n, p + 1) * np.finfo(float).eps:
                vif, tol, status = np.inf, 0.0, "linear_dependency"
            else:
                vif, status = 1 / tol, "defined"
        rows.append(
            {
                "variable": name,
                "vif": vif,
                "tolerance": tol,
                "max_abs_pearson": others.max(),
                "most_correlated_predictor": others.idxmax() if len(others) else None,
                "vif_above_5": bool(vif > 5),
                "vif_above_10": bool(vif > 10),
                "status": status,
            }
        )
    return DesignDiagnostics(rank, p + 1, tolerance, dependencies, pd.DataFrame(rows))
