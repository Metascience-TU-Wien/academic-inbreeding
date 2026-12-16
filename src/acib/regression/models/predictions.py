# Copyright © 2026 TU Wien

"""Compute linear predictions and contrasts for binary scenarios."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def average_predictions_for_binary_indicator(
    *,
    fit: Any,
    data: pd.DataFrame,
    variable: str,
) -> list[dict[str, Any]]:
    """
    Estimate average predictions after setting a binary variable to false and true.

    :param fit: Fitted statsmodels result object.
    :param data: Model-specific dataframe used for fitting.
    :param variable: Binary variable for the prediction scenarios.
    :return: Average-prediction rows for ``False`` and ``True`` scenarios.
    """
    if variable not in data.columns:
        return []
    return [
        average_prediction_row(fit=fit, data=data, variable=variable, value=value)
        for value in (False, True)
    ]


def average_prediction_row(
    *,
    fit: Any,
    data: pd.DataFrame,
    variable: str,
    value: bool,
) -> dict[str, Any]:
    """
    Estimate one average prediction scenario for a binary variable.

    :param fit: Fitted statsmodels result object.
    :param data: Model-specific dataframe used for fitting.
    :param variable: Binary variable for the prediction scenario.
    :param value: Scenario value assigned to the binary variable.
    :return: Average-prediction row with estimate, standard error, z-value, p-value,
    and confidence interval.
    """
    scenario = data.copy()
    scenario[variable] = value
    exog = design_matrix_for_fit(fit=fit, data=scenario)
    weights = np.asarray(exog).mean(axis=0)
    estimate, std_error = linear_combination_estimate(fit=fit, weights=weights)
    z_value = estimate / std_error if std_error else np.nan
    p_value = float(2 * stats.norm.sf(abs(z_value))) if np.isfinite(z_value) else np.nan
    return {
        variable: value,
        "estimate": estimate,
        "std_error": std_error,
        "z_value": z_value,
        "p_value": p_value,
        "conf_low": estimate - 1.96 * std_error,
        "conf_high": estimate + 1.96 * std_error,
    }


def average_comparison_for_binary_indicator(
    *,
    fit: Any,
    data: pd.DataFrame,
    variable: str,
) -> dict[str, Any] | None:
    """
    Estimate the average ``True - False`` comparison for a binary variable.

    :param fit: Fitted statsmodels result object.
    :param data: Model-specific dataframe used for fitting.
    :param variable: Binary variable used for the ``True - False`` comparison.
    :return: Average-comparison row, or ``None`` when the variable is unavailable.
    """
    if variable not in data.columns:
        return None
    false_data = data.copy()
    true_data = data.copy()
    false_data[variable] = False
    true_data[variable] = True
    false_weights = np.asarray(design_matrix_for_fit(fit=fit, data=false_data)).mean(axis=0)
    true_weights = np.asarray(design_matrix_for_fit(fit=fit, data=true_data)).mean(axis=0)
    estimate, std_error = linear_combination_estimate(fit=fit, weights=true_weights - false_weights)
    z_value = estimate / std_error if std_error else np.nan
    p_value = float(2 * stats.norm.sf(abs(z_value))) if np.isfinite(z_value) else np.nan
    return {
        "term": variable,
        "comparison": "True - False",
        "estimate": estimate,
        "std_error": std_error,
        "z_value": z_value,
        "p_value": p_value,
        "conf_low": estimate - 1.96 * std_error,
        "conf_high": estimate + 1.96 * std_error,
    }


def design_matrix_for_fit(*, fit: Any, data: pd.DataFrame) -> Any:
    """
    Recreate the fitted model's design matrix for scenario data.

    :param fit: Fitted statsmodels result object.
    :param data: Scenario dataframe.
    :return: Patsy design matrix aligned to the fitted model.
    """
    from patsy import build_design_matrices

    design_info = fit.model.data.design_info
    return build_design_matrices([design_info], data, return_type="dataframe")[0]


def linear_combination_estimate(*, fit: Any, weights: np.ndarray) -> tuple[float, float]:
    """
    Estimate a linear combination of fitted model parameters.

    :param fit: Fitted statsmodels result object.
    :param weights: Linear-combination weights over model parameters.
    :return: Estimate and standard error for the linear combination.
    """
    covariance = np.asarray(fit.cov_params())
    estimate = float(weights @ np.asarray(fit.params))
    variance = float(weights @ covariance @ weights.T)
    return estimate, float(np.sqrt(max(variance, 0)))
