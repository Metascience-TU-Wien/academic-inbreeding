# Copyright © 2026 TU Wien

"""Extract coefficient and fit-statistic rows from fitted regressions."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from acib.regression.models.fit_quality import (
    PSEUDO_R_SQUARED,
    PSEUDO_R_SQUARED_METHOD,
    pseudo_r_squared,
    pseudo_r_squared_method,
)


def coefficient_rows_from_fit(
    fit: Any, dependent_variable: str, model_id: str
) -> list[dict[str, Any]]:
    """
    Convert fitted model coefficients into long-form output rows.

    :param fit: Fitted statsmodels result object.
    :param dependent_variable: Dependent variable name.
    :param model_id: Model specification identifier.
    :return: Long-form coefficient rows for CSV output.
    """
    conf_int = fit.conf_int()
    rows = []
    for term in fit.params.index:
        rows.append(
            {
                "dependent_variable": dependent_variable,
                "model_id": model_id,
                "term": term,
                "estimate": fit.params[term],
                "std_error": fit.bse[term],
                "t_value": getattr(fit, "tvalues", fit.params)[term],
                "p_value": fit.pvalues[term],
                "conf_low": conf_int.loc[term, 0],
                "conf_high": conf_int.loc[term, 1],
                "n_obs": int(fit.nobs),
                "r_squared": getattr(fit, "rsquared", np.nan),
                "adj_r_squared": getattr(fit, "rsquared_adj", np.nan),
                "aic": fit_aic(fit),
                "bic": fit_bic(fit),
            }
        )
    return rows


def fit_row_from_fit(
    fit: Any, dependent_variable: str, model_id: str, formula: str, *, model_type: str
) -> dict[str, Any]:
    """
    Convert fitted model diagnostics into one fit-statistics output row.

    :param fit: Fitted statsmodels result object.
    :param dependent_variable: Dependent variable name.
    :param model_id: Model specification identifier.
    :param formula: Formula used to fit the model.
    :param model_type: Configured estimator identifier.
    :return: Fit-statistics row for CSV output.
    """
    row = {
        "dependent_variable": dependent_variable,
        "model_id": model_id,
        "formula": formula,
        "n_obs": int(fit.nobs),
        "r_squared": getattr(fit, "rsquared", np.nan),
        "adj_r_squared": getattr(fit, "rsquared_adj", np.nan),
        "aic": fit_aic(fit),
        "bic": fit_bic(fit),
        "f_statistic": getattr(fit, "fvalue", np.nan),
        "f_pvalue": getattr(fit, "f_pvalue", np.nan),
    }
    if method := pseudo_r_squared_method(model_type):
        row[PSEUDO_R_SQUARED] = pseudo_r_squared(fit, model_type)
        row[PSEUDO_R_SQUARED_METHOD] = method
    return row


def r_lm_aic(fit: Any) -> float:
    """
    Return AIC using R's ``AIC.lm`` parameter count.

    Statsmodels OLS reports AIC with the fitted regression coefficients only. R's ``AIC.lm``
    additionally counts the Gaussian residual scale parameter, so the value is larger by 2.
    """
    return float(fit.aic + 2)


def r_lm_bic(fit: Any) -> float:
    """
    Return BIC using R's ``BIC.lm`` parameter count.

    R's ``BIC.lm`` counts one additional residual scale parameter compared with statsmodels,
    increasing BIC by ``log(nobs)``.
    """
    return float(fit.bic + np.log(float(fit.nobs)))


def fit_aic(fit: Any) -> float:
    """Return AIC using the source-compatible OLS parameter count."""
    if hasattr(fit, "rsquared"):
        return r_lm_aic(fit)
    return float(getattr(fit, "aic", np.nan))


def fit_bic(fit: Any) -> float:
    """Return BIC using the source-compatible OLS parameter count."""
    if hasattr(fit, "rsquared"):
        return r_lm_bic(fit)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The bic value is computed using the deviance formula\..*",
            category=FutureWarning,
        )
        return float(getattr(fit, "bic", np.nan))
