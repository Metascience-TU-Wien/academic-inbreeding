# Copyright © 2026 TU Wien

"""Format and log summaries for linear and alternative regression estimators."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import structlog

from acib.common.significance import (
    SIGNIFICANCE_NOTE_TEXT,
    format_p_value,
    significance_code,
)
from acib.regression.config import is_ols_model_type

from .predictions import (
    average_comparison_for_binary_indicator,
    average_predictions_for_binary_indicator,
)

_logger = structlog.get_logger("acib.regression.models")


def format_regression_summary(
    *,
    fit: Any,
    data: pd.DataFrame,
    dependent_variable: str,
    model_id: str,
    formula: str,
    model_type: str = "ols",
    inflation_formula: str | None = None,
) -> str:
    """
    Build the complete formatted regression summary text.

    :param fit: Fitted statsmodels result object.
    :param data: Model-specific dataframe used for fitting.
    :param dependent_variable: Dependent variable name.
    :param model_id: Model specification identifier.
    :param formula: Formula used to fit the model.
    :return: R-style formatted regression summary.
    """
    if not is_ols_model_type(model_type):
        extra = f"\nInflation formula: {inflation_formula}" if inflation_formula else ""
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"The bic value is computed using the deviance formula\..*",
                category=FutureWarning,
            )
            fitted_summary = _format_native_summary(fit)
        return (
            f"Dependent variable: {dependent_variable} | Model: {model_id} ({model_type})\n"
            f"Formula: {formula}{extra}\n\n{fitted_summary}"
        )
    response = formula.split("~", maxsplit=1)[0].strip()
    dependent = pd.to_numeric(data[response], errors="coerce")
    average_predictions = average_predictions_for_binary_indicator(
        fit=fit,
        data=data,
        variable="is_inbred",
    )
    average_comparison = average_comparison_for_binary_indicator(
        fit=fit,
        data=data,
        variable="is_inbred",
    )
    model_label = f"{model_id} (olshc3)" if model_type == "olshc3" else model_id
    sections = [
        f"Dependent variable: {dependent_variable} | Model: {model_label}",
        *(
            ["Covariance estimator: HC3 (heteroskedasticity-robust)."]
            if model_type == "olshc3"
            else []
        ),
        "",
        "Call:",
        f"lm(formula = {formula}, data = df)",
        "",
        format_residuals(fit),
        "",
        format_coefficients(fit),
        "---",
        SIGNIFICANCE_NOTE_TEXT,
        "",
        format_fit_statistics(fit),
    ]
    if average_predictions:
        sections.extend(["", format_average_predictions(average_predictions, variable="is_inbred")])
    if average_comparison is not None:
        sections.extend(["", format_average_comparison(average_comparison)])
    sections.extend(["", format_dependent_summary(dependent_variable, dependent)])
    return "\n".join(sections)


def _format_native_summary(fit: Any) -> str:
    """Keep the native summary layout but replace p-value cells from full-precision values.

    :param fit: Fitted alternative-estimator result providing native summary tables.
    :return: Model summary with the shared p-value presentation and significance note.
    :raises ValueError: If a native coefficient table does not match the fitted parameters.
    """
    summary = fit.summary()
    p_values = np.asarray(fit.pvalues, dtype=float).reshape(-1)
    for table in summary.tables:
        for row_idx, row in enumerate(table):
            for col_idx, cell in enumerate(row):
                label = str(cell.data).strip()
                if label == "Covariance Type:":
                    row[col_idx + 1].data = getattr(
                        fit.model, "_acib_covariance_estimator", row[col_idx + 1].data
                    )
                elif label == "LLR p-value:":
                    row[col_idx + 1].data = format_p_value(fit.llr_pvalue, symbols=True)
                elif label in {"P>|z|", "P>|t|"}:
                    parameter_rows = table[row_idx + 1 :]
                    if len(parameter_rows) != len(p_values):
                        raise ValueError("Native summary and fitted p-value counts differ.")
                    for parameter_row, value in zip(parameter_rows, p_values, strict=True):
                        parameter_row[col_idx].data = format_p_value(value, symbols=True)
    return f"{summary.as_text()}\n\n{SIGNIFICANCE_NOTE_TEXT}"


def format_residuals(fit: Any) -> str:
    """
    Format residual quantiles like R's ``summary.lm`` output.

    :param fit: Fitted statsmodels result object.
    :return: R-style residual quantile section.
    """
    quantiles = pd.Series(fit.resid).quantile([0, 0.25, 0.5, 0.75, 1])
    labels = ["Min", "1Q", "Median", "3Q", "Max"]
    values = [
        quantiles.loc[0],
        quantiles.loc[0.25],
        quantiles.loc[0.5],
        quantiles.loc[0.75],
        quantiles.loc[1],
    ]
    return "\n".join(
        [
            "Residuals:",
            " ".join(f"{label:>10}" for label in labels),
            " ".join(f"{format_float(value, digits=5):>10}" for value in values),
        ]
    )


def format_coefficients(fit: Any) -> str:
    """
    Format coefficient estimates, uncertainty, tests, and significance codes.

    :param fit: Fitted statsmodels result object.
    :return: R-style coefficient table with significance codes.
    """
    rows = coefficient_summary_rows(fit)
    term_width = max(len(""), *(len(row["term"]) for row in rows))
    lines = [
        "Coefficients:",
        (
            f"{'':<{term_width}} {'Estimate':>12} {'Std. Error':>12} "
            f"{'t value':>9} {'Pr(>|t|)':>10}   "
        ),
    ]
    for row in rows:
        lines.append(
            f"{row['term']:<{term_width}} "
            f"{format_float(row['estimate'], digits=7):>12} "
            f"{format_float(row['std_error'], digits=7):>12} "
            f"{format_float(row['t_value'], digits=3):>9} "
            f"{format_p_value(row['p_value']):>10} "
            f"{row['significance']}"
        )
    return "\n".join(lines)


def format_fit_statistics(fit: Any) -> str:
    """
    Format residual error, R-squared, and F-statistic diagnostics.

    :param fit: Fitted statsmodels result object.
    :return: R-style fit-statistics section.
    """
    return "\n".join(
        [
            (
                f"Residual standard error: {format_float(np.sqrt(fit.scale), digits=4)} "
                f"on {int(fit.df_resid)} degrees of freedom"
            ),
            (
                f"Multiple R-squared:  {format_float(fit.rsquared, digits=5)},\t"
                f"Adjusted R-squared:  {format_float(fit.rsquared_adj, digits=5)}"
            ),
            (
                f"F-statistic: {format_float(fit.fvalue, digits=4)} on {int(fit.df_model)} "
                f"and {int(fit.df_resid)} DF,  "
                f"p-value: {format_p_value(fit.f_pvalue, symbols=True)}"
            ),
        ]
    )


def format_average_predictions(rows: list[dict[str, Any]], *, variable: str) -> str:
    """
    Format average prediction rows for a binary scenario variable.

    :param rows: Average-prediction rows.
    :param variable: Binary variable used for the prediction scenarios.
    :return: Formatted average-prediction table.
    """
    lines = [
        f"Average predictions for {variable}:",
        (
            f"{variable:>10} {'Estimate':>10} {'Std. Error':>11} {'z':>8} "
            f"{'Pr(>|z|)':>10} {'2.5 %':>9} {'97.5 %':>9}"
        ),
    ]
    for row in rows:
        lines.append(
            f"{row[variable]!s:>10} "
            f"{format_float(row['estimate'], digits=4):>10} "
            f"{format_float(row['std_error'], digits=4):>11} "
            f"{format_float(row['z_value'], digits=3):>8} "
            f"{format_p_value(row['p_value'], symbols=True):>10} "
            f"{format_float(row['conf_low'], digits=4):>9} "
            f"{format_float(row['conf_high'], digits=4):>9}"
        )
    lines.append("Type: response")
    return "\n".join(lines)


def format_average_comparison(row: dict[str, Any]) -> str:
    """
    Format the average comparison table for a binary scenario variable.

    :param row: Average-comparison row.
    :return: Formatted average-comparison table.
    """
    return "\n".join(
        [
            f"Average comparison for {row['term']}:",
            (
                f"{'Estimate':>10} {'Std. Error':>11} {'z':>8} "
                f"{'Pr(>|z|)':>10} {'2.5 %':>9} {'97.5 %':>9}"
            ),
            (
                f"{format_float(row['estimate'], digits=4):>10} "
                f"{format_float(row['std_error'], digits=4):>11} "
                f"{format_float(row['z_value'], digits=3):>8} "
                f"{format_p_value(row['p_value'], symbols=True):>10} "
                f"{format_float(row['conf_low'], digits=4):>9} "
                f"{format_float(row['conf_high'], digits=4):>9}"
            ),
            f"Term: {row['term']}",
            "Type: response",
            f"Comparison: {row['comparison']}",
        ]
    )


def format_dependent_summary(dependent_variable: str, dependent: pd.Series) -> str:
    """
    Format simple descriptive statistics for the dependent variable.

    :param dependent_variable: Dependent variable name.
    :param dependent: Dependent variable values used for fitting.
    :return: Formatted mean, median, and standard deviation section.
    """
    return "\n".join(
        [
            f"mean(df[[{dependent_variable!r}]])   {format_float(dependent.mean(), digits=7)}",
            f"median(df[[{dependent_variable!r}]]) {format_float(dependent.median(), digits=7)}",
            f"sd(df[[{dependent_variable!r}]])     {format_float(dependent.std(ddof=1), digits=7)}",
        ]
    )


def coefficient_summary_rows(fit: Any) -> list[dict[str, Any]]:
    """
    Build coefficient rows used by the formatted log summary.

    :param fit: Fitted statsmodels result object.
    :return: Coefficient rows used by the formatted log summary.
    """
    rows = []
    for term in fit.params.index:
        p_value = float(fit.pvalues[term])
        rows.append(
            {
                "term": term,
                "estimate": float(fit.params[term]),
                "std_error": float(fit.bse[term]),
                "t_value": float(fit.tvalues[term]),
                "p_value": p_value,
                "significance": significance_code(p_value),
            }
        )
    return rows


def format_float(value: Any, *, digits: int) -> str:
    """
    Format a numeric value for compact regression-summary output.

    :param value: Numeric value to format.
    :param digits: Number of decimal digits for fixed-point formatting.
    :return: Compact formatted number.
    """
    if value is None or pd.isna(value):
        return "NA"
    number = float(value)
    if not np.isfinite(number):
        return str(number)
    if number != 0 and (abs(number) < 1e-4 or abs(number) >= 1e5):
        return f"{number:.{max(digits - 1, 1)}e}"
    text = f"{number:.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def log_regression_summary(
    *,
    fit: Any,
    data: pd.DataFrame,
    dependent_variable: str,
    model_id: str,
    formula: str,
    model_type: str = "ols",
    inflation_formula: str | None = None,
) -> None:
    """
    Log a formatted R-style regression summary for one fitted model.

    :param fit: Fitted statsmodels result object.
    :param data: Model-specific dataframe used for fitting.
    :param dependent_variable: Dependent variable name.
    :param model_id: Model specification identifier.
    :param formula: Formula used to fit the model.
    :return: None.
    """
    summary = format_regression_summary(
        fit=fit,
        data=data,
        dependent_variable=dependent_variable,
        model_id=model_id,
        formula=formula,
        model_type=model_type,
        inflation_formula=inflation_formula,
    )
    _logger.info(f"Regression model summary\n{summary}")
