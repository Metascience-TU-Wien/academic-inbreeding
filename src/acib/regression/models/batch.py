# Copyright © 2026 TU Wien

"""Fit multiple regression specifications and collect their results."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import structlog

from acib.regression.config import NEGATIVE_BINOMIAL_MODEL_TYPES
from acib.regression.constants import DEFAULT_REGRESSION_DEPENDENT_VARIABLES
from acib.regression.data import (
    add_zinb_inflation_columns,
    model_frame,
    prepare_regression_data,
)
from acib.regression.transformations import transform_formula

from .diagnostics import validate_mle_fit
from .estimation import fit_regression_model
from .result_rows import fit_row_from_fit
from .specs import (
    RegressionModelSpec,
    regression_model_specs,
)
from .summaries import log_regression_summary

_logger = structlog.get_logger("acib.regression.models")

DEFAULT_DEPENDENT_VARIABLES = list(DEFAULT_REGRESSION_DEPENDENT_VARIABLES)


def fit_regression_models(
    *,
    data: pd.DataFrame,
    dependent_variables: list[str] | None = None,
    model_specs: list[RegressionModelSpec] | None = None,
    covariance_type: str | None = None,
    drop_missing: bool = True,
    model_types: dict[str, str] | None = None,
    model_type: str = "ols",
    zinb_inflation_formulas: dict[str, str] | None = None,
    mle_failure_policy: str = "error",
    mle_gradient_tolerance: float = 1e-4,
    transformations: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """
    Fit configured regression model families and collect model outputs.

    :param data: Regression input data with one row per author.
    :param dependent_variables: Dependent variables to fit against each model specification.
    :param model_specs: Optional model specifications; built-in defaults are used when omitted.
    :param covariance_type: Optional statsmodels covariance type, e.g. ``HC3``.
    :param drop_missing: Whether to drop rows with missing formula-column values before fitting.
    :param model_types: Optional model family by dependent variable; defaults to OLS.
    :param model_type: Default family for outcomes not listed in ``model_types``.
    :param zinb_inflation_formulas: Optional ZINB inflation RHS by dependent variable.
    :param mle_failure_policy: ``error`` to reject failed MLE fits or ``warn`` to retain them.
    :param mle_gradient_tolerance: Maximum acceptable per-observation score infinity norm.
    :param transformations: Optional transformations keyed by original input column.
    :return: Coefficient table, fit-statistics table, and fitted formula mapping.
    """
    dependent_variables = dependent_variables or DEFAULT_DEPENDENT_VARIABLES
    coefficient_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    formulas: dict[str, str] = {}
    configured_transformations = transformations or {}
    prepared = prepare_regression_data(data, transformations=configured_transformations)
    model_specs = model_specs or regression_model_specs()
    for dependent_variable in dependent_variables:
        outcome_model_type = (model_types or {}).get(dependent_variable, model_type)
        inflation_formula = transform_formula(
            (zinb_inflation_formulas or {}).get(dependent_variable, "1"),
            configured_transformations,
        )
        for spec in model_specs:
            formula = transform_formula(
                spec.formula(dependent_variable, data=prepared), configured_transformations
            )
            formulas[f"{dependent_variable}_{spec.model_id}"] = formula
            model_data = model_frame(prepared, formula=formula, drop_missing=drop_missing)
            if outcome_model_type == "zinb":
                model_data = add_zinb_inflation_columns(
                    model_data,
                    data=prepared,
                    inflation_formula=inflation_formula,
                    drop_missing=drop_missing,
                )
            if model_data.empty:
                _logger.warning("Skipping regression model with no complete rows", formula=formula)
                continue
            fit = fit_regression_model(
                model_type=outcome_model_type,
                formula=formula,
                data=model_data,
                inflation_formula=inflation_formula,
                covariance_type=covariance_type,
                mle_gradient_tolerance=mle_gradient_tolerance,
            )
            diagnostics = {}
            if outcome_model_type in {*NEGATIVE_BINOMIAL_MODEL_TYPES, "zinb"}:
                diagnostics = validate_mle_fit(
                    fit,
                    model_id=spec.model_id,
                    dependent_variable=dependent_variable,
                    model_type=outcome_model_type,
                    policy=mle_failure_policy,
                    gradient_tolerance=mle_gradient_tolerance,
                )
            log_regression_summary(
                fit=fit,
                data=model_data,
                dependent_variable=dependent_variable,
                model_id=spec.model_id,
                formula=formula,
                model_type=outcome_model_type,
                inflation_formula=(inflation_formula if outcome_model_type == "zinb" else None),
            )
            from acib.regression.models.fitted import FittedRegressionModel

            fitted_model = FittedRegressionModel(
                dependent_variable=dependent_variable,
                spec=spec,
                formula=formula,
                fit=fit,
                model_data=model_data,
                mle_diagnostics=diagnostics,
                model_type=outcome_model_type,
                inflation_formula=(inflation_formula if outcome_model_type == "zinb" else None),
                transformations=configured_transformations,
            )
            coefficient_rows.extend(fitted_model.coefficients.to_dict(orient="records"))
            fit_row = fit_row_from_fit(
                fit, dependent_variable, spec.model_id, formula, model_type=outcome_model_type
            )
            fit_row["model_type"] = outcome_model_type
            if configured_transformations:
                fit_row["outcome_transformation"] = fitted_model.outcome_transformation
            fit_row["inflation_formula"] = (
                inflation_formula if outcome_model_type == "zinb" else None
            )
            fit_row.update(diagnostics)
            fit_rows.append(fit_row)
            if outcome_model_type == "zinb":
                formulas[f"{dependent_variable}_{spec.model_id}_inflation"] = inflation_formula
    return pd.DataFrame(coefficient_rows), pd.DataFrame(fit_rows), formulas
