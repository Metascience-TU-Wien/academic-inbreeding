# Copyright © 2026 TU Wien

"""Expose regression-model utilities through their existing import paths."""

from acib.regression import output as _output
from acib.regression.data import required_columns_from_formula

from . import (
    batch as _batch,
    diagnostics as _diagnostics,
    estimation as _estimation,
    predictions as _predictions,
    result_rows as _result_rows,
    summaries as _summaries,
)
from .specs import (
    RegressionModelSpec,
    regression_model_specs,
)

__all__ = [
    "RegressionModelSpec",
    "fit_regression_model",
    "fit_regression_models",
    "regression_model_specs",
    "required_columns_from_formula",
]

# Retain the previous explicit imports without widening __all__.
DEFAULT_DEPENDENT_VARIABLES = _batch.DEFAULT_DEPENDENT_VARIABLES
fit_regression_models = _batch.fit_regression_models
RegressionFitError = _diagnostics.RegressionFitError
_validate_glm_fit = _diagnostics._validate_glm_fit
mle_fit_diagnostics = _diagnostics.mle_fit_diagnostics
negative_binomial_alpha_start = _diagnostics.negative_binomial_alpha_start
mle_candidate_score = _diagnostics.mle_candidate_score
validate_mle_fit = _diagnostics.validate_mle_fit
fit_regression_model = _estimation.fit_regression_model
import_statsmodels_formula_api = _estimation.import_statsmodels_formula_api
prepare_model_estimation_data = _estimation.prepare_model_estimation_data
log_regression_summary = _summaries.log_regression_summary
write_regression_outputs = _output.write_regression_outputs

average_comparison_for_binary_indicator = _predictions.average_comparison_for_binary_indicator
average_prediction_row = _predictions.average_prediction_row
average_predictions_for_binary_indicator = _predictions.average_predictions_for_binary_indicator
design_matrix_for_fit = _predictions.design_matrix_for_fit
linear_combination_estimate = _predictions.linear_combination_estimate
coefficient_rows_from_fit = _result_rows.coefficient_rows_from_fit
fit_aic = _result_rows.fit_aic
fit_bic = _result_rows.fit_bic
fit_row_from_fit = _result_rows.fit_row_from_fit
r_lm_aic = _result_rows.r_lm_aic
r_lm_bic = _result_rows.r_lm_bic
coefficient_summary_rows = _summaries.coefficient_summary_rows
format_average_comparison = _summaries.format_average_comparison
format_average_predictions = _summaries.format_average_predictions
format_coefficients = _summaries.format_coefficients
format_dependent_summary = _summaries.format_dependent_summary
format_fit_statistics = _summaries.format_fit_statistics
format_float = _summaries.format_float
format_regression_summary = _summaries.format_regression_summary
format_residuals = _summaries.format_residuals
