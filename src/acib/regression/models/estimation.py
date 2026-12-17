# Copyright © 2026 TU Wien

"""Fit a single regression model with the configured estimator."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from acib.constants import (
    ABSOLUTE_P_TOP_1,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_10,
    HAZEN_PERCENTILE,
)
from acib.regression.config import (
    NEGATIVE_BINOMIAL_MODEL_TYPES,
    is_ols_model_type,
)
from acib.regression.constants import SANDWICH_COVARIANCE_LABEL

from .diagnostics import (
    _validate_glm_fit,
    mle_candidate_score,
    mle_fit_diagnostics,
    negative_binomial_alpha_start,
)

_ROUNDABLE_FRACTIONAL_COUNTS = frozenset({ABSOLUTE_P_TOP_1, ABSOLUTE_P_TOP_5, ABSOLUTE_P_TOP_10})
_HALF_UP_ROUNDING_NOTE = (
    "Rounded nonnegative fractional publication count to nearest integer (half-up)."
)


def prepare_model_estimation_data(
    *, model_type: str, formula: str, data: pd.DataFrame
) -> tuple[pd.DataFrame, str, float]:
    """Prepare an estimator-specific response on a copy of model rows.

    :param model_type: Configured estimator identifier.
    :param formula: Formula whose left-hand side identifies the response.
    :param data: Original complete-case model frame.
    :return: Estimation frame, transformation description, and reporting scale.
    :raises ValueError: If an outcome violates the selected estimator's domain.
    """
    outcome = formula.split("~", maxsplit=1)[0].strip()
    if outcome not in data:
        raise KeyError(f"Dependent variable {outcome!r} is absent from model data")
    if model_type not in {"frac", "ppml", "nb"}:
        return data, "none", 1.0

    frame = data.copy()
    values = pd.to_numeric(frame[outcome], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{model_type} requires finite values for outcome {outcome!r}")

    transformation = "none"
    report_scale = 1.0
    if model_type == "frac":
        if outcome == HAZEN_PERCENTILE:
            if (values < 0).any() or (values > 100).any():
                raise ValueError(
                    f"Fractional Logit outcome {outcome!r} must be within [0, 1] or [0, 100]"
                )
            values = values / 100.0
            transformation = "divided by 100 for Fractional Logit"
            report_scale = 100.0
        elif (values < 0).any() or (values > 1).any():
            raise ValueError(f"Fractional Logit outcome {outcome!r} must be bounded in [0, 1]")
        else:
            report_scale = 100.0 if outcome.startswith("pp_top_") else 1.0
        frame[outcome] = values
    elif model_type == "ppml":
        if (values < 0).any():
            raise ValueError(f"PPML outcome {outcome!r} must be nonnegative")
        frame[outcome] = values
    else:
        if (values < 0).any():
            raise ValueError(f"Negative Binomial outcome {outcome!r} must be nonnegative")
        if outcome in _ROUNDABLE_FRACTIONAL_COUNTS and not np.equal(values, np.floor(values)).all():
            values = np.floor(values + 0.5)
            transformation = _HALF_UP_ROUNDING_NOTE
        elif not np.equal(values, np.floor(values)).all():
            raise ValueError(
                f"Negative Binomial outcome {outcome!r} must be integer-valued; "
                "only fractional P_topx outcomes are rounded"
            )
        frame[outcome] = values
    return frame, transformation, report_scale


def _attach_fit_metadata(
    fit: Any, *, outcome_transformation: str, reporting_scale: float, model_type: str
) -> Any:
    """Attach outcome and covariance metadata to a statsmodels result."""
    if not hasattr(fit.model, "_acib_design_info"):
        fit.model._acib_design_info = getattr(fit.model.data, "design_info", None)
    fit.model._acib_outcome_transformation = outcome_transformation
    fit.model._acib_reporting_scale = reporting_scale
    fit.model._acib_model_type = model_type
    covariance = getattr(fit, "cov_type", "nonrobust")
    if model_type == "huber":
        covariance = fit.model.cov
    elif (
        model_type in {"nb", "frac", "ppml"} and covariance == "HC3" and not hasattr(fit, "cov_HC3")
    ):
        # Statsmodels 0.14 falls back to the uncorrected White sandwich.
        covariance = SANDWICH_COVARIANCE_LABEL
    fit.model._acib_covariance_estimator = covariance
    return fit


def import_statsmodels_formula_api() -> Any:
    """
    Import statsmodels formula API only when regressions are fitted.

    :return: Lazily imported ``statsmodels.formula.api`` module.
    """
    try:
        import statsmodels.formula.api as smf
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "statsmodels is required to run regressions. Install project dependencies first."
        ) from exc
    return smf


def fit_regression_model(
    *,
    model_type: str,
    formula: str,
    data: pd.DataFrame,
    inflation_formula: str = "1",
    covariance_type: str | None = None,
    zinb_regularization: float = 3.0,
    zinb_fit_method: str = "bfgs",
    zinb_max_iterations: int = 1000,
    zinb_dispersion_power: int = 2,
    mle_gradient_tolerance: float = 1e-4,
) -> Any:
    """Fit one configured linear, robust, fractional, or count regression model.

    NB fits retain the original BFGS-then-Newton candidate ordering and
    diagnostics-based candidate selection. ZINB starts are initialized from
    regularized inflation and negative-binomial GLM fits.

    :param model_type: Supported model family identifier.
    :param formula: Statsmodels formula for the count or linear model.
    :param data: Model-specific observations.
    :param inflation_formula: RHS for the zero-inflation component.
    :param covariance_type: Optional statsmodels covariance estimator.
    :param zinb_regularization: Penalty used for the inflation-start logit.
    :param zinb_fit_method: Optimizer used for the final ZINB fit.
    :param zinb_max_iterations: Maximum ZINB optimizer iterations.
    :param zinb_dispersion_power: NB parameterization power for ZINB.
    :param mle_gradient_tolerance: Per-observation score tolerance.
    :return: Fitted statsmodels result.
    :raises ValueError: If the model family or ZINB initialization is invalid.
    :raises RuntimeError: If both NB optimizers fail to produce a candidate.
    """
    fit_data, outcome_transformation, reporting_scale = prepare_model_estimation_data(
        model_type=model_type,
        formula=formula,
        data=data,
    )
    smf = import_statsmodels_formula_api()
    if model_type == "huber":
        import statsmodels.api as sm

        fit = smf.rlm(formula=formula, data=fit_data, M=sm.robust.norms.HuberT()).fit()
        return _attach_fit_metadata(
            fit,
            outcome_transformation=outcome_transformation,
            reporting_scale=reporting_scale,
            model_type=model_type,
        )
    if is_ols_model_type(model_type):
        ols_covariance_type = "HC3" if model_type == "olshc3" else None
        fit_options = {"cov_type": ols_covariance_type} if ols_covariance_type else {}
        fit = smf.ols(formula=formula, data=fit_data).fit(**fit_options)
        return _attach_fit_metadata(
            fit,
            outcome_transformation=outcome_transformation,
            reporting_scale=reporting_scale,
            model_type=model_type,
        )
    if model_type == "nb":
        covariance_type = "HC3"
    fit_options = {"cov_type": covariance_type} if covariance_type else {}
    if model_type not in {"pr", *NEGATIVE_BINOMIAL_MODEL_TYPES, "zinb", "frac", "ppml"}:
        raise ValueError(f"Unsupported regression model type: {model_type!r}")

    import statsmodels.api as sm
    from patsy import dmatrices

    first_year_center = np.nan
    rhs = formula.split("~", maxsplit=1)[1]
    rhs_terms = [term.strip() for term in rhs.split("+")]
    if (
        model_type in NEGATIVE_BINOMIAL_MODEL_TYPES
        and "first_year" in rhs_terms
        and "first_year" in fit_data
    ):
        fit_data = fit_data.copy()
        first_year = pd.to_numeric(fit_data["first_year"], errors="coerce")
        first_year_center = float(first_year.mean())
        # Recenter this linear term to stabilize MLE; slopes and tests are invariant,
        # while the intercept is interpreted at the sample's mean first-publication year.
        fit_data["first_year"] = first_year - first_year_center

    endog_frame, exog_frame = dmatrices(formula, data=fit_data, return_type="dataframe")
    endog = endog_frame.iloc[:, 0]
    if model_type in {"pr", "ppml"}:
        poisson_covariance = "HC3" if model_type == "ppml" else covariance_type
        poisson_options = {"cov_type": poisson_covariance} if poisson_covariance else {}
        fit = sm.GLM(endog, exog_frame, family=sm.families.Poisson()).fit(**poisson_options)
        fit.model._acib_design_info = exog_frame.design_info
        if model_type == "ppml":
            _validate_glm_fit(fit, model_type)
        return _attach_fit_metadata(
            fit,
            outcome_transformation=outcome_transformation,
            reporting_scale=reporting_scale,
            model_type=model_type,
        )
    if model_type == "frac":
        if not endog.between(0, 1).all():
            raise ValueError("Fractional Logit outcomes must be within [0, 1]")
        fit = sm.GLM(
            endog,
            exog_frame,
            family=sm.families.Binomial(link=sm.families.links.Logit()),
        ).fit(cov_type="HC3")
        fit.model._acib_design_info = exog_frame.design_info
        _validate_glm_fit(fit, model_type)
        return _attach_fit_metadata(
            fit,
            outcome_transformation=outcome_transformation,
            reporting_scale=reporting_scale,
            model_type=model_type,
        )

    from statsmodels.discrete.discrete_model import NegativeBinomial

    if model_type in NEGATIVE_BINOMIAL_MODEL_TYPES:
        candidates = []
        errors: list[str] = []
        for method in ("bfgs", "newton"):
            try:
                with warnings.catch_warnings(record=True) as fit_warnings:
                    warnings.simplefilter("always")
                    fit = NegativeBinomial(endog, exog_frame).fit(
                        start_params=None,
                        method=method,
                        maxiter=1000,
                        disp=False,
                        **fit_options,
                    )
                fit._nmp_optimizer = method
                fit._nmp_alpha_start = negative_binomial_alpha_start(fit, method=method)
                fit._nmp_centered_first_year = first_year_center
                fit._nmp_optimizer_warnings = tuple(
                    f"{type(item.message).__name__}: {item.message}" for item in fit_warnings
                )
                fit.model._acib_design_info = exog_frame.design_info
                fit.model._acib_first_year_center = first_year_center
                _attach_fit_metadata(
                    fit,
                    outcome_transformation=outcome_transformation,
                    reporting_scale=reporting_scale,
                    model_type=model_type,
                )
                candidates.append(fit)
                if not mle_fit_diagnostics(fit, gradient_tolerance=mle_gradient_tolerance)[
                    "mle_failure_reasons"
                ]:
                    return fit
            except Exception as exc:  # noqa: BLE001 - retain optimizer fallback policy
                errors.append(f"{method}: {type(exc).__name__}: {exc}")
        if not candidates:
            raise RuntimeError("Negative Binomial optimizers failed: " + "; ".join(errors))
        fit = min(
            candidates,
            key=lambda candidate: mle_candidate_score(
                candidate,
                gradient_tolerance=mle_gradient_tolerance,
            ),
        )
        return fit

    from patsy import dmatrix
    from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP
    from statsmodels.discrete.discrete_model import Logit

    inflation_exog = dmatrix(inflation_formula, data=fit_data, return_type="dataframe")
    inflation_start = Logit((endog == 0).astype(int), inflation_exog).fit_regularized(
        alpha=zinb_regularization,
        disp=False,
    )
    count_start = sm.GLM(
        endog,
        exog_frame,
        family=sm.families.NegativeBinomial(alpha=1.0),
    ).fit()
    mean_y = float(np.mean(endog))
    variance_y = float(np.var(endog))
    alpha_start = float(np.clip((variance_y - mean_y) / (mean_y**2 + 1e-12), 1e-2, 10.0))
    zinb = ZeroInflatedNegativeBinomialP(
        endog,
        exog_frame,
        exog_infl=inflation_exog,
        inflation="logit",
        p=zinb_dispersion_power,
    )
    inflation_map = dict(zip(inflation_exog.columns, np.asarray(inflation_start.params)))
    count_map = dict(zip(exog_frame.columns, np.asarray(count_start.params)))
    start_by_name: dict[str, float] = {}
    for name in zinb.exog_names:
        if name == "alpha":
            start_by_name[name] = alpha_start
        elif name == "lnalpha":
            start_by_name[name] = float(np.log(alpha_start))
        elif name.startswith("inflate_"):
            source_name = name.removeprefix("inflate_")
            if source_name in inflation_map:
                start_by_name[name] = float(inflation_map[source_name])
        elif name in count_map:
            start_by_name[name] = float(count_map[name])
    if len(start_by_name) != len(zinb.exog_names):
        missing = sorted(set(zinb.exog_names) - set(start_by_name))
        raise ValueError(f"Could not initialize ZINB parameters: {missing}")
    zinb_start = np.asarray([start_by_name[name] for name in zinb.exog_names])
    fit = zinb.fit(
        start_params=zinb_start,
        method=zinb_fit_method,
        maxiter=zinb_max_iterations,
        disp=False,
        **(fit_options or {"cov_type": "HC0"}),
    )
    fit._nmp_optimizer = zinb_fit_method
    fit._nmp_alpha_start = alpha_start
    fit.model._acib_design_info = exog_frame.design_info
    return _attach_fit_metadata(
        fit,
        outcome_transformation=outcome_transformation,
        reporting_scale=reporting_scale,
        model_type=model_type,
    )
