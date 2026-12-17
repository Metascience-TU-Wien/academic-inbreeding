# Copyright © 2026 TU Wien

"""Validate fitted generalized linear and maximum-likelihood models."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd


def _validate_glm_fit(fit: Any, model_type: str) -> None:
    """Reject non-converged or numerically invalid GLM results.

    :param fit: Fitted GLM results.
    :param model_type: Estimator identifier used in diagnostics.
    :raises RegressionFitError: If convergence or finite-value checks fail.
    """
    parameters = np.asarray(fit.params, dtype=float)
    covariance = np.asarray(fit.cov_params(), dtype=float)
    if not bool(getattr(fit, "converged", True)):
        raise RegressionFitError(f"{model_type} failed to converge")
    fitted_values = np.asarray(fit.fittedvalues, dtype=float)
    if (
        not np.isfinite(parameters).all()
        or not np.isfinite(covariance).all()
        or not np.isfinite(fitted_values).all()
    ):
        raise RegressionFitError(f"{model_type} produced non-finite estimates or covariance")


class RegressionFitError(RuntimeError):
    """Raised when a maximum-likelihood regression fit fails diagnostics."""


def mle_fit_diagnostics(
    fit: Any,
    *,
    gradient_tolerance: float = 1e-4,
) -> dict[str, Any]:
    """Summarize optimizer status, parameter validity, and score diagnostics.

    :param fit: Fitted maximum-likelihood result.
    :param gradient_tolerance: Maximum acceptable normalized score norm.
    :return: Diagnostic values and a joined failure-reason string.
    """
    retvals = getattr(fit, "mle_retvals", {}) or {}
    raw_iterations = retvals.get("iterations")
    iterations = int(raw_iterations) if raw_iterations is not None else np.nan
    raw_calls = retvals.get("fcalls", retvals.get("gcalls"))
    function_calls = int(raw_calls) if raw_calls is not None else np.nan
    settings = getattr(fit, "mle_settings", {}) or {}
    raw_iteration_limit = settings.get("maxiter")
    iteration_limit = int(raw_iteration_limit) if raw_iteration_limit is not None else np.nan
    converged_value = retvals.get("converged", getattr(fit, "converged", None))
    converged = bool(converged_value) if converged_value is not None else None
    try:
        score = np.asarray(
            fit.model.score(np.asarray(fit.params, dtype=float)), dtype=float
        ).reshape(-1)
        gradient_norm = float(np.linalg.norm(score, ord=np.inf) / max(float(fit.nobs), 1.0))
    except (AttributeError, TypeError, ValueError, np.linalg.LinAlgError):
        gradient_norm = np.nan
    try:
        parameters_finite = bool(np.isfinite(np.asarray(fit.params, dtype=float)).all())
        standard_errors_finite = bool(np.isfinite(np.asarray(fit.bse, dtype=float)).all())
        log_likelihood_finite = bool(np.isfinite(float(fit.llf)))
    except (AttributeError, TypeError, ValueError, np.linalg.LinAlgError):
        parameters_finite = standard_errors_finite = log_likelihood_finite = False

    reasons = []
    if converged is not True:
        reasons.append(f"optimizer convergence status is {converged!r}")
    if not np.isfinite(gradient_norm):
        reasons.append("gradient norm is non-finite or unavailable")
    elif gradient_norm > gradient_tolerance:
        reasons.append(
            f"gradient norm {gradient_norm:.3g} exceeds tolerance {gradient_tolerance:.3g}"
        )
    if not parameters_finite:
        reasons.append("one or more parameter estimates are non-finite")
    if not standard_errors_finite:
        reasons.append("one or more standard errors are non-finite")
    if not log_likelihood_finite:
        reasons.append("log-likelihood is non-finite")
    if np.isfinite(iterations) and iterations < 1:
        reasons.append("optimizer reported no iterations")
    iteration_limit_reached = bool(
        np.isfinite(iteration_limit)
        and (
            (np.isfinite(iterations) and iterations >= iteration_limit)
            or (
                not np.isfinite(iterations)
                and np.isfinite(function_calls)
                and function_calls >= iteration_limit
            )
        )
    )
    if iteration_limit_reached:
        reasons.append("optimizer reached its configured iteration/call limit")

    params = getattr(fit, "params", pd.Series(dtype=float))
    alpha_estimate = float(params["alpha"]) if "alpha" in params else np.nan
    alpha_start = getattr(fit, "_nmp_alpha_start", np.nan)

    return {
        "mle_optimizer": getattr(fit, "_nmp_optimizer", settings.get("optimizer")),
        "mle_converged": converged,
        "mle_iterations": iterations,
        "mle_function_calls": function_calls,
        "mle_iteration_limit": iteration_limit,
        "mle_iteration_limit_reached": iteration_limit_reached,
        "mle_alpha_start": alpha_start,
        "mle_alpha_estimate": alpha_estimate,
        "mle_centered_first_year": getattr(fit, "_nmp_centered_first_year", np.nan),
        "mle_gradient_norm": gradient_norm,
        "mle_gradient_tolerance": gradient_tolerance,
        "mle_parameters_finite": parameters_finite,
        "mle_standard_errors_finite": standard_errors_finite,
        "mle_log_likelihood_finite": log_likelihood_finite,
        "mle_failure_reasons": "; ".join(reasons),
        "mle_optimizer_warnings": "; ".join(getattr(fit, "_nmp_optimizer_warnings", ())),
    }


def negative_binomial_alpha_start(fit: Any, *, method: str) -> float:
    """Recover the NB dispersion start from optimizer settings.

    :param fit: Fitted negative-binomial result.
    :param method: Optimizer used for the fit.
    :return: Dispersion start, or ``nan`` when it cannot be recovered.
    """
    settings = getattr(fit, "mle_settings", {}) or {}
    start_params = np.asarray(settings.get("start_params", []), dtype=float)
    if start_params.size == 0 or not np.isfinite(start_params[-1]):
        return np.nan
    if method in {"newton", "ncg"}:
        return float(start_params[-1])
    return float(np.exp(start_params[-1]))


def mle_candidate_score(fit: Any, *, gradient_tolerance: float) -> tuple[int, float]:
    """Rank optimizer candidates by diagnostic failures and gradient norm.

    :param fit: Candidate fitted result.
    :param gradient_tolerance: Maximum acceptable normalized score norm.
    :return: Failure count followed by gradient norm (infinity if unavailable).
    """
    diagnostics = mle_fit_diagnostics(fit, gradient_tolerance=gradient_tolerance)
    gradient = diagnostics["mle_gradient_norm"]
    return (
        len([reason for reason in diagnostics["mle_failure_reasons"].split("; ") if reason]),
        float(gradient) if np.isfinite(gradient) else float("inf"),
    )


def validate_mle_fit(
    fit: Any,
    *,
    model_id: str,
    dependent_variable: str,
    model_type: str,
    policy: str = "error",
    gradient_tolerance: float = 1e-4,
) -> dict[str, Any]:
    """Apply the configured error-or-warning policy to an MLE result.

    :param fit: Fitted maximum-likelihood result.
    :param model_id: Stable model specification identifier.
    :param dependent_variable: Modeled outcome name.
    :param model_type: Model family label.
    :param policy: Either ``error`` or ``warn``.
    :param gradient_tolerance: Maximum acceptable normalized score norm.
    :return: Diagnostics for the fit.
    :raises ValueError: If the policy is unsupported.
    :raises RegressionFitError: If diagnostics fail under the error policy.
    """
    if policy not in {"error", "warn"}:
        raise ValueError(f"Unsupported MLE failure policy: {policy!r}")
    diagnostics = mle_fit_diagnostics(fit, gradient_tolerance=gradient_tolerance)
    reasons = diagnostics["mle_failure_reasons"]
    if reasons:
        message = (
            f"{model_type.upper()} fit for {dependent_variable}/{model_id} failed "
            f"optimizer diagnostics: {reasons}; diagnostics={diagnostics}"
        )
        if policy == "error":
            raise RegressionFitError(message)
        if policy == "warn":
            warnings.warn(message, RuntimeWarning, stacklevel=2)
    return diagnostics
