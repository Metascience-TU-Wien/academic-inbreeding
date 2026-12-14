# Copyright © 2026 TU Wien

"""Compute estimator-specific fit diagnostics against intercept-only baselines."""

from typing import Any

import numpy as np
from scipy.optimize import brentq
from statsmodels.genmod.families import NegativeBinomial

DEVIANCE_PSEUDO_R_SQUARED = "deviance"
HUBER_PSEUDO_R_SQUARED = "huber_loss"
PSEUDO_R_SQUARED = "pseudo_r_squared"
PSEUDO_R_SQUARED_METHOD = "pseudo_r_squared_method"


def pseudo_r_squared_method(model_type: str) -> str | None:
    """Identify the pseudo-R-squared measure for a supported estimator.

    :param model_type: Configured estimator identifier.
    :return: Measure identifier, or ``None`` for an unsupported estimator.
    """
    if model_type in {"nb", "frac", "ppml"}:
        return DEVIANCE_PSEUDO_R_SQUARED
    if model_type == "huber":
        return HUBER_PSEUDO_R_SQUARED
    return None


def pseudo_r_squared(fit: Any, model_type: str) -> float:
    """Return one minus the fitted-to-null loss ratio on the estimation sample.

    Negative binomial deviance uses the fitted NB2 dispersion in both models.
    Huber losses use the fitted Huber norm and scale in both models, with the
    null location chosen to minimize that loss. Negative values are not clipped.

    :param fit: Fitted statsmodels result.
    :param model_type: Configured estimator identifier.
    :return: Pseudo-R-squared, or NaN if undefined or unsupported.
    """
    if pseudo_r_squared_method(model_type) is None:
        return float("nan")
    response = np.asarray(fit.model.endog, dtype=float)
    if not response.size or not np.isfinite(response).all() or np.ptp(response) == 0:
        return float("nan")
    if model_type == "huber":
        scale = float(fit.scale)
        if not np.isfinite(scale) or scale <= 0:
            return float("nan")
        norm = fit.model.M
        location = brentq(
            lambda value: float(np.sum(norm.psi((response - value) / scale))),
            float(response.min()),
            float(response.max()),
        )
        loss = np.sum(norm.rho(np.asarray(fit.resid, dtype=float) / scale))
        null_loss = np.sum(norm.rho((response - location) / scale))
    else:
        if model_type == "nb":
            dispersion = float(np.asarray(fit.params)[-1])
            if not np.isfinite(dispersion) or dispersion <= 0:
                return float("nan")
            family = NegativeBinomial(alpha=dispersion)
        else:
            family = fit.model.family
        loss = family.deviance(response, np.asarray(fit.predict(), dtype=float))
        null_loss = family.deviance(response, np.full_like(response, response.mean()))
    if not np.isfinite(loss) or not np.isfinite(null_loss) or null_loss <= 0:
        return float("nan")
    return float(1 - loss / null_loss)
