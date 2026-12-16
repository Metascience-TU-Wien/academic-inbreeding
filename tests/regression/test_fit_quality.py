# Copyright © 2026 TU Wien

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from statsmodels.genmod.families import NegativeBinomial

from acib.regression.analysis_config import RegressionSuiteConfig
from acib.regression.latex import model_comparison_latex_table
from acib.regression.models import fit_regression_model
from acib.regression.models.fit_quality import pseudo_r_squared
from acib.regression.models.specs import RegressionModelSpec
from acib.regression.suite import RegressionSuite


@pytest.mark.parametrize("model_type", ["frac", "ppml"])
def test_glm_pseudo_r_squared_matches_statsmodels_null_deviance(model_type: str) -> None:
    """Use the fitting sample and the estimator's own deviance, not squared residuals."""
    x = np.linspace(-1, 1, 180)
    if model_type == "frac":
        y = 1 / (1 + np.exp(-x)) + 0.1 * np.sin(x * 23)
    else:
        y = np.exp(x) + 0.2 * np.sin(x * 23)
    fit = fit_regression_model(
        model_type=model_type, formula="y ~ x", data=pd.DataFrame({"x": x, "y": y})
    )
    expected = 1 - fit.deviance / fit.null_deviance
    assert 0 < expected < 1
    assert pseudo_r_squared(fit, model_type) == pytest.approx(expected)


def test_negative_binomial_deviance_uses_fixed_fitted_dispersion() -> None:
    """Compare fitted and null likelihoods to the same saturated NB2 reference."""
    rng = np.random.default_rng(42)
    x = np.linspace(-2, 2, 600)
    mean = np.exp(1 + 0.6 * x)
    y = rng.negative_binomial(2, 2 / (2 + mean))
    fit = fit_regression_model(
        model_type="nb", formula="y ~ x", data=pd.DataFrame({"x": x, "y": y})
    )
    family = NegativeBinomial(alpha=fit.params["alpha"])
    # Evaluate the saturated log likelihood at the limit for zero counts.
    saturated = family.loglike(y, np.maximum(y, 1e-12))
    fitted = family.loglike(y, fit.predict())
    null = family.loglike(y, np.full(y.shape, y.mean()))
    expected = 1 - (saturated - fitted) / (saturated - null)
    assert pseudo_r_squared(fit, "nb") == pytest.approx(expected)


def test_huber_loss_uses_same_scale_in_full_and_null_models() -> None:
    """Compare to a direct scalar minimization of the Huber intercept loss."""
    x = np.linspace(-2, 2, 100)
    y = 2 + x + 0.2 * np.sin(x * 23)
    y[-1] += 15
    fit = fit_regression_model(
        model_type="huber", formula="y ~ x", data=pd.DataFrame({"x": x, "y": y})
    )
    norm, scale = fit.model.M, fit.scale
    null = minimize_scalar(
        lambda location: float(norm.rho((y - location) / scale).sum()),
        bounds=(y.min(), y.max()),
        method="bounded",
    )
    expected = 1 - norm.rho((y - fit.predict()) / scale).sum() / null.fun
    assert null.success
    assert pseudo_r_squared(fit, "huber") == pytest.approx(expected)


def test_undefined_pseudo_r_squared_is_not_reported_as_zero() -> None:
    """A constant response has no null deviance to explain."""
    fit = fit_regression_model(
        model_type="ols", formula="y ~ x", data=pd.DataFrame({"x": range(5), "y": [2] * 5})
    )
    assert np.isnan(pseudo_r_squared(fit, "ppml"))
    assert np.isnan(pseudo_r_squared(fit, "ols"))


@pytest.mark.parametrize(
    ("model_type", "fit_label"),
    [("huber", r"Huber loss-based pseudo-$R^2$"), ("ols", r"Adjusted $R^2$")],
)
def test_comparison_fit_label(model_type: str, fit_label: str) -> None:
    """Keep the OLS label and distinguish the Huber pseudo-R-squared in comparisons."""
    age = np.arange(25, 85) / 2
    data = pd.DataFrame({"hazen_perc_med": 38 + 0.6 * age + np.sin(age * 5), "academic_age": age})
    result = RegressionSuite(
        data=data,
        config=RegressionSuiteConfig(
            dependent_variables=("hazen_perc_med",),
            model_specs=(
                RegressionModelSpec("m1", ("academic_age",)),
                RegressionModelSpec("m2", ("academic_age", "I(academic_age ** 2)")),
            ),
            model_types={"hazen_perc_med": model_type},
            exclude_titles=(),
        ),
    ).fit()
    table = model_comparison_latex_table(
        result.models, dependent_variable="hazen_perc_med", model_ids=("m1", "m2")
    )
    assert f"\n{fit_label} &" in table
    if model_type == "huber":
        assert r"Adjusted $R^2$" not in table
        assert "using the fitted residual scale in both losses" in table
    else:
        assert "pseudo-$R^2$" not in table
        assert "pseudo_r_squared" not in result.fit_statistics
