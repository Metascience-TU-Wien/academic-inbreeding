# Copyright © 2026 TU Wien

"""Test opt-in regression transformations and reporting scales."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from statsmodels.formula.api import ols

from acib.regression.analysis_config import RegressionSuiteConfig
from acib.regression.data import prepare_regression_data
from acib.regression.descriptives import descriptive_statistics_latex_table
from acib.regression.latex import (
    format_coefficient_cells,
    model_comparison_latex_table,
    performance_latex_table,
)
from acib.regression.models.specs import RegressionModelSpec
from acib.regression.plots.model9_inbreeding_predictions import (
    Model9InbreedingPredictionPlot,
)
from acib.regression.suite import RegressionSuite

_MEDIAN = "median_coauthors_per_publication"
_LEGACY_MEDIAN = "log1p_median_coauthors_per_publication"
_PP = ("pp_top_10", "pp_top_5", "pp_top_1")
_COUNTS = ("P_top10", "P_top5", "P_top1")
_COVARIATES = (
    "coaffiliation_publication_share",
    _MEDIAN,
    "n_coauthors_50",
    "n_away_years_domestic",
    "n_away_years_abroad",
    "n_away_years_domestic_period",
    "n_away_years_abroad_period",
    "n_author_away_years_domestic",
    "n_author_away_years_abroad",
    "n_author_away_years_domestic_period",
    "n_author_away_years_abroad_period",
)


@pytest.mark.parametrize("column", (*_PP, *_COUNTS, *_COVARIATES))
def test_log10_derives_each_selected_column_once_from_raw_values(column: str) -> None:
    """Keep raw data and make repeated preparation idempotent for derived values."""
    data = pd.DataFrame({column: [0.0, 0.1, 9.0, 99.0, np.nan], "first_year": [2000] * 5})
    expected = [0.0, np.log10(1.1), 1.0, 2.0, np.nan]
    target = f"log10_1p_{column}"
    config = {column: "log10"}
    result = prepare_regression_data(data, transformations=config)
    np.testing.assert_allclose(result[target], expected)
    result[target] = -999.0
    result = prepare_regression_data(result, transformations=config)
    np.testing.assert_allclose(result[target], expected)
    pd.testing.assert_frame_equal(data, result[data.columns])
    assert target not in data
    assert "log10_1p_first_year" not in result


@pytest.mark.parametrize("invalid", (-0.01, -1.0, float("-inf"), float("inf"), "not a number"))
def test_log10_rejects_invalid_selected_inputs(invalid: float | str) -> None:
    """Fail explicitly rather than quietly dropping invalid selected values."""
    raw = pd.DataFrame({_MEDIAN: [0.0, invalid, np.nan]})
    with pytest.raises(ValueError, match=r"median_coauthors_per_publication.*1 negative"):
        prepare_regression_data(raw, transformations={_MEDIAN: "log10"})


@pytest.fixture
def regression_sample() -> pd.DataFrame:
    """Generate an independent, reproducible regression sample without personal data."""
    rng = np.random.default_rng(1284)
    size = 240
    group = rng.random(size) > 0.5
    median = rng.integers(0, 60, size).astype(float)
    response = 0.2 - 0.04 * group + 0.002 * median + rng.normal(0, 0.02, size)
    rates = np.exp(1.5 + 0.2 * group + 0.25 * np.log10(1 + median))
    data = pd.DataFrame(
        {
            "is_inbred": group,
            "title": "Full Prof.",
            "hazen_perc_med": 40 + 75 * response,
            "pp_top_10": response,
            "pp_top_5": response / 2,
            "pp_top_1": response / 10,
            "P_top10": 100 * response,
            "n_public": rng.negative_binomial(3, 3 / (3 + rates)),
            _MEDIAN: median,
            "n_away_years_domestic": rng.integers(0, 15, size),
            "n_author_away_years_domestic": rng.integers(0, 15, size),
        }
    )
    data.loc[0, _MEDIAN] = np.nan
    return data


def test_opt_in_matches_direct_ols_and_preserves_unselected_outcomes(
    regression_sample: pd.DataFrame,
) -> None:
    """Compare fitted values and uncertainty to independent statsmodels formulas."""
    data = regression_sample
    outcomes = ("pp_top_10", "hazen_perc_med", "n_public")
    config = RegressionSuiteConfig(
        dependent_variables=outcomes,
        model_types={"pp_top_10": "olshc3", "hazen_perc_med": "ols", "n_public": "nb"},
        model_specs=(RegressionModelSpec("m9", ("C(is_inbred)", _LEGACY_MEDIAN)),),
        transformations={"pp_top_10": "log10", _MEDIAN: "log10"},
    )
    baseline = RegressionSuite(data=data, config=replace(config, transformations={})).fit()
    result = RegressionSuite(data=data, config=config).fit()
    observed = result.models[("pp_top_10", "m9")]
    expected_data = data.assign(
        response=np.log10(1 + data.pp_top_10), x=np.log10(1 + data[_MEDIAN])
    )
    expected = ols("response ~ C(is_inbred) + x", data=expected_data).fit(cov_type="HC3")
    np.testing.assert_allclose(observed.fit.params, expected.params)
    np.testing.assert_allclose(observed.fit.bse, expected.bse)
    assert set(result.fit_statistics["n_obs"]) == {239}
    assert set(baseline.fit_statistics["n_obs"]) == {239}
    for outcome in ("hazen_perc_med", "n_public"):
        raw_fit = result.models[(outcome, "m9")]
        np.testing.assert_array_equal(raw_fit.fit.model.endog, data[outcome].iloc[1:])
        assert "log10_1p_median_coauthors_per_publication" in raw_fit.formula
    publications = result.models[("n_public", "m9")]
    assert publications.model_type == "nb"
    assert publications.reportable_effect("C(is_inbred)[T.True]") is not None
    assert _LEGACY_MEDIAN in baseline.formulas["pp_top_10_m9"]
    assert observed.fit_statistics["outcome_transformation"] == "log10(1 + x)"


@pytest.mark.parametrize(
    ("outcome", "family", "expected_error"),
    [
        ("pp_top_10", "frac", None),
        ("P_top10", "ppml", None),
        ("P_top10", "frac", "bounded in"),
    ],
)
def test_log10_respects_the_configured_estimator_and_its_domain(
    regression_sample: pd.DataFrame, outcome: str, family: str, expected_error: str | None
) -> None:
    """Do not rescale transformed outcomes, skip fits, or switch estimators."""
    config = RegressionSuiteConfig(
        dependent_variables=(outcome,),
        model_types={outcome: family},
        model_specs=(RegressionModelSpec("m9", ("C(is_inbred)", _LEGACY_MEDIAN)),),
        transformations={outcome: "log10", _MEDIAN: "log10"},
    )
    suite = RegressionSuite(data=regression_sample, config=config)
    if expected_error is not None:
        with pytest.raises(ValueError, match=expected_error):
            suite.fit()
        return
    model = suite.fit().models[(outcome, "m9")]
    assert model.model_type == family
    assert model.fit_statistics["reporting_scale"] == 1
    expected = np.log10(1 + regression_sample[outcome].iloc[1:])
    np.testing.assert_allclose(model.fit.model.endog, expected)


def test_reports_use_fitted_scales_but_descriptive_statistics_remain_raw(
    regression_sample: pd.DataFrame,
) -> None:
    """Label actual transformed coefficients and predictions, never descriptive values."""
    data = regression_sample
    outcomes = ("hazen_perc_med", *_PP)
    config = RegressionSuiteConfig(
        dependent_variables=outcomes,
        model_specs=(
            RegressionModelSpec("m6", ("C(is_inbred)", _LEGACY_MEDIAN, "n_away_years_domestic")),
            RegressionModelSpec(
                "m9", ("C(is_inbred)", _LEGACY_MEDIAN, "n_author_away_years_domestic")
            ),
        ),
        transformations={
            "pp_top_10": "log10",
            _MEDIAN: "log10",
            "n_author_away_years_domestic": "log10",
        },
    )
    legacy = RegressionSuite(data=data, config=replace(config, transformations={}))
    suite = RegressionSuite(data=data, config=config)
    result = suite.fit()
    table = performance_latex_table(
        result.models, model_id="m9", outcomes=outcomes, performance_type="relative"
    )
    assert r"\textbf{log\textsubscript{10}[1 + PP(top 10\%)]}" in table
    assert r"$\log_{10}[1+\text{Median coauthors}]$" in table
    assert r"$\log_{10}[1+\text{Domestic mobility}]$" in table
    assert r"log\textsubscript{10}[1 + PP(top 5\%)]" not in table
    assert "without rescaling" in table
    assert "transformed outcome units" in table
    assert "mwPR effects are expressed in percentile points" in table
    comparison = model_comparison_latex_table(
        result.models, dependent_variable="pp_top_10", model_ids=("m6", "m9")
    )
    assert "\nDomestic mobility &" in comparison
    assert "\n" + r"$\log_{10}[1+\text{Domestic mobility}]$ &" in comparison

    raw_table = descriptive_statistics_latex_table(legacy.data)
    assert descriptive_statistics_latex_table(suite.data) == raw_table
    assert "\nMedian coauthors\n" in raw_table
    assert r"$\ln(1+\text{Median coauthors})$" not in raw_table
    legacy_table = performance_latex_table(
        legacy.fit().models, model_id="m9", outcomes=outcomes, performance_type="relative"
    )
    assert r"$\ln(1+\text{Median coauthors})$" in legacy_table
    assert r"\log_{10}" not in legacy_table

    plot = Model9InbreedingPredictionPlot.from_result(result=result)
    try:
        assert plot.axes[1].get_title(loc="left") == r"$\log_{10}[1+\text{PP(top 10%)}]$"
        transformed = plot.data.predictions.query("dependent_variable == 'pp_top_10'")
        assert transformed.estimate.between(0, np.log10(2)).all()
        raw = plot.data.predictions.query("dependent_variable == 'pp_top_5'")
        assert raw.estimate.gt(1).all()
        plot.figure.canvas.draw()
    finally:
        plt.close(plot.figure)


def test_missing_coefficients_are_text_not_invalid_numeric_cells() -> None:
    """Keep absent estimates out of the siunitx number parser."""
    assert format_coefficient_cells(None) == ["{--}"] * 3
