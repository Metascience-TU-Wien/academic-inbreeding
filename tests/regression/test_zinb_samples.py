# Copyright © 2026 TU Wien

"""Characterize the estimator inputs shared by both ZINB entry points."""

from typing import Any

import pandas as pd
import pytest

from acib.regression import models, suite
from acib.regression.analysis_config import RegressionSuiteConfig
from acib.regression.models import batch
from acib.regression.models.specs import RegressionModelSpec


class _ReachedEstimator(Exception):
    """Stop after receiving the estimator inputs."""


@pytest.mark.parametrize(
    ("entry_point", "drop_missing", "drop_missing_outcomes", "expected_index"),
    [
        ("function", True, False, [40]),
        ("function", False, False, [40, 20, 30, 10]),
        ("suite", True, False, [40]),
        ("suite", False, False, [40, 20, 30, 10]),
        ("suite", False, True, [40, 30, 10]),
    ],
)
def test_zinb_inflation_columns_preserve_sample_and_order(
    entry_point: str,
    drop_missing: bool,
    drop_missing_outcomes: bool,
    expected_index: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain aligned rows and transformed inflation inputs at the fit boundary."""
    data = pd.DataFrame(
        {
            "y": [2.0, None, 4.0, 0.0],
            "x": [1.0, 2.0, None, 4.0],
            "median_coauthors_per_publication": [4.0, 1.0, 3.0, None],
        },
        index=[40, 20, 30, 10],
    )
    spec = RegressionModelSpec("example", ("x",))
    transformations = {"median_coauthors_per_publication": "log10"}
    inflation = "median_coauthors_per_publication + x"
    transformed = "log10_1p_median_coauthors_per_publication"

    def inspect_fit(**kwargs: Any) -> None:
        model_data = kwargs["data"]
        assert model_data.index.tolist() == expected_index
        assert model_data.columns.tolist() == ["x", "y", transformed]
        assert kwargs["inflation_formula"] == f"{transformed} + x"
        assert model_data.loc[40, transformed] == pytest.approx(0.6989700043360189)
        raise _ReachedEstimator

    with pytest.raises(_ReachedEstimator):
        if entry_point == "function":
            monkeypatch.setattr(batch, "fit_regression_model", inspect_fit)
            models.fit_regression_models(
                data=data,
                dependent_variables=["y"],
                model_specs=[spec],
                drop_missing=drop_missing,
                model_type="zinb",
                zinb_inflation_formulas={"y": inflation},
                transformations=transformations,
            )
        else:
            monkeypatch.setattr(suite, "fit_regression_model", inspect_fit)
            suite.RegressionSuite(
                data=data,
                config=RegressionSuiteConfig(
                    dependent_variables=("y",),
                    model_specs=(spec,),
                    model_types={"y": "zinb"},
                    drop_missing=drop_missing,
                    zinb_inflation_formulas={"y": inflation},
                    transformations=transformations,
                ),
            ).fit(drop_missing_outcomes=drop_missing_outcomes)
