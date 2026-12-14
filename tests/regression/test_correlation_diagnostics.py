# Copyright © 2026 TU Wien

"""Check common-sample correlation and intercept-inclusive VIF diagnostics."""

from typing import Literal

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from acib.regression.correlation_diagnostics import (
    correlation_matrix,
    design_diagnostics,
)
from acib.regression.correlation_presentation import correlation_latex


def test_correlations_match_reference_and_keep_constants_undefined() -> None:
    """Keep the supplied ordering and match Pearson and tie-aware Spearman."""
    data = pd.DataFrame({"z": [4, 4, 2, 1, 0], "x": [2, 3, 5, 5, 1], "constant": 1})
    comparisons: tuple[tuple[Literal["pearson", "spearman"], float], ...] = (
        ("pearson", stats.pearsonr(data["z"], data["x"]).statistic),
        ("spearman", stats.spearmanr(data["z"], data["x"]).statistic),
    )
    for method, expected in comparisons:
        matrix = correlation_matrix(data, method=method)
        assert matrix.at["x", "z"] == pytest.approx(expected)
        assert matrix.at["z", "z"] == matrix.at["x", "x"] == 1
        assert matrix.loc["constant"].isna().all()
        assert matrix.columns.tolist() == data.columns.tolist()
        pd.testing.assert_frame_equal(matrix, matrix.T)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_correlations_do_not_drop_rows_pairwise(value: float) -> None:
    """Reject the entire matrix if any input value is missing or infinite."""
    predictors = pd.DataFrame({"x": [1, 4, 2, value], "y": [2, 0, 3, 1]})
    with pytest.raises(ValueError, match="finite rows"):
        correlation_matrix(predictors, method="pearson")


def test_two_predictor_vif_matches_correlation_identity() -> None:
    """An intercept makes VIF equal to 1/(1-r²) for two nonconstant predictors."""
    frame = pd.DataFrame({"x": [1000, 1002, 1004, 1006], "y": [1, 2, 6, 9]})
    pearson = correlation_matrix(frame, method="pearson")
    result = design_diagnostics(frame, pearson)
    tolerance = 1 - pearson.at["x", "y"] ** 2
    assert result.rank == result.columns == 3
    assert result.dependencies.empty
    np.testing.assert_allclose(result.vifs["tolerance"], tolerance)
    np.testing.assert_allclose(result.vifs["vif"], 1 / tolerance)
    assert result.vifs["vif_above_10"].all()
    assert result.vifs["most_correlated_predictor"].tolist() == ["y", "x"]


def test_vif_and_rank_flag_exact_dependence_and_constants() -> None:
    """Report a rank deficiency and its relations without removing predictors."""
    x = np.arange(10, dtype=float)
    frame = pd.DataFrame({"x": x, "y": 2 * x + 3, "constant": 1})
    result = design_diagnostics(frame, correlation_matrix(frame, method="pearson"))
    assert result.rank == 2 and result.columns == 4
    assert result.vifs["status"].tolist() == [
        "linear_dependency",
        "linear_dependency",
        "constant_predictor",
    ]
    assert result.vifs["vif"].iloc[:2].eq(np.inf).all()
    assert result.vifs["tolerance"].iloc[:2].eq(0).all()
    np.testing.assert_allclose(
        np.column_stack((np.ones(len(frame)), frame)) @ result.dependencies.to_numpy().T,
        0,
        atol=1e-12,
    )


def test_compact_latex_uses_fitted_labels_and_two_decimals() -> None:
    """Render the ordered lower triangle with log labels, but no p-values or stars."""
    columns = ["log10_1p_coaffiliation_publication_share", "log10_1p_n_coauthors_50"]
    matrix = pd.DataFrame([[1, 0.456], [0.456, 1]], columns=columns, index=columns)
    text = correlation_latex(
        matrix, method="Pearson", observations=7569, field_reference="med_share"
    )
    assert r"$\log_{10}[1+\text{Co-affiliation share}]$" in text
    assert r"$\log_{10}[1+\text{Coauthor core size ($>50\%$)}]$" in text
    assert text.count("0.46") == 1 and text.count("1.00") == 2
    assert r"\(n=7{,}569\))}" "\n" r"\label{tab:correlation}" in text
    assert text.count(r"\label{tab:correlation}") == 1
    assert "p-value" not in text and "textsuperscript" not in text
