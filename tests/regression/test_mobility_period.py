# Copyright © 2026 TU Wien

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from acib.regression.analysis_config import RegressionSuiteConfig
from acib.regression.config import RegressionOutputs
from acib.regression.input import aggregate_regression_input
from acib.regression.schemas import (
    RegressionInputOutputSchema,
    RegressionMobilityAuthorInputSchema,
)
from acib.regression.specs import (
    MODEL9_PERIOD_TERMS,
    MODEL9_REFERENCE_TERMS,
    PAPER_REGRESSION_MODEL_TERMS,
    RegressionModelSpec,
    regression_model_specs,
)
from acib.regression.suite import RegressionSuite


def test_period_fields_are_aggregated_without_changing_observed_mobility() -> None:
    publications = pd.DataFrame(
        {
            "sc_id": [101, 101, 202],
            "n_away_years_domestic": [1, 1, 0],
            "n_away_years_abroad": [2, 2, 3],
            "n_away_years_domestic_period": [4, 4, 0],
            "n_away_years_abroad_period": [7, 7, 5],
            "n_author_away_years_domestic": [3, 3, 0],
            "n_author_away_years_abroad": [5, 5, 6],
            "n_author_away_years_domestic_period": [6, 6, 0],
            "n_author_away_years_abroad_period": [8, 8, 9],
            "n_unique": [2, 2, 1],
        }
    )

    result = aggregate_regression_input(publications).set_index("sc_id")

    assert result.loc[101, "n_away_years_domestic"] == 1
    assert result.loc[101, "n_away_years_abroad"] == 2
    assert result.loc[101, "n_away_years_domestic_period"] == 4
    assert result.loc[101, "n_away_years_abroad_period"] == 7
    assert result.loc[202, "n_away_years_domestic_period"] == 0
    assert result.loc[202, "n_away_years_abroad_period"] == 5
    assert result.loc[101, "n_author_away_years_domestic"] == 3
    assert result.loc[101, "n_author_away_years_abroad"] == 5
    assert result.loc[101, "n_author_away_years_domestic_period"] == 6
    assert result.loc[101, "n_author_away_years_abroad_period"] == 8
    assert result.loc[202, "n_author_away_years_domestic"] == 0
    assert result.loc[202, "n_author_away_years_abroad"] == 6
    for column in (
        "n_author_away_years_domestic",
        "n_author_away_years_abroad",
        "n_author_away_years_domestic_period",
        "n_author_away_years_abroad_period",
    ):
        assert pd.api.types.is_integer_dtype(result[column])


@pytest.mark.parametrize("invalid_value", [-1, 1.5, np.nan])
def test_author_mobility_aggregation_rejects_invalid_counts(invalid_value: float) -> None:
    publications = pd.DataFrame(
        {
            "sc_id": [101],
            "n_author_away_years_domestic": [invalid_value],
            "n_author_away_years_abroad": [0],
            "n_author_away_years_domestic_period": [0],
            "n_author_away_years_abroad_period": [0],
        }
    )

    with pytest.raises(ValueError, match="nonnegative integer"):
        aggregate_regression_input(publications)


def test_m9_uses_author_observed_and_m9_period_uses_author_period_terms() -> None:
    specs = {spec.model_id: spec.terms for spec in regression_model_specs()}
    period_terms = specs["m9_period"]

    assert period_terms == MODEL9_PERIOD_TERMS
    assert "n_author_away_years_domestic_period" in period_terms
    assert "n_author_away_years_abroad_period" in period_terms
    assert "n_author_away_years_domestic" not in period_terms
    assert "n_author_away_years_abroad" not in period_terms
    assert "n_away_years_domestic_period" not in period_terms
    assert "n_away_years_abroad_period" not in period_terms
    assert specs["m9"] == (*MODEL9_REFERENCE_TERMS, "n_coauthors_50", "coauthors_50_reachable")
    assert "n_author_away_years_domestic" in specs["m9"]
    assert "n_author_away_years_abroad" in specs["m9"]
    assert "n_away_years_domestic" not in specs["m9"]
    assert "n_away_years_abroad" not in specs["m9"]
    assert specs["m9_reference"] == MODEL9_REFERENCE_TERMS
    assert "n_author_away_years_domestic" in specs["m9_log_robustness"]
    assert specs["m9"] != period_terms
    assert len(PAPER_REGRESSION_MODEL_TERMS) == 10


def test_regression_mobility_contract_requires_period_producer_fields() -> None:
    proxy = pd.DataFrame(
        {
            "sc_id": [101],
            "author_ids": [1001],
            "is_inbreeding_proxy": [True],
            "first_date": ["2000-01-01"],
            "median_coauthors_per_publication": [2.0],
            "n_away_years_domestic_period": [3],
            "n_away_years_abroad_period": [5],
            "n_author_away_years_domestic": [2],
            "n_author_away_years_abroad": [4],
            "n_author_away_years_domestic_period": [3],
            "n_author_away_years_abroad_period": [6],
        }
    )

    validated = RegressionMobilityAuthorInputSchema.validate(proxy, lazy=True)

    assert validated.loc[0, "n_away_years_domestic_period"] == 3
    assert validated.loc[0, "n_away_years_abroad_period"] == 5
    assert validated.loc[0, "n_author_away_years_domestic"] == 2
    assert validated.loc[0, "n_author_away_years_abroad_period"] == 6
    with pytest.raises(SchemaErrors):
        RegressionMobilityAuthorInputSchema.validate(
            proxy.drop(columns="n_author_away_years_abroad_period"),
            lazy=True,
        )
    with pytest.raises(SchemaErrors):
        RegressionMobilityAuthorInputSchema.validate(
            proxy.assign(n_author_away_years_domestic_period=-1),
            lazy=True,
        )


def test_regression_input_contract_requires_nonnegative_period_fields() -> None:
    regression_input = pd.DataFrame(
        {
            "sc_id": [101],
            "is_inbred": [True],
            "title": ["Univ.-Prof."],
            "n_coauthors_50": [2],
            "coauthors_50_reachable": [1],
            "median_coauthors_per_publication": [2.0],
            "n_away_years_domestic_period": [4],
            "n_away_years_abroad_period": [7],
            "n_author_away_years_domestic": [3],
            "n_author_away_years_abroad": [5],
            "n_author_away_years_domestic_period": [6],
            "n_author_away_years_abroad_period": [8],
        }
    )

    validated = RegressionInputOutputSchema.validate(regression_input, lazy=True)

    assert validated.loc[0, "n_away_years_domestic_period"] == 4
    assert validated.loc[0, "n_author_away_years_domestic"] == 3
    assert validated.loc[0, "n_author_away_years_abroad_period"] == 8
    with pytest.raises(SchemaErrors):
        RegressionInputOutputSchema.validate(
            regression_input.drop(columns="n_author_away_years_domestic"),
            lazy=True,
        )
    with pytest.raises(SchemaErrors):
        RegressionInputOutputSchema.validate(
            regression_input.assign(n_author_away_years_abroad_period=-1),
            lazy=True,
        )


def test_m9_period_writes_separate_results_with_mobility_label_and_note(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(90210)
    count = 100
    domestic_period = np.arange(count) % 7
    abroad_period = (np.arange(count) * 3) % 11
    domestic_observed = np.arange(count) % 5
    abroad_observed = (np.arange(count) * 2) % 9
    data = pd.DataFrame(
        {
            "hazen_perc_med": (
                45 + 1.1 * domestic_period - 0.7 * abroad_period + rng.normal(scale=3.0, size=count)
            ),
            "is_inbred": np.arange(count) % 2 == 0,
            "title": ["Full Prof."] * count,
            "academic_age": np.arange(count) % 20 + 1,
            "first_year": np.arange(count) % 30 + 1980,
            "n_author_away_years_domestic": domestic_observed,
            "n_author_away_years_abroad": abroad_observed,
            "n_author_away_years_domestic_period": domestic_period,
            "n_author_away_years_abroad_period": abroad_period,
        }
    )
    config = RegressionSuiteConfig(
        dependent_variables=("hazen_perc_med",),
        model_specs=(
            RegressionModelSpec(
                "m9",
                ("n_author_away_years_domestic", "n_author_away_years_abroad"),
            ),
            RegressionModelSpec(
                "m9_period",
                (
                    "n_author_away_years_domestic_period",
                    "n_author_away_years_abroad_period",
                ),
            ),
        ),
        model_types={"hazen_perc_med": "ols"},
        relative_performance_outcomes=("hazen_perc_med",),
        absolute_performance_outcomes=(),
        outcome_aliases={"hazen_perc_med": "mwPR"},
        exclude_titles=(),
    )
    result = RegressionSuite(data=data, config=config).fit()
    outputs = RegressionOutputs(tmp_path)

    result.write_model9_period_outputs(outputs=outputs)

    assert outputs.model9_period_coefficients.is_file()
    assert outputs.model9_period_fit_statistics.is_file()
    assert outputs.model9_period_formulas.is_file()
    assert outputs.model9_period_summaries.is_file()
    assert outputs.model9_period_latex.is_file()
    coefficients = pd.read_csv(outputs.model9_period_coefficients)
    assert set(coefficients["term"]) == {
        "Intercept",
        "n_author_away_years_domestic_period",
        "n_author_away_years_abroad_period",
    }
    latex = outputs.model9_period_latex.read_text()
    assert "International mobility period (author affiliation)" in latex
    assert "n_author_away_years_abroad_period" in outputs.model9_period_formulas.read_text()
    assert "infer intervening years" in latex
    assert "beyond observed endpoints" in latex
    latex_tables = result.latex_tables_for_data(data=data)
    reference_latex = latex_tables["research_performance_m9.tex"]
    assert "Domestic mobility (author affiliation)" in reference_latex
    assert "International mobility (author affiliation)" in reference_latex
    comparison_latex = latex_tables["model_comparison_hazen_perc_med.tex"]
    assert "Domestic mobility period (author affiliation)" in comparison_latex
    assert "International mobility period (author affiliation)" in comparison_latex
    assert np.isfinite(pd.read_csv(outputs.model9_period_fit_statistics)["aic"]).all()
