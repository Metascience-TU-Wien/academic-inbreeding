# Copyright © 2026 TU Wien

"""Extract and compare the actual M9 designs without changing fitted specifications."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import file_digest
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from acib.constants import FIRST_YEAR, HAZEN_PERCENTILE, TITLE
from acib.mobility.constants import (
    COAFFILIATION_PUBLICATION_SHARE,
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    PUBLICATION_HISTORY_YEARS,
)
from acib.regression.analysis_config import (
    RegressionSuiteConfig,
    regression_suite_config_from_pipeline_config,
)
from acib.regression.build import build_regression_inputs_from_config, write_table
from acib.regression.config import load_regression_config
from acib.regression.constants import (
    ACADEMIC_TITLE_MODEL_TERM,
    COAUTHORS_50_REACHABLE,
    DOMESTIC_MOBILITY_SHARE,
    INBREEDING_COEFFICIENT_TERM,
    INTERNATIONAL_MOBILITY_SHARE,
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    LOG1P_N_COAUTHORS_50,
    N_COAUTHORS_50,
)
from acib.regression.fields import field_share_columns
from acib.regression.input import read_table
from acib.regression.latex import TITLE_ORDER, TITLE_REFERENCE
from acib.regression.schemas import RegressionInputOutputSchema
from acib.regression.suite import RegressionSuite
from acib.regression.transformations import transformed_column

if TYPE_CHECKING:
    from acib.regression.models.fitted import FittedRegressionModel

MODEL_ID = "m9"
INTERCEPT = "Intercept"
_RAW_SOURCE_BY_PREDICTOR = {
    COAFFILIATION_PUBLICATION_SHARE: COAFFILIATION_PUBLICATION_SHARE,
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION: MEDIAN_COAUTHORS_PER_PUBLICATION,
    LOG1P_N_COAUTHORS_50: N_COAUTHORS_50,
}


@dataclass(frozen=True, slots=True)
class CorrelationDesign:
    """Keep ordered M9 predictor matrices on exactly the same analytical rows."""

    fitted: pd.DataFrame
    manuscript: pd.DataFrame
    raw: pd.DataFrame
    compact: tuple[str, ...]
    fitted_title_reference: str
    field_reference: str
    fit: FittedRegressionModel


def _exog(model: FittedRegressionModel) -> pd.DataFrame:
    """Extract the fitted design and verify row identity, not just row count."""
    fit = model.fit.model
    if not model.model_data.index.equals(pd.Index(fit.data.row_labels)):
        raise ValueError(f"{model.dependent_variable!r} has unexpected fitted M9 rows.")
    return pd.DataFrame(
        fit.exog, index=model.model_data.index, columns=fit.exog_names[: fit.exog.shape[1]]
    )


def _title_columns(reference: str, categories: tuple[str, ...]) -> dict[str, str]:
    return {
        level: f"{ACADEMIC_TITLE_MODEL_TERM}[T.{level}]"
        for level in (*TITLE_ORDER, TITLE_REFERENCE)
        if level in categories and level != reference
    }


def fit_correlation_design(data: pd.DataFrame, config: RegressionSuiteConfig) -> CorrelationDesign:
    """Fit only M9 and extract its common design and a Full Prof. presentation basis.

    :param data: Canonical regression input, with original outcomes.
    :param config: Configured regression spec, outcomes, and transformations.
    :return: Actual design, presentation-only title reparameterization, and raw comparison.
    :raises ValueError: If M9 is incompatible or fitted designs or cohorts differ.
    """
    specs = tuple(spec for spec in config.model_specs if spec.model_id == MODEL_ID)
    if len(specs) != 1 or HAZEN_PERCENTILE not in config.dependent_variables:
        raise ValueError("Correlation analysis requires M9 with mwPR as a configured outcome.")
    suite = RegressionSuite(data=data, config=replace(config, model_specs=specs))
    result = suite.fit()
    if len(result.models) != len(config.dependent_variables):
        raise ValueError("M9 could not fit every configured outcome.")
    anchor = result.models[(HAZEN_PERCENTILE, MODEL_ID)]
    actual = _exog(anchor)
    if not actual.index.is_unique or not actual.index.equals(suite.data.index):
        raise ValueError("M9 does not cover the full configured cohort.")
    for model in result.models.values():
        comparison = _exog(model)
        if not (
            actual.index.equals(comparison.index) and actual.columns.equals(comparison.columns)
        ):
            raise ValueError(
                f"M9 design or analytical rows differ for {model.dependent_variable!r}."
            )
        # NB centers first publication year internally. This changes neither
        # correlations nor the auxiliary regressions with an intercept.
        center = (model.mle_diagnostics or {}).get("mle_centered_first_year")
        expected = (
            actual.assign(**{FIRST_YEAR: actual[FIRST_YEAR] - center})
            if pd.notna(center)
            else actual
        )
        if not np.allclose(expected.to_numpy(), comparison.to_numpy(), rtol=0, atol=1e-10):
            raise ValueError(f"M9 predictor values differ for {model.dependent_variable!r}.")

    raw_sources = {
        transformed_column(term, config.transformations): source
        for term, source in _RAW_SOURCE_BY_PREDICTOR.items()
    }
    coaffiliation, median, core = raw_sources
    compact = (
        INBREEDING_COEFFICIENT_TERM,
        PUBLICATION_HISTORY_YEARS,
        coaffiliation,
        median,
        core,
        COAUTHORS_50_REACHABLE,
        DOMESTIC_MOBILITY_SHARE,
        INTERNATIONAL_MOBILITY_SHARE,
        FIRST_YEAR,
    )
    categories = tuple(str(value) for value in anchor.model_data[TITLE].cat.categories)
    title_names = _title_columns("", categories)
    omitted = [level for level, name in title_names.items() if name not in actual]
    if (
        len(omitted) != 1
        or TITLE_REFERENCE not in categories
        or len(categories) != len(title_names)
    ):
        raise ValueError("M9 must use the manuscript title categories and treatment contrasts.")
    fitted_reference = omitted[0]
    fitted_titles = _title_columns(fitted_reference, categories)
    manuscript_titles = _title_columns(TITLE_REFERENCE, categories)
    field_ref = anchor.spec.field_share_reference(data=suite.data)
    fields = tuple(name for name in field_share_columns(actual) if name != field_ref)
    ordered = [*compact, *fitted_titles.values(), *fields]
    if not field_ref or set(ordered + [INTERCEPT]) != set(actual.columns):
        raise ValueError("The M9 fitted columns do not match the correlation report variables.")
    fitted = actual.loc[:, ordered]
    title_design = actual.loc[:, list(fitted_titles.values())].copy()
    title_design[title_names[fitted_reference]] = actual[INTERCEPT] - title_design.sum(axis=1)
    manuscript = pd.concat(
        [
            fitted.loc[:, list(compact)],
            title_design.loc[:, list(manuscript_titles.values())],
            fitted.loc[:, list(fields)],
        ],
        axis=1,
    )
    raw = fitted.assign(
        **{name: data.loc[fitted.index, source] for name, source in raw_sources.items()}
    )
    return CorrelationDesign(fitted, manuscript, raw, compact, fitted_reference, field_ref, anchor)


def run_correlation_analysis(config_path: str | Path, *, validate_paths: bool = False) -> None:
    """Write isolated M9 correlation diagnostics for an explicitly selected profile.

    :param config_path: Pipeline TOML with a compatible M9 specification.
    :param validate_paths: Check the configured paths needed by this invocation before reading.
    :raises FileExistsError: If the dedicated output directory already exists.
    :raises FileNotFoundError: If the regression input is unavailable and cannot be built.
    """
    from acib.pipeline.dependencies import ensure_stage_dependencies
    from acib.regression.correlation.report import write_correlation_reports

    config = load_regression_config(config_path)
    outputs = config.outputs.correlation_analysis
    if outputs.directory.exists():
        raise FileExistsError(f"Correlation outputs already exist: {outputs.directory}")
    path = config.outputs.regression_input
    if not path.is_file():
        if not config.rebuild_input:
            config.check_regression_input_exists()
        ensure_stage_dependencies("regression", config_path)
        if validate_paths:
            config.check_paths_exist()
        built = build_regression_inputs_from_config(config, write_outputs=False)
        write_table(RegressionInputOutputSchema.validate(built.regression_input, lazy=True), path)
    if validate_paths:
        config.check_regression_input_exists()
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    data = RegressionInputOutputSchema.validate(read_table(path), lazy=True)
    design = fit_correlation_design(data, regression_suite_config_from_pipeline_config(config))
    write_correlation_reports(design, config, config_path=config_path, input_digest=digest)
