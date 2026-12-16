# Copyright © 2026 TU Wien

"""Execute regression input construction and configured model fitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import structlog

from acib.constants import N_PUBLIC
from acib.regression.analysis_config import (
    RegressionSuiteConfig,
    regression_suite_config_from_pipeline_config,
)
from acib.regression.authorship.outcomes import (
    AUTHORSHIP_OUTCOMES,
    build_authorship_regression_inputs,
)
from acib.regression.build import (
    build_regression_inputs_from_config,
    write_regression_input_artifacts,
    write_table,
)
from acib.regression.config import RegressionConfig, load_regression_config
from acib.regression.data import required_columns_from_formula
from acib.regression.input import read_table
from acib.regression.schemas import (
    ProfessorArticleOutputSchema,
    RegressionInputOutputSchema,
)
from acib.regression.suite import RegressionSuite, RegressionSuiteResult

_logger = structlog.getLogger(__name__)


def run_regression_suite(
    config: RegressionConfig,
    *,
    write_outputs: bool = True,
    print_model_summaries: bool = False,
    single_first_last: bool = False,
) -> RegressionSuiteResult:
    """Build or load regression inputs and fit the configured model suite.

    :param config: Resolved regression inputs, outputs, and scientific options.
    :param write_outputs: Whether to write configured model and report artifacts.
    :param print_model_summaries: Print all fitted summaries before writing.
    :param single_first_last: Fit only the supplementary authorship-restricted comparison.
    :return: Fitted regression suite and model diagnostics.
    :raises FileNotFoundError: If a required input artifact is missing.
    :raises KeyError: If a configured outcome or required authorship column is missing.
    :raises ValueError: If the comparison would also modify an explanatory variable.
    """
    outputs = config.outputs.single_first_last if single_first_last else config.outputs
    _logger.info(
        "Starting regression workflow",
        output_paths=[str(path) for path in outputs.all_paths()],
        rebuild_input=config.rebuild_input,
        single_first_last=single_first_last,
    )
    asjc_diagnostics = None
    if config.rebuild_input:
        built_inputs = build_regression_inputs_from_config(
            config, write_outputs=not single_first_last
        )
        regression_input = built_inputs.regression_input
        professor_articles = built_inputs.professor_articles
        asjc_diagnostics = built_inputs.field_shares.diagnostics
    else:
        config.check_regression_input_exists()
        regression_input = RegressionInputOutputSchema.validate(
            read_table(config.outputs.regression_input), lazy=True
        )
        professor_articles = None
        article_path = config.outputs.professor_article_input
        if article_path.is_file():
            professor_articles = ProfessorArticleOutputSchema.validate(
                read_table(article_path), lazy=True
            )
        elif single_first_last:
            raise FileNotFoundError(
                f"Authorship comparison requires {article_path}; rebuild regression inputs."
            )
        diagnostics_path = config.outputs.asjc_field_share_diagnostics
        if single_first_last and write_outputs and diagnostics_path.is_file():
            asjc_diagnostics = read_table(diagnostics_path)

    if single_first_last:
        assert professor_articles is not None
        regression_input, professor_articles = build_authorship_regression_inputs(
            regression_input, professor_articles
        )
        RegressionInputOutputSchema.validate(regression_input, lazy=True)

    missing_outcomes = set(config.dependent_variables) - set(regression_input.columns)
    if missing_outcomes:
        raise KeyError(
            "Regression input is missing configured outcome(s): "
            + ", ".join(sorted(missing_outcomes))
        )

    suite_config = regression_suite_config_from_pipeline_config(config)
    if single_first_last:
        _check_authorship_covariates(suite_config)
    _logger.info(
        "Fitting regression models",
        regression_rows=len(regression_input),
        dependent_variables=suite_config.dependent_variables,
        model_count=len(suite_config.model_specs),
    )
    suite = RegressionSuite(data=regression_input, config=suite_config)
    result = suite.fit(drop_missing_outcomes=single_first_last)
    if print_model_summaries or config.print_model_summaries:
        result.print_model_summaries()
    if write_outputs:
        _logger.info(
            "Writing regression outputs",
            output_paths=[str(path) for path in outputs.all_paths()],
        )
        if single_first_last:
            assert professor_articles is not None
            write_regression_input_artifacts(
                outputs,
                regression_input=regression_input,
                professor_articles=professor_articles,
                asjc_diagnostics=asjc_diagnostics,
            )
            write_table(
                _authorship_model_sample_diagnostics(suite, result, len(regression_input)),
                outputs.authorship_model_sample_diagnostics,
            )
        result.write(outputs, data=suite.data, professor_articles=professor_articles)
    _logger.info(
        "Finished regression workflow",
        fitted_model_count=len(result.models),
        output_paths=[str(path) for path in outputs.all_paths()],
    )
    return result


def _check_authorship_covariates(config: RegressionSuiteConfig) -> None:
    """Reject specifications that would use a replaced response as a control.

    :param config: Configured model specifications and inflation formulas.
    :raises ValueError: If a model also uses one of the replaced columns as a predictor.
    """
    controls = {
        column
        for spec in config.model_specs
        for term in spec.terms
        for column in required_columns_from_formula(term)
    }
    for outcome, model_type in (config.model_types or {}).items():
        if model_type == "zinb":
            controls.update(
                required_columns_from_formula(
                    (config.zinb_inflation_formulas or {}).get(outcome, "1")
                )
            )
    conflicts = controls.intersection(AUTHORSHIP_OUTCOMES)
    if conflicts:
        raise ValueError(
            "Authorship comparison cannot replace columns also used as predictors: "
            + ", ".join(sorted(conflicts))
        )


def _authorship_model_sample_diagnostics(
    suite: RegressionSuite, result: RegressionSuiteResult, baseline_rows: int
) -> pd.DataFrame:
    """Count missing responses, remaining omissions, and fitted rows by model.

    :param suite: Suite with the authorship comparison's prepared researcher data.
    :param result: Fitted models, excluding specifications with no usable rows.
    :param baseline_rows: Number of input rows before configured title exclusions.
    :return: One diagnostic row per configured outcome and specification.
    """
    records: list[dict[str, object]] = []
    no_qualifying = suite.data[N_PUBLIC].eq(0)
    for outcome in suite.config.dependent_variables:
        missing = suite.data[outcome].isna()
        for spec in suite.config.model_specs:
            model = result.models.get((outcome, spec.model_id))
            n_obs = int(model.fit.nobs) if model is not None else 0
            records.append(
                {
                    "dependent_variable": outcome,
                    "model_id": spec.model_id,
                    "baseline_rows": baseline_rows,
                    "excluded_by_title": baseline_rows - len(suite.data),
                    "rows_without_qualifying_papers": int(no_qualifying.sum()),
                    "excluded_response_missing_without_qualifying_papers": int(
                        (missing & no_qualifying).sum()
                    ),
                    "excluded_response_missing_with_qualifying_papers": int(
                        (missing & ~no_qualifying).sum()
                    ),
                    "excluded_other": int((~missing).sum()) - n_obs,
                    "n_obs": n_obs,
                    "status": "fitted" if model is not None else "no_usable_rows",
                }
            )
    return pd.DataFrame.from_records(records)


def run_regression_suite_from_config(
    *,
    config_path: str | Path,
    validate_paths: bool = False,
    write_outputs: bool = True,
    print_model_summaries: bool = False,
    single_first_last: bool = False,
) -> RegressionSuiteResult:
    """Ensure required upstream artifacts, then run the configured regression suite.

    :param config_path: Pipeline TOML file.
    :param validate_paths: Validate mode-specific required inputs before running.
    :param write_outputs: Whether to write the configured output artifacts.
    :param print_model_summaries: Print fitted summaries before output writing.
    :param single_first_last: Fit the supplementary authorship comparison instead of the baseline.
    :return: Fitted regression suite result.
    :raises KeyError: If the regression stage is not configured.
    """
    from acib.pipeline.dependencies import ensure_stage_dependencies

    ensure_stage_dependencies("regression", config_path)
    config = load_regression_config(config_path)
    if validate_paths:
        if config.rebuild_input:
            config.check_paths_exist()
        else:
            config.check_regression_input_exists()
    return run_regression_suite(
        config=config,
        write_outputs=write_outputs,
        print_model_summaries=print_model_summaries or config.print_model_summaries,
        single_first_last=single_first_last,
    )
