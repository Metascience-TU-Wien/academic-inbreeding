# Copyright © 2026 TU Wien

"""Fit the M9 covariate influence analyses on a common analytical sample."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from hashlib import file_digest
from pathlib import Path

import pandas as pd

from acib.constants import (
    ABSOLUTE_P_TOP_1,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_10,
    FIRST_YEAR,
    HAZEN_PERCENTILE,
    N_PUBLIC,
    PP_TOP_1,
    PP_TOP_5,
    PP_TOP_10,
)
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
    FIELD_SHARE_TERMS,
    INBREEDING_COEFFICIENT_TERM,
    INBREEDING_MODEL_TERM,
    INTERNATIONAL_MOBILITY_SHARE,
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_COAUTHORS_50,
)
from acib.regression.data import model_frame
from acib.regression.input import read_table
from acib.regression.schemas import RegressionInputOutputSchema
from acib.regression.specs import RegressionModelSpec
from acib.regression.suite import RegressionSuite, RegressionSuiteResult
from acib.regression.transformations import transform_formula

OUTCOME_ORDER = (
    HAZEN_PERCENTILE,
    PP_TOP_10,
    PP_TOP_5,
    PP_TOP_1,
    N_PUBLIC,
    ABSOLUTE_P_TOP_10,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_1,
)
SINGLE_ADJUSTMENT = "single_adjustment"
LEAVE_ONE_OUT = "leave_one_out"
_M9 = "m9"
_M10 = "m10"
_UNADJUSTED = "unadjusted"
_ZERO_TOLERANCE = 1e-12
_NB_INBREEDING_AME = "AME[is_inbred]"


@dataclass(frozen=True, slots=True)
class _Block:
    """Keep the identifier, display name, and M9 terms of one adjustment together."""

    key: str
    label: str
    terms: tuple[str, ...]


_BLOCKS = (
    _Block("age", "Academic age", (PUBLICATION_HISTORY_YEARS,)),
    _Block("title", "Academic title", (ACADEMIC_TITLE_MODEL_TERM,)),
    _Block("coaffiliation", "Co-affiliation share", (COAFFILIATION_PUBLICATION_SHARE,)),
    _Block("median_coauthors", "Median coauthors", (LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,)),
    _Block(
        "coauthor_core",
        "Coauthor core size and majority coverage",
        (N_COAUTHORS_50, COAUTHORS_50_REACHABLE),
    ),
    _Block("domestic", "Domestic mobility share", (DOMESTIC_MOBILITY_SHARE,)),
    _Block("international", "International mobility share", (INTERNATIONAL_MOBILITY_SHARE,)),
    _Block("first_year", "First publication year", (FIRST_YEAR,)),
    _Block("asjc", "ASJC field shares", (FIELD_SHARE_TERMS,)),
)


def _without_id(block: _Block) -> str:
    return _M10 if block.key == "international" else f"without_{block.key}"


def _analysis_rows(analysis: str) -> tuple[tuple[str, str], ...]:
    if analysis == SINGLE_ADJUSTMENT:
        return (
            (_UNADJUSTED, "Unadjusted"),
            *((f"only_{block.key}", f"{block.label} only") for block in _BLOCKS),
            (_M9, "Fully adjusted (M9)"),
        )
    return (
        (_M9, "Fully adjusted (M9)"),
        *(
            (
                _without_id(block),
                f"Without {block.label}" + (" (M10)" if _without_id(block) == _M10 else ""),
            )
            for block in _BLOCKS
        ),
        (_UNADJUSTED, "Unadjusted"),
    )


def _comparison_config(config: RegressionSuiteConfig) -> RegressionSuiteConfig:
    """Derive each comparison from validated published M9 and M10 terms."""
    specs = {spec.model_id: spec for spec in config.model_specs}
    expected_terms = {INBREEDING_MODEL_TERM, *(term for block in _BLOCKS for term in block.terms)}
    if _M9 not in specs or set(specs[_M9].terms) != expected_terms:
        raise ValueError(
            "Covariate influence requires the current mobility-share M9 specification."
        )
    m9 = specs[_M9]
    expected_m10 = tuple(term for term in m9.terms if term != INTERNATIONAL_MOBILITY_SHARE)
    if _M10 not in specs or specs[_M10].terms != expected_m10:
        raise ValueError("M10 must omit only international mobility share from M9.")
    expected_models = {
        outcome: "nb" if outcome == N_PUBLIC else "olshc3" for outcome in OUTCOME_ORDER
    }
    if (
        set(config.dependent_variables) != set(OUTCOME_ORDER)
        or config.model_types != expected_models
        or config.covariance_type not in (None, "HC3")
    ):
        raise ValueError("Covariate influence requires the eight benchmark HC3 outcomes.")
    expected_transformations = dict.fromkeys(
        (
            PP_TOP_10,
            PP_TOP_5,
            PP_TOP_1,
            ABSOLUTE_P_TOP_10,
            ABSOLUTE_P_TOP_5,
            ABSOLUTE_P_TOP_1,
            COAFFILIATION_PUBLICATION_SHARE,
            MEDIAN_COAUTHORS_PER_PUBLICATION,
            N_COAUTHORS_50,
        ),
        "log10",
    )
    # Other model-specific transforms may be declared by the full benchmark profile.
    relevant = expected_transformations.keys() | set(OUTCOME_ORDER) | expected_terms
    applied = {
        column: method for column, method in config.transformations.items() if column in relevant
    }
    if applied != expected_transformations:
        raise ValueError("Use the plain log10 PP-and-P profile, without percentage rescaling.")
    single = tuple(
        RegressionModelSpec(f"only_{block.key}", (INBREEDING_MODEL_TERM, *block.terms))
        for block in _BLOCKS
    )
    omissions = tuple(
        RegressionModelSpec(
            _without_id(block), tuple(term for term in m9.terms if term not in block.terms)
        )
        for block in _BLOCKS
    )
    return replace(
        config,
        dependent_variables=OUTCOME_ORDER,
        model_specs=(
            RegressionModelSpec(_UNADJUSTED, (INBREEDING_MODEL_TERM,)),
            *single,
            m9,
            *omissions,
        ),
    )


def fit_covariate_influence(
    data: pd.DataFrame, config: RegressionSuiteConfig
) -> RegressionSuiteResult:
    """Fit the independent adjustments and omissions using the same ordered M9 cases.

    :param data: Canonical regression input, with original outcomes.
    :param config: Analysis settings of the corresponding published benchmark.
    :return: Twenty fitted specifications per configured outcome.
    :raises ValueError: If the benchmark is incompatible or any fit would use fewer cases.
    """
    comparison = _comparison_config(config)
    suite = RegressionSuite(data=data, config=comparison)
    m9 = next(spec for spec in comparison.model_specs if spec.model_id == _M9)
    for outcome in comparison.dependent_variables:
        formula = transform_formula(m9.formula(outcome, data=suite.data), config.transformations)
        frame = model_frame(suite.data, formula=formula, drop_missing=True)
        if not frame.index.equals(suite.data.index) or frame.empty:
            raise ValueError(f"{outcome!r} does not have the full configured cohort in M9.")
    result = suite.fit()
    expected = len(comparison.model_specs) * len(comparison.dependent_variables)
    if len(result.models) != expected or any(
        not model.model_data.index.equals(suite.data.index)
        or int(model.fit.nobs) != len(suite.data)
        for model in result.models.values()
    ):
        raise ValueError("Not every comparison model used the same ordered analytical sample.")
    return result


def summarize_covariate_influence(coefficients: pd.DataFrame) -> pd.DataFrame:
    """Summarize inbreeding contrasts with signed attenuation and omission differences.

    :param coefficients: Complete regression coefficient and marginal-effect records.
    :return: Tidy effect rows, including a denominator diagnostic for each outcome.
    """
    publications = coefficients["dependent_variable"].eq(N_PUBLIC)
    contrasts = coefficients.loc[
        (publications & coefficients["term"].eq(_NB_INBREEDING_AME))
        | (~publications & coefficients["term"].eq(INBREEDING_COEFFICIENT_TERM))
    ].set_index(["dependent_variable", "model_id"], verify_integrity=True)
    rows = []
    for analysis in (SINGLE_ADJUSTMENT, LEAVE_ONE_OUT):
        for order, (model_id, label) in enumerate(_analysis_rows(analysis), start=1):
            for outcome in OUTCOME_ORDER:
                row = contrasts.loc[(outcome, model_id)].to_dict()
                base = contrasts.loc[(outcome, _UNADJUSTED)]
                reference = contrasts.loc[(outcome, _M9)]
                denominator = float(base["estimate"])
                undefined = abs(denominator) <= _ZERO_TOLERANCE
                unstable = base["conf_low"] <= 0 <= base["conf_high"]
                estimate = float(row["estimate"])
                rows.append(
                    {
                        **row,
                        "dependent_variable": outcome,
                        "model_id": model_id,
                        "analysis": analysis,
                        "adjustment": label,
                        "display_order": order,
                        "unadjusted_estimate": denominator,
                        "m9_estimate": reference["estimate"],
                        "unadjusted_conf_low": base["conf_low"],
                        "unadjusted_conf_high": base["conf_high"],
                        "attenuation_pct": (
                            None if undefined else 100 * (1 - estimate / denominator)
                        ),
                        "attenuation_status": (
                            "undefined" if undefined else "unstable" if unstable else "stable"
                        ),
                        "sign_reversal": bool(estimate * denominator < 0),
                        "difference_from_m9": (
                            estimate - reference["estimate"] if analysis == LEAVE_ONE_OUT else None
                        ),
                    }
                )
    return pd.DataFrame(rows)


def rank_covariate_influence(effects: pd.DataFrame) -> pd.DataFrame:
    """Rank signed attenuation and absolute omission differences separately by outcome.

    :param effects: Ordered, reportable effects from both influence analyses.
    :return: Rankable individual adjustments and omissions, with their signed results.
    """
    candidates = effects.loc[~effects["model_id"].isin((_UNADJUSTED, _M9))].copy()
    single = candidates["analysis"].eq(SINGLE_ADJUSTMENT)
    candidates = candidates.loc[~single | candidates["attenuation_status"].eq("stable")].copy()
    candidates["ranking_value"] = candidates["attenuation_pct"].where(
        candidates["analysis"].eq(SINGLE_ADJUSTMENT), candidates["difference_from_m9"].abs()
    )
    groups = ["analysis", "dependent_variable"]
    candidates = candidates.sort_values(
        [*groups, "ranking_value", "display_order"], ascending=[True, True, False, True]
    )
    candidates["rank"] = candidates.groupby(groups, sort=False).cumcount() + 1
    return candidates.reset_index(drop=True)


def run_covariate_influence(
    config_path: str | Path, *, validate_paths: bool = False, print_model_summaries: bool = False
) -> None:
    """Run the explicitly selected sensitivity mode without replacing baseline outputs.

    :param config_path: Existing plain-log10 aligned mobility-share configuration.
    :param validate_paths: Check configured paths needed by this invocation before reading them.
    :param print_model_summaries: Whether to print the fitted model summaries.
    :raises FileExistsError: If the dedicated sensitivity directory already exists.
    :raises FileNotFoundError: If the regression input is absent and rebuild is disabled.
    """
    from acib.pipeline.dependencies import ensure_stage_dependencies
    from acib.regression.covariate_influence_report import write_influence_reports

    config = load_regression_config(config_path)
    outputs = config.outputs.covariate_influence
    if outputs.directory.exists():
        raise FileExistsError(f"Covariate influence outputs already exist: {outputs.directory}")
    analysis_config = regression_suite_config_from_pipeline_config(config)
    _comparison_config(analysis_config)
    input_path = config.outputs.regression_input
    if not input_path.is_file():
        if not config.rebuild_input:
            config.check_regression_input_exists()
        ensure_stage_dependencies("regression", config_path)
        if validate_paths:
            config.check_paths_exist()
        built = build_regression_inputs_from_config(config, write_outputs=False)
        write_table(built.regression_input, input_path)
    if validate_paths:
        config.check_regression_input_exists()
    data = RegressionInputOutputSchema.validate(read_table(input_path), lazy=True)
    with input_path.open("rb") as stream:
        input_sha256 = file_digest(stream, "sha256").hexdigest()
    result = fit_covariate_influence(data, analysis_config)
    if print_model_summaries or config.print_model_summaries:
        result.print_model_summaries()
    coefficients = result.coefficients
    effects = summarize_covariate_influence(coefficients)
    outputs.directory.mkdir(parents=True, exist_ok=False)
    write_table(coefficients, outputs.model_coefficients)
    write_table(result.fit_statistics, outputs.model_fit_statistics)
    write_table(effects, outputs.covariate_influence_effects)
    write_table(rank_covariate_influence(effects), outputs.covariate_influence_rankings)
    outputs.covariate_influence_metadata.write_text(
        json.dumps(
            {
                "config_path": str(config_path),
                "regression_input": str(input_path),
                "regression_input_sha256": input_sha256,
                "observations_per_model": int(effects["n_obs"].iloc[0]),
                "fitted_model_count": len(result.models),
                "outcome_transformations": {
                    outcome: result.models[(outcome, _M9)].outcome_transformation
                    for outcome in OUTCOME_ORDER
                },
                "attenuation_zero_tolerance": _ZERO_TOLERANCE,
                "attenuation_instability_rule": "Unadjusted 95% confidence interval contains zero.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_influence_reports(result, effects, outputs)
