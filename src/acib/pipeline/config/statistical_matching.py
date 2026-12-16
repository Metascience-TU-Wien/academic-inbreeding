# Copyright © 2026 TU Wien

"""Load statistical matching settings and the regression-owned input."""

from __future__ import annotations

from pathlib import Path

from acib.statistical_matching.config import (
    StatisticalMatchingConfig,
    StatisticalMatchingOutputs,
)
from acib.statistical_matching.constants import (
    DEFAULT_CEM_CUTPOINTS,
    DEFAULT_COVARIATES,
    DEFAULT_METHODS,
    DEFAULT_OUTCOMES,
    DEFAULT_TITLE_EXCLUSIONS,
)

from ._toml import (
    _read_config,
    _reject_stage_path_duplicates,
    _table,
)
from .paths import resolve_config_path
from .regression import (
    _load_regression_outcome_metadata,
    _load_regression_outputs,
)


def load_statistical_matching_config(path: str | Path) -> StatisticalMatchingConfig:
    """Load matching settings from the regression-owned input and metadata.

    :param path: Shared pipeline TOML file.
    :return: Resolved statistical-matching configuration.
    :raises KeyError: If producer declarations or stage outputs are missing.
    :raises TypeError: If TOML values use invalid types.
    :raises ValueError: If outcomes, settings, or paths are malformed.
    """
    raw = _read_config(path)
    section = _table(raw, "statistical_matching", required=True)
    _reject_stage_path_duplicates(
        section,
        "statistical_matching",
        ("input_path", "output_dir", "regression_input", "author_regression_input_path"),
    )
    allowed_settings = {
        "outcomes",
        "covariates",
        "methods",
        "treatment_variable",
        "treated_value",
        "estimand",
        "exclude_titles",
        "cem_cutpoints",
        "balance_threshold",
        "covariance_type",
        "drop_missing",
        "outputs",
    }
    unexpected_settings = set(section) - allowed_settings
    if unexpected_settings:
        raise ValueError(
            "Unrecognized [statistical_matching] settings: "
            + ", ".join(sorted(unexpected_settings))
        )
    regression = _table(raw, "regression", required=True)
    reg_outputs = _load_regression_outputs(_table(regression, "outputs", required=True))
    metadata = _load_regression_outcome_metadata(regression)
    outcomes = section.get("outcomes", list(DEFAULT_OUTCOMES))
    if (
        not isinstance(outcomes, list)
        or not outcomes
        or any(not isinstance(x, str) for x in outcomes)
    ):
        raise TypeError("statistical_matching.outcomes must be a nonempty string array")
    if len(set(outcomes)) != len(outcomes):
        raise ValueError("statistical_matching.outcomes must not contain duplicates")
    unknown = set(outcomes) - metadata.keys()
    if unknown:
        raise ValueError(
            "Selected outcomes lack regression metadata: " + ", ".join(sorted(unknown))
        )
    outputs_section = section.get("outputs")
    if not isinstance(outputs_section, dict):
        raise KeyError("Missing required [statistical_matching.outputs] table")
    if set(outputs_section) != {"directory"}:
        raise ValueError("[statistical_matching.outputs] must contain only 'directory'")
    output_directory = outputs_section["directory"]
    if not isinstance(output_directory, str):
        raise TypeError("[statistical_matching.outputs].directory must be a path string")
    covariates = section.get("covariates", list(DEFAULT_COVARIATES))
    methods = section.get("methods", list(DEFAULT_METHODS))
    excluded = section.get("exclude_titles", list(DEFAULT_TITLE_EXCLUSIONS))
    cutpoints = section.get("cem_cutpoints")
    if (
        not isinstance(covariates, list)
        or not covariates
        or any(not isinstance(v, str) for v in covariates)
    ):
        raise TypeError("statistical_matching.covariates must be a nonempty string array")
    if not isinstance(methods, list) or not methods or any(not isinstance(v, str) for v in methods):
        raise TypeError("statistical_matching.methods must be a nonempty string array")
    if not isinstance(excluded, list) or any(not isinstance(v, str) for v in excluded):
        raise TypeError("statistical_matching.exclude_titles must be a string array")
    parsed_cuts: dict[str, tuple[float, ...]]
    if cutpoints is None:
        parsed_cuts = {
            key: tuple(float(value) for value in values)
            for key, values in DEFAULT_CEM_CUTPOINTS.items()
        }
    else:
        if not isinstance(cutpoints, dict):
            raise TypeError("statistical_matching.cem_cutpoints must be a table")
        parsed_cuts = {}
        for key, values in cutpoints.items():
            if not isinstance(values, list) or any(
                not isinstance(v, (int, float)) or isinstance(v, bool) for v in values
            ):
                raise TypeError(f"cem_cutpoints.{key} must be a numeric array")
            parsed_cuts[key] = tuple(float(v) for v in values)
    treated = section.get("treated_value", True)
    drop_missing = section.get("drop_missing", True)
    if not isinstance(treated, bool) or not isinstance(drop_missing, bool):
        raise TypeError("treated_value and drop_missing must be TOML booleans")
    estimand = section.get("estimand", "ATT")
    treatment = section.get("treatment_variable", "is_inbred")
    covariance = section.get("covariance_type", "HC3")
    if not all(isinstance(v, str) and v for v in (estimand, treatment, covariance)):
        raise TypeError("estimand, treatment_variable, covariance_type must be nonempty strings")
    threshold = section.get("balance_threshold", 0.10)
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not threshold > 0:
        raise ValueError("statistical_matching.balance_threshold must be positive")
    return StatisticalMatchingConfig(
        input_path=reg_outputs.regression_input,
        outputs=StatisticalMatchingOutputs(directory=resolve_config_path(output_directory)),
        outcomes=tuple(outcomes),
        outcome_types={name: metadata[name].outcome_type for name in outcomes},
        outcome_aliases={name: metadata[name].alias for name in outcomes},
        covariates=tuple(covariates),
        methods=tuple(methods),
        treatment_variable=treatment,
        treated_value=treated,
        estimand=estimand,
        exclude_titles=tuple(excluded),
        cem_cutpoints=parsed_cuts,
        balance_threshold=float(threshold),
        covariance_type=covariance,
        drop_missing=drop_missing,
    )
