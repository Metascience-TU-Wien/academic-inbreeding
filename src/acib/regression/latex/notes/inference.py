# Copyright © 2026 TU Wien

"""Describe estimators, reported effects, and statistical inference in LaTeX."""

from __future__ import annotations

from acib.regression.config import OLS_MODEL_TYPES
from acib.regression.constants import SANDWICH_COVARIANCE_LABEL
from acib.regression.presentation import (
    AME_SANDWICH_SE_NOTE,
    SANDWICH_COVARIANCE_DESCRIPTION,
)

from ..cells import (
    LatexModelColumn,
    join_labels,
)

_NORMAL_TESTS = r"two-sided tests based on the standard normal distribution ($z$-tests)"


def estimator_description(model_type: str) -> str:
    """Expand an estimator identifier into its publication-ready name.

    :param model_type: Configured estimator identifier.
    :return: Estimator name, or the original identifier if unrecognized.
    """
    descriptions = {
        "frac": "fractional logit",
        "huber": "Huber robust regression",
        "nb": "negative binomial regression (NB)",
        "ols": "ordinary least squares (OLS)",
        "olshc3": "ordinary least squares (OLS)",
        "ppml": "Poisson pseudo-maximum likelihood (PPML)",
        "pr": "Poisson regression",
        "zinb": "zero-inflated negative binomial regression",
    }
    return descriptions.get(model_type, model_type)


def table_estimator_note(columns: list[LatexModelColumn], *, has_p_column: bool = True) -> str:
    """Describe fitted estimators and whether tables show coefficients or AMEs.

    :param columns: Fitted outcome/model columns in the table.
    :param has_p_column: Whether the table labels a p-value column as ``P``.
    :return: Estimator and reported-effect description.
    """
    model_types = tuple(dict.fromkeys(column.model.model_type for column in columns))
    estimators = join_labels(tuple(estimator_description(value) for value in model_types))
    ame_types = {"frac", "ppml", "nb"}
    has_ames = any(value in ame_types for value in model_types)
    if model_types and all(value in ame_types for value in model_types):
        reported = f"Reported are average marginal effects (AMEs) from {estimators}. "
    elif len(model_types) == 1:
        reported = f"Reported are regression coefficients (Coef.) from {estimators}. "
    elif has_ames:
        reported = (
            "Reported are regression coefficients (Coef.) or average marginal effects (AMEs); "
            f"estimators are {estimators}. "
        )
    else:
        reported = f"Reported are regression coefficients (Coef.) from {estimators}. "
    abbreviations = ""
    if has_ames:
        abbreviations += "AME denotes average marginal effect; "
    if has_p_column:
        abbreviations += "P denotes p-value. "
    return reported + abbreviations


def table_inference_note(columns: list[LatexModelColumn]) -> str:
    """Describe the covariance estimator and tests represented in a table.

    :param columns: Fitted outcome/model columns in the table.
    :return: Estimator-specific standard-error and p-value explanation.
    """
    covariance_by_type: dict[str, set[str]] = {}
    for column in columns:
        covariance = str(
            getattr(
                column.model.fit.model,
                "_acib_covariance_estimator",
                getattr(column.model.fit, "cov_type", "nonrobust"),
            )
        )
        covariance_by_type.setdefault(column.model.model_type, set()).add(covariance)
    unique_covariances = set().union(*covariance_by_type.values()) if covariance_by_type else set()
    if unique_covariances == {"HC3"}:
        standard_errors = "HC3 heteroskedasticity-robust standard errors (Robust SE)"
    elif unique_covariances == {"nonrobust"}:
        standard_errors = "model-based standard errors (SE)"
    elif covariance_by_type == {"huber": {"H1"}}:
        standard_errors = (
            "Standard errors are based on the H1 covariance estimator for Huber robust regression"
        )
    elif unique_covariances == {SANDWICH_COVARIANCE_LABEL}:
        return f"{AME_SANDWICH_SE_NOTE}P-values are from {_NORMAL_TESTS}. "
    else:
        covariance_details = []
        for model_type, estimators in covariance_by_type.items():
            estimator_name = estimator_description(model_type)
            labels = join_labels(
                tuple(
                    SANDWICH_COVARIANCE_DESCRIPTION if value == SANDWICH_COVARIANCE_LABEL else value
                    for value in sorted(estimators)
                )
            )
            covariance_details.append(f"{labels} for {estimator_name}")
        standard_errors = "Standard errors use the following covariance estimators: " + ", ".join(
            covariance_details
        )

    uses_t = [
        column.model.model_type in OLS_MODEL_TYPES
        and bool(getattr(column.model.fit, "use_t", column.model.model_type == "ols"))
        for column in columns
    ]
    if any(uses_t) and not all(uses_t):
        tests = (
            "p-values for OLS fits using Student's t reference distribution are based on "
            f"two-sided t-tests; other p-values are from {_NORMAL_TESTS}"
        )
    elif any(uses_t):
        tests = "p-values are based on t-tests"
    else:
        tests = f"p-values are from {_NORMAL_TESTS}"
    ame_note = AME_SANDWICH_SE_NOTE if SANDWICH_COVARIANCE_LABEL in unique_covariances else ""
    return f"{standard_errors}; {tests}. {ame_note}"


def model_inference_note(model_types: dict[str, str]) -> str:
    """Summarize inference and effect reporting for configured model families.

    :param model_types: Estimator identifiers by outcome.
    :return: Inference notes in the established reporting order.
    """
    model_families = set(model_types.values())
    notes = []
    if "ols" in model_families:
        notes.append("OLS uses conventional standard errors and $t$-test inference")
    if "olshc3" in model_families:
        notes.append(
            "OLS-HC3 uses HC3 heteroskedasticity-robust standard errors; "
            f"its $p$-values are from {_NORMAL_TESTS}"
        )
    if model_families.intersection({"pr", "zinb"}):
        notes.append("count-model $p$-values are based on $z$-tests")
    if "huber" in model_families:
        notes.append(
            "Huber RLM uses HuberT with the H1 covariance estimator; $p$-values use the existing "
            "$z$-test inference"
        )
    nonlinear = model_families.intersection({"nb", "frac", "ppml"})
    if nonlinear:
        estimators = join_labels(tuple(estimator_description(value) for value in sorted(nonlinear)))
        notes.append(f"{estimators} use {SANDWICH_COVARIANCE_DESCRIPTION} and two-sided $z$-tests")
    if "frac" in model_families:
        notes.append(
            "fractional-logit AMEs are average derivatives for continuous predictors and "
            "average discrete changes for categorical predictors, on the original outcome scale"
        )
    if "ppml" in model_families:
        notes.append(
            "PPML AMEs use original outcome units; fractional publication counts are preserved"
        )
    if "nb" in model_families:
        notes.append("negative-binomial tables report average marginal effects")
    if not notes:
        return ""
    return "; ".join(notes) + "."
