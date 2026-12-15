# Copyright © 2026 TU Wien

"""Notes about regression estimators, inference, and outcome scales."""

from __future__ import annotations

from collections.abc import Mapping

from acib.common.significance import SIGNIFICANCE_NOTE_LATEX
from acib.constants import (
    ABSOLUTE_P_TOP_1,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_10,
    HAZEN_PERCENTILE,
    N_PUBLIC,
)
from acib.regression.config import OLS_MODEL_TYPES
from acib.regression.constants import (
    ABSOLUTE_TOP_PERCENTILE_OUTCOMES,
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    MOBILITY_RATIO_TERMS,
)
from acib.regression.data import required_columns_from_formula
from acib.regression.presentation import (
    LOG1P_MEDIAN_COAUTHORS_NOTE,
    VARIABLE_DEFINITIONS_NOTE,
)
from acib.regression.transformations import (
    log10_label,
    log10_notes,
)

from .cells import (
    PERCENTAGE_POINT_OUTCOMES,
    LatexModelColumn,
    join_labels,
    outcome_label,
)

_NORMAL_TESTS = r"two-sided tests based on the standard normal distribution ($z$-tests)"


def outcome_description(
    outcomes: tuple[str, ...],
    *,
    performance_type: str,
    outcome_aliases: Mapping[str, str] | None = None,
) -> str:
    """Describe the dependent variables actually represented in a table.

    :param outcomes: Outcome keys included in the table.
    :param performance_type: Either relative or absolute performance.
    :return: Publication-ready dependent-variable description.
    """
    labels = {outcome: outcome_label(outcome, outcome_aliases) for outcome in outcomes}
    if performance_type == "mixed":
        relative = tuple(
            outcome
            for outcome in outcomes
            if outcome == HAZEN_PERCENTILE or outcome in PERCENTAGE_POINT_OUTCOMES
        )
        absolute = tuple(outcome for outcome in outcomes if outcome not in relative)
        parts = []
        if relative:
            parts.append(
                outcome_description(
                    relative,
                    performance_type="relative",
                    outcome_aliases=outcome_aliases,
                )
            )
        if absolute:
            parts.append(
                outcome_description(
                    absolute,
                    performance_type="absolute",
                    outcome_aliases=outcome_aliases,
                )
            )
        return " and ".join(parts)
    descriptions = []
    if performance_type == "relative":
        if HAZEN_PERCENTILE in outcomes:
            descriptions.append("the mean weighted percentile rank (mwPR)")
        percentile_outcomes = [
            outcome for outcome in outcomes if outcome in PERCENTAGE_POINT_OUTCOMES
        ]
        if percentile_outcomes:
            names = join_labels(tuple(labels[outcome] for outcome in percentile_outcomes))
            descriptions.append(
                f"the proportions of publications in the respective citation-impact percentiles "
                f"({names})"
            )
    else:
        if N_PUBLIC in outcomes:
            descriptions.append("the number of publications (Publications)")
        count_outcomes = [
            outcome for outcome in outcomes if outcome in ABSOLUTE_TOP_PERCENTILE_OUTCOMES
        ]
        if count_outcomes:
            names = join_labels(tuple(labels[outcome] for outcome in count_outcomes))
            descriptions.append(
                f"fractionally counted numbers of highly cited publications ({names})"
            )
    return " and ".join(descriptions)


def estimator_description(model_type: str) -> str:
    """Expand an estimator identifier into its publication-ready name."""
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
    has_ames = any(value in {"frac", "ppml", "nb"} for value in model_types)
    if len(model_types) == 1 and has_ames:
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
    else:
        covariance_details = []
        for model_type, estimators in covariance_by_type.items():
            estimator_name = estimator_description(model_type)
            labels = join_labels(tuple(sorted(estimators)))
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
    return f"{standard_errors}; {tests}. "


def table_units_note(columns: list[LatexModelColumn], *, performance_type: str) -> str:
    """Describe units for the outcomes and effects shown in a table.

    :param columns: Fitted outcome/model columns in table order.
    :param performance_type: Relative or absolute performance table.
    :return: Outcome-specific effect-unit explanation.
    """
    transformed_columns = [column for column in columns if column.transformed_outcome_label]
    if transformed_columns:
        raw_columns = [column for column in columns if not column.transformed_outcome_label]
        notes = [table_units_note(raw_columns, performance_type=performance_type)]
        if any(column.model.model_type not in {"pr", "zinb"} for column in transformed_columns):
            notes.append(
                "Reported effects for log-transformed outcomes are in transformed outcome units "
                "(not percentage points or publication counts). "
            )
        if any(column.model.model_type in {"pr", "zinb"} for column in transformed_columns):
            notes.append(
                "Poisson and ZINB count coefficients use a log link for the mean of the "
                "transformed response. ZINB inflation coefficients are on the logit scale. "
            )
        return "".join(notes)
    model_by_outcome = {column.dependent_variable: column.model.model_type for column in columns}
    if performance_type == "mixed":
        relative_outcomes = {
            column.dependent_variable
            for column in columns
            if column.dependent_variable == HAZEN_PERCENTILE
            or column.dependent_variable in PERCENTAGE_POINT_OUTCOMES
        }
        relative = tuple(
            column for column in columns if column.dependent_variable in relative_outcomes
        )
        absolute = [
            column for column in columns if column.dependent_variable not in relative_outcomes
        ]
        notes = []
        if relative:
            notes.append(table_units_note(list(relative), performance_type="relative").strip())
        if absolute:
            notes.append(table_units_note(absolute, performance_type="absolute").strip())
        return " ".join(notes) + (" " if notes else "")
    if performance_type == "relative":
        units = []
        if HAZEN_PERCENTILE in model_by_outcome:
            units.append("mwPR effects are expressed in percentile points")
        if any(outcome in PERCENTAGE_POINT_OUTCOMES for outcome in model_by_outcome):
            units.append(
                "PP denotes proportions of publications in the respective citation-impact "
                "percentiles; their effects are expressed in percentage points"
            )
        return "; ".join(units) + (". " if units else "")

    units = []
    if N_PUBLIC in model_by_outcome:
        model_type = model_by_outcome[N_PUBLIC]
        if model_type in {"nb", "ppml"}:
            units.append("Publications AMEs are expressed in publication-count units")
        elif model_type == "pr":
            units.append("Publications coefficients are on the log expected-count scale")
        elif model_type == "zinb":
            units.append(
                "zero-inflated negative binomial count coefficients are on the log expected-count "
                "scale and inflation coefficients are on the logit scale"
            )
        else:
            units.append("Publications effects are expressed in publication counts")
    count_outcomes = [
        outcome for outcome in model_by_outcome if outcome in ABSOLUTE_TOP_PERCENTILE_OUTCOMES
    ]
    if count_outcomes:
        units_by_description: dict[str, list[str]] = {}
        for outcome in count_outcomes:
            model_type = model_by_outcome[outcome]
            if model_type == "nb":
                description = "AMEs in publication counts after nearest-integer half-up rounding"
            elif model_type in {"ppml", "ols", "olshc3", "huber"}:
                quantity = "AMEs" if model_type == "ppml" else "coefficients"
                description = f"{quantity} in fractional publication-count units"
            elif model_type == "pr":
                description = "coefficients on the log expected-count scale"
            elif model_type == "zinb":
                description = "count-component coefficients on the log expected-count scale"
            else:
                description = "effects in the configured outcome units"
            units_by_description.setdefault(description, []).append(outcome_label(outcome))
        units.extend(
            f"{join_labels(tuple(labels))} {description}"
            for description, labels in units_by_description.items()
        )
    return "; ".join(units) + (". " if units else "")


def _transformation_note(columns: list[LatexModelColumn]) -> str:
    """Describe transformations that are present in the displayed fitted formulas."""
    identifiers = {
        term
        for column in columns
        for formula in (column.model.formula, column.model.inflation_formula or "")
        for term in required_columns_from_formula(formula)
    }
    note = (
        f"{LOG1P_MEDIAN_COAUTHORS_NOTE} "
        if LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION in identifiers
        else ""
    )
    if log_notes := log10_notes(identifiers):
        note += log_notes
        if any(
            column.model.model_type in {"nb", "frac", "ppml"}
            and any(
                log10_label(term) and term != column.model.response_column for term in identifiers
            )
            for column in columns
        ):
            note += "Derivatives for log-transformed predictors use the transformed scale. "
    if identifiers.intersection(MOBILITY_RATIO_TERMS):
        note += (
            "Mobility ratios divide observed author-affiliation mobility years by "
            "academic age plus one. The underlying counts are not restricted to the "
            "research publication window, so ratios can exceed one and are not capped. "
        )
    return note


def table_context_note(columns: list[LatexModelColumn]) -> str:
    """Add only covariate context present in a table.

    :param columns: Fitted outcome/model columns in the table.
    :return: Applicable covariate definitions and reference-category notes.
    """
    notes = []
    if any("title" in column.model.formula for column in columns):
        notes.append(
            r"Full Prof. (Full Professor) is the reference category for academic title; "
            r"all academic-title "
            r"abbreviations are defined in Table~\ref{tab:prof_titles}."
        )
    share_types = {column.model.share_control_type for column in columns}
    if "detailed_asjc_shares" in share_types:
        notes.append(
            "Research-field composition is represented by fractional publication "
            "shares across 27 major fields of the All Science Journal Classification (ASJC), "
            "with Medicine as the reference field because it has the largest overall publication "
            "share."
        )
    elif "broad_asjc_shares" in share_types:
        notes.append(
            "Where included, research-field composition is represented by fractional publication "
            "shares across broad domains of the All Science Journal Classification (ASJC)."
        )
    return (" ".join(notes) + " " if notes else "") + _transformation_note(columns)


def performance_table_note(
    *,
    columns: list[LatexModelColumn],
    outcomes: tuple[str, ...],
    performance_type: str,
    model_id: str,
    outcome_aliases: Mapping[str, str] | None = None,
    has_p_column: bool = True,
) -> str:
    """Build an estimator- and outcome-specific note for a performance table.

    :param columns: Fitted outcome/model columns represented in the table.
    :param outcomes: Outcome keys included in the table.
    :param performance_type: Relative or absolute performance.
    :param model_id: Single model specification shown in the table.
    :param outcome_aliases: Optional labels for dependent variables.
    :param has_p_column: Whether a p-value column is headed ``P``.
    :return: Complete table-note paragraph.
    """
    model_types = {column.model.model_type for column in columns}
    if not any(
        column.transformed_outcome_label for column in columns
    ) and is_nb_publications_with_ols_percentile_counts(columns, performance_type):
        return negative_binomial_publication_note(columns)
    note = table_estimator_note(columns, has_p_column=has_p_column)
    dependent_variable_description = outcome_description(
        outcomes,
        performance_type=performance_type,
        outcome_aliases=outcome_aliases,
    )
    note += f"The dependent variables are {dependent_variable_description}. "
    if len(model_types) > 1 and performance_type != "mixed":
        mapping = []
        for column in columns:
            family = estimator_description(column.model.model_type)
            effect = "AMEs" if column.model.model_type in {"frac", "ppml", "nb"} else "coefficients"
            if len(outcomes) == 1:
                mapping.append(f"{column.model.model_id.upper()} uses {family} ({effect})")
            else:
                label = outcome_label(column.dependent_variable, outcome_aliases)
                mapping.append(f"{label} uses {family} ({effect})")
        note += "Estimator by outcome: " + "; ".join(dict.fromkeys(mapping)) + ". "
    note += table_units_note(columns, performance_type=performance_type)
    note += table_inference_note(columns)
    if len(model_types.intersection({"frac", "ppml", "nb"})):
        note += (
            "AMEs are average derivatives for continuous predictors and average discrete "
            "differences for categorical predictors. "
        )
    note += table_context_note(columns)
    if model_id == "m10" and performance_type == "mixed":
        note += (
            "All models include the explanatory variables of the full specification except "
            "international mobility. "
        )
    if model_id == "m9_period":
        note += (
            "Mobility period measures count observed away years and infer intervening years "
            "only between consecutive compatible observations; no years are extrapolated "
            "beyond observed endpoints. "
        )
    note += f"{SIGNIFICANCE_NOTE_LATEX} "
    note += VARIABLE_DEFINITIONS_NOTE
    return r"\textit{Notes.} " + note


def is_nb_publications_with_ols_percentile_counts(
    columns: list[LatexModelColumn],
    performance_type: str,
) -> bool:
    """Identify the absolute-performance table with NB publications and OLS counts.

    :param columns: Fitted models represented in the table.
    :param performance_type: Performance-table outcome family.
    :return: Whether the table has the requested mixed NB/OLS structure.
    """
    models = {column.dependent_variable: column.model.model_type for column in columns}
    return (
        performance_type == "absolute"
        and models.get(N_PUBLIC) == "nb"
        and all(
            models.get(outcome) in OLS_MODEL_TYPES for outcome in ABSOLUTE_TOP_PERCENTILE_OUTCOMES
        )
        and all(
            str(getattr(getattr(column.model, "fit", None), "cov_type", "")).upper() == "HC3"
            for column in columns
        )
    )


def negative_binomial_publication_note(columns: list[LatexModelColumn]) -> str:
    """Build the specific note for NB publication counts and OLS percentile counts.

    :param columns: Fitted models represented in the table.
    :return: Estimator- and outcome-specific note.
    """
    note = (
        r"\textit{Notes.} "
        r"Reported are average marginal effects (AMEs) from negative binomial regression (NB) "
        r"for Publications and ordinary least squares (OLS) regression coefficients (Coef.) "
        r"for P(top 10\%), P(top 5\%), and P(top 1\%), with HC3 "
        r"heteroskedasticity-robust standard errors (Robust SE) and $p$-values ($P$). "
        r"The dependent variables are the number of publications per professor (Publications) "
        r"and the "
        r"fractionally counted numbers of publications in the top 10\%, top 5\%, and top 1\% "
        r"of citation impact, respectively. Publications AMEs are expressed in publication-count "
        r"units and represent changes in the "
        r"expected publication count, whereas OLS coefficients for the P indicators represent "
        r"changes in fractionally counted numbers of highly cited publications. AMEs represent "
        r"average derivatives for continuous predictors and average discrete differences for "
        rf"categorical predictors. OLS $p$-values are from {_NORMAL_TESTS}; negative "
        r"binomial AME $p$-values are based on $z$-tests. "
    )
    note += table_context_note(columns)
    note += f"{SIGNIFICANCE_NOTE_LATEX} "
    note += VARIABLE_DEFINITIONS_NOTE
    return note


def absolute_performance_note(
    *,
    outcomes: tuple[str, ...],
    model_types: dict[str, str],
    outcome_aliases: Mapping[str, str] | None = None,
) -> str:
    notes = []
    if N_PUBLIC in outcomes:
        count_model_type = model_types.get(N_PUBLIC, "ols")
        if count_model_type == "nb":
            notes.append(
                "The number of publications is estimated using negative binomial regression "
                "and average marginal effects are reported in publication-count units."
            )
        elif count_model_type == "zinb":
            notes.append(
                "The number of publications is estimated using zero-inflated negative "
                "binomial regression; count-component coefficients are on the log "
                "expected-count scale."
            )
        elif count_model_type == "pr":
            notes.append(
                "The number of publications is estimated using Poisson regression; its "
                "coefficients are expressed on the log expected-count scale."
            )
        else:
            notes.append(
                "The number of publications is estimated using OLS; its coefficients are "
                "expressed on the original outcome scale."
            )
    percentile_outcomes = tuple(
        outcome
        for outcome in outcomes
        if outcome in {ABSOLUTE_P_TOP_10, ABSOLUTE_P_TOP_5, ABSOLUTE_P_TOP_1}
    )
    if percentile_outcomes:
        labels = ", ".join(
            outcome_label(outcome, outcome_aliases) for outcome in percentile_outcomes
        )
        if all(
            model_types.get(outcome, "ols") in OLS_MODEL_TYPES for outcome in percentile_outcomes
        ):
            notes.append(
                f"{labels} are fractional counts of highly cited publications and are "
                "estimated using OLS; their coefficients are expressed on the original "
                "outcome scale."
            )
        else:
            for outcome in percentile_outcomes:
                model_type = model_types.get(outcome, "ols")
                label = outcome_label(outcome, outcome_aliases)
                if model_type == "nb":
                    notes.append(
                        f"{label} is reported as an average marginal effect after nearest-integer "
                        "half-up rounding of the fractional outcome for negative-binomial "
                        "estimation."
                    )
                elif model_type == "ppml":
                    notes.append(
                        f"{label} is reported as an average marginal effect in original fractional "
                        "publication-count units; values are not rounded."
                    )
                else:
                    notes.append(f"{label} is estimated using its configured model family.")
    return " ".join(notes) + (" " if notes else "")


def relative_performance_note(
    *,
    outcomes: tuple[str, ...],
    outcome_aliases: Mapping[str, str] | None,
) -> str:
    outcome_labels = {outcome: outcome_label(outcome, outcome_aliases) for outcome in outcomes}
    if HAZEN_PERCENTILE in outcomes:
        other_outcomes = [outcome for outcome in outcomes if outcome in PERCENTAGE_POINT_OUTCOMES]
        if other_outcomes:
            labels = join_labels(tuple(outcome_labels[outcome] for outcome in other_outcomes))
            return (
                f"Coefficients and standard errors for {outcome_labels[HAZEN_PERCENTILE]} "
                f"are reported in percentile points; those for {labels} are reported in "
                "percentage points. "
            )
        return (
            f"Coefficients and standard errors for {outcome_labels[HAZEN_PERCENTILE]} "
            "are reported in percentile points. "
        )
    percentage_outcomes = [outcome for outcome in outcomes if outcome in PERCENTAGE_POINT_OUTCOMES]
    if percentage_outcomes:
        labels = join_labels(tuple(outcome_labels[outcome] for outcome in percentage_outcomes))
        return f"Coefficients and standard errors for {labels} are reported in percentage points. "
    return "Coefficients and standard errors are reported on the configured outcome scales. "


def model_inference_note(model_types: dict[str, str]) -> str:
    model_families = set(model_types.values())
    notes = []
    if "ols" in model_families:
        notes.append("OLS uses conventional standard errors and $t$-test inference")
    if "olshc3" in model_families:
        notes.append(
            "OLS-HC3 uses HC3 heteroskedasticity-robust standard errors; "
            f"its $p$-values are from {_NORMAL_TESTS}"
        )
    if "nb" in model_families:
        notes.append("negative-binomial inference uses $z$-tests and HC3 robust standard errors")
    if model_families.intersection({"pr", "zinb"}):
        notes.append("count-model $p$-values are based on $z$-tests")
    if "huber" in model_families:
        notes.append(
            "Huber RLM uses HuberT with the H1 covariance estimator; $p$-values use the existing "
            "$z$-test inference"
        )
    if model_families.intersection({"frac", "ppml"}):
        notes.append("GLM AME inference uses delta-method $z$-tests and HC3 robust standard errors")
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
