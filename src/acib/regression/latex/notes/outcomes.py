# Copyright © 2026 TU Wien

"""Describe regression outcomes and their reported effect units."""

from __future__ import annotations

from collections.abc import Mapping

from acib.constants import (
    ABSOLUTE_P_TOP_1,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_10,
    HAZEN_PERCENTILE,
    N_PUBLIC,
)
from acib.regression.config import OLS_MODEL_TYPES
from acib.regression.constants import ABSOLUTE_TOP_PERCENTILE_OUTCOMES

from ..cells import (
    PERCENTAGE_POINT_OUTCOMES,
    LatexModelColumn,
    join_labels,
    outcome_label,
)


def outcome_description(
    outcomes: tuple[str, ...],
    *,
    performance_type: str,
    outcome_aliases: Mapping[str, str] | None = None,
) -> str:
    """Describe the dependent variables actually represented in a table.

    :param outcomes: Outcome keys included in the table.
    :param performance_type: Relative, absolute, or mixed performance.
    :param outcome_aliases: Optional labels keyed by outcome.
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
            if len(percentile_outcomes) == 1:
                descriptions.append(
                    f"the proportion of publications in the indicated citation-impact "
                    f"percentile ({names})"
                )
            else:
                descriptions.append(
                    "the proportions of publications in the respective citation-impact "
                    f"percentiles ({names})"
                )
    else:
        if N_PUBLIC in outcomes:
            descriptions.append("the number of publications (Publications)")
        count_outcomes = [
            outcome for outcome in outcomes if outcome in ABSOLUTE_TOP_PERCENTILE_OUTCOMES
        ]
        if count_outcomes:
            names = join_labels(tuple(labels[outcome] for outcome in count_outcomes))
            if len(count_outcomes) == 1:
                descriptions.append(f"the fractional count of highly cited publications ({names})")
            else:
                descriptions.append(
                    f"fractionally counted numbers of highly cited publications ({names})"
                )
    return " and ".join(descriptions)


def table_units_note(columns: list[LatexModelColumn], *, performance_type: str) -> str:
    """Describe units for the outcomes and effects shown in a table.

    :param columns: Fitted outcome/model columns in table order.
    :param performance_type: Relative, absolute, or mixed performance table.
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


def absolute_performance_note(
    *,
    outcomes: tuple[str, ...],
    model_types: dict[str, str],
    outcome_aliases: Mapping[str, str] | None = None,
) -> str:
    """Describe the estimators and reporting scales of absolute outcomes.

    :param outcomes: Absolute outcome identifiers shown in the table.
    :param model_types: Estimator identifiers by outcome.
    :param outcome_aliases: Optional labels keyed by outcome.
    :return: Explanatory sentences for the included absolute outcomes.
    """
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
    """Describe effect and standard-error units for relative outcomes.

    :param outcomes: Relative outcome identifiers shown in the table.
    :param outcome_aliases: Optional labels keyed by outcome.
    :return: Explanation of the reported outcome scales.
    """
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
