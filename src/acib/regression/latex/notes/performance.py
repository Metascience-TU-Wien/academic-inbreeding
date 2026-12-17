# Copyright © 2026 TU Wien

"""Assemble LaTeX notes for research performance tables."""

from __future__ import annotations

from collections.abc import Mapping

from acib.common.significance import SIGNIFICANCE_NOTE_LATEX
from acib.constants import N_PUBLIC
from acib.regression.config import OLS_MODEL_TYPES
from acib.regression.constants import ABSOLUTE_TOP_PERCENTILE_OUTCOMES
from acib.regression.presentation import AME_SANDWICH_SE_NOTE, VARIABLE_DEFINITIONS_NOTE

from ..cells import (
    LatexModelColumn,
    outcome_label,
)
from .context import table_context_note
from .inference import (
    _NORMAL_TESTS,
    estimator_description,
    table_estimator_note,
    table_inference_note,
)
from .outcomes import (
    outcome_description,
    table_units_note,
)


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
    outcome_intro = (
        "The dependent variable is" if len(outcomes) == 1 else ("The dependent variables are")
    )
    note += f"{outcome_intro} {dependent_variable_description}. "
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
        and all(column.model.model_type in {"nb", "olshc3"} for column in columns)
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
        r"for P(top 10\%), P(top 5\%), and P(top 1\%). "
        r"OLS coefficients use HC3 heteroskedasticity-robust standard errors. "
        f"{AME_SANDWICH_SE_NOTE}"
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
