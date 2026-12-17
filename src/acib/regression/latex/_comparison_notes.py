# Copyright © 2026 TU Wien

"""Notes specific to model comparison tables."""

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
from acib.regression.constants import ABSOLUTE_TOP_PERCENTILE_OUTCOMES
from acib.regression.presentation import (
    AME_SANDWICH_SE_NOTE,
    PROFESSOR_TITLES_TABLE,
    VARIABLE_DEFINITIONS_NOTE,
)

from ._rows import pseudo_r_squared_note
from .cells import (
    PERCENTAGE_POINT_OUTCOMES,
    LatexModelColumn,
    join_labels,
    latex_integer,
    outcome_label,
)
from .notes import (
    _NORMAL_TESTS,
    _transformation_note,
    performance_table_note,
)

_QUADRATIC_AGE_AME_NOTE = (
    "In M7, the model includes both linear and quadratic academic age. The reported AME "
    "for academic age incorporates both terms; no separate AME is reported for the "
    "quadratic term. "
)


def model_comparison_postamble(
    *,
    dependent_variable: str,
    columns: list[LatexModelColumn],
    outcome_aliases: Mapping[str, str] | None = None,
    mobility_notes: tuple[str, ...] = (),
) -> list[str]:
    performance_type = (
        "relative"
        if dependent_variable == HAZEN_PERCENTILE or dependent_variable in PERCENTAGE_POINT_OUTCOMES
        else "absolute"
    )
    requested_ols_note = (
        dependent_variable
        in {
            HAZEN_PERCENTILE,
            *PERCENTAGE_POINT_OUTCOMES,
            *ABSOLUTE_TOP_PERCENTILE_OUTCOMES,
        }
        and is_hc3_ols_comparison(columns)
        and not any(column.transformed_outcome_label for column in columns)
    )
    requested_nb_note = dependent_variable == N_PUBLIC and is_nb_comparison(columns)
    if requested_ols_note:
        notes = model_comparison_relative_ols_note(
            columns=columns,
            dependent_variable=dependent_variable,
            outcome_aliases=outcome_aliases,
        )
    elif requested_nb_note:
        notes = model_comparison_n_public_nb_note(columns)
    else:
        notes = performance_table_note(
            columns=columns,
            outcomes=(dependent_variable,),
            performance_type=performance_type,
            model_id="comparison",
            outcome_aliases=outcome_aliases,
            has_p_column=False,
        )
    if not requested_ols_note and not requested_nb_note:
        spec_labels = [column.model.model_id.upper() for column in columns]
        spec_description = (
            f"{spec_labels[0]}–{spec_labels[-1]}"
            if len(spec_labels) > 1 and spec_labels == [f"M{index}" for index in range(1, 11)]
            else join_labels(tuple(spec_labels))
        )
        notes = notes.rstrip() + (
            f" {spec_description} denote different regression specifications. "
            "Dashes indicate that no separate estimate is reported. "
        )
        notes += (
            "AIC denotes the Akaike information criterion; BIC denotes the Bayesian information "
            "criterion. Lower AIC and BIC indicate a preferable balance between model fit and "
            "complexity for comparable models fitted to the same outcome and sample. "
        )
    notes = notes.rstrip() + pseudo_r_squared_note(columns)
    return [
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        r"\vspace{2mm}",
        r"\begin{minipage}{\textwidth}",
        r"\scriptsize",
        " ".join((notes.rstrip(), *mobility_notes)),
        r"\end{minipage}",
        r"\end{table}",
    ]


def is_hc3_ols_comparison(columns: list[LatexModelColumn]) -> bool:
    """Return whether every comparison model is OLS with HC3 covariance.

    :param columns: Fitted models displayed in the comparison table.
    :return: Whether the requested OLS/HC3 note accurately describes the models.
    """
    return bool(columns) and all(
        column.model.model_type in OLS_MODEL_TYPES
        and str(getattr(column.model.fit, "cov_type", "")).upper() == "HC3"
        for column in columns
    )


def is_nb_comparison(columns: list[LatexModelColumn]) -> bool:
    """Return whether every comparison model uses negative binomial regression.

    :param columns: Fitted models displayed in the comparison table.
    :return: Whether all models use the NB estimator.
    """
    return bool(columns) and all(column.model.model_type == "nb" for column in columns)


def model_comparison_n_public_nb_note(columns: list[LatexModelColumn]) -> str:
    """Render notes for total-publication negative-binomial comparisons.

    :param columns: Fitted models displayed in the comparison table.
    :return: LaTeX note describing NB average marginal effects and inference.
    """
    sample_sizes = {int(column.model.fit.nobs) for column in columns}
    if len(sample_sizes) == 1:
        sample_note = f"$N={latex_integer(next(iter(sample_sizes)))}$ in all models. "
    else:
        sample_note = "Sample sizes differ across models; see the Observations row. "
    spec_labels = [column.model.model_id.upper() for column in columns]
    spec_description = (
        f"{spec_labels[0]}--{spec_labels[-1]}"
        if len(spec_labels) > 1 and spec_labels == [f"M{index}" for index in range(1, 11)]
        else join_labels(tuple(spec_labels))
    )
    age_note = (
        _QUADRATIC_AGE_AME_NOTE
        if any(
            column.model.model_id == "m7"
            and "I(publication_history_years ** 2)" in column.model.formula
            for column in columns
        )
        else ""
    )
    return (
        r"\textit{Notes.} "
        + sample_note
        + r"Reported are average marginal effects (AMEs) from negative binomial regression "
        r"(NB). The dependent variable is the number of publications per professor "
        r"(Publications). Publications AMEs are expressed in publication-count units and "
        r"represent changes in the expected number of publications. "
        f"{AME_SANDWICH_SE_NOTE}"
        r"P-values are based on two-sided $z$-tests. Full Professor (Full Prof.) is the "
        r"reference category for academic title; academic-title abbreviations are defined in "
        f"{PROFESSOR_TITLES_TABLE}. Research-field composition is represented by fractional "
        r"publication shares "
        r"across 27 major fields of the All Science Journal Classification (ASJC), with "
        r"Medicine as the reference field because it has the largest overall publication share. "
        f"{SIGNIFICANCE_NOTE_LATEX} "
        f"{_transformation_note(columns)}{VARIABLE_DEFINITIONS_NOTE} {spec_description} "
        r"denote different regression specifications. Dashes indicate that no separate "
        f"estimate is reported. {age_note}AIC denotes the Akaike information criterion; "
        r"BIC denotes the "
        r"Bayesian information criterion. Lower AIC and BIC indicate a preferable balance "
        r"between model fit and complexity for comparable models fitted to the same outcome "
        r"and sample."
    )


def model_comparison_relative_ols_note(
    *,
    columns: list[LatexModelColumn],
    dependent_variable: str,
    outcome_aliases: Mapping[str, str] | None,
) -> str:
    """Render OLS model-comparison notes for publication-impact outcomes.

    :param columns: Fitted models displayed in the comparison table.
    :param dependent_variable: Outcome represented by the table.
    :param outcome_aliases: Optional display labels for outcomes.
    :return: LaTeX note with the sample size and model interpretation.
    """
    sample_sizes = {int(column.model.fit.nobs) for column in columns}
    if len(sample_sizes) == 1:
        sample_note = f"$N={latex_integer(next(iter(sample_sizes)))}$ in all models. "
    else:
        sample_note = "Sample sizes differ across models; see the Observations row. "
    if dependent_variable == HAZEN_PERCENTILE:
        dependent_variable_note = (
            r"The dependent variable is the mean weighted percentile rank (mwPR). "
            r"mwPR effects are expressed in percentile points. "
        )
    elif dependent_variable in ABSOLUTE_TOP_PERCENTILE_OUTCOMES:
        label = outcome_label(dependent_variable, outcome_aliases)
        percentile = {
            ABSOLUTE_P_TOP_1: "1",
            ABSOLUTE_P_TOP_5: "5",
            ABSOLUTE_P_TOP_10: "10",
        }[dependent_variable]
        dependent_variable_note = (
            rf"The dependent variable, {label}, is the sum of publication-level fractional "
            rf"contributions to the top {percentile}\% most cited publications in their "
            r"respective fields and publication years, calculated for each professor. "
            rf"{label} coefficients are expressed in fractional publication-count units. "
        )
    else:
        label = outcome_label(dependent_variable, outcome_aliases)
        dependent_variable_note = (
            rf"The dependent variable is the proportion of publications in the respective "
            rf"citation-impact percentile ({label}). PP denotes proportions of publications "
            r"in the respective citation-impact percentiles; their effects are expressed in "
            r"percentage points. "
        )
    spec_labels = [column.model.model_id.upper() for column in columns]
    spec_description = (
        f"{spec_labels[0]}--{spec_labels[-1]}"
        if len(spec_labels) > 1 and spec_labels == [f"M{index}" for index in range(1, 11)]
        else join_labels(tuple(spec_labels))
    )
    return (
        r"\textit{Notes.} "
        + sample_note
        + r"Reported are regression coefficients (Coef.) from ordinary least squares (OLS). "
        + dependent_variable_note
        + rf"HC3 heteroskedasticity-robust standard errors (Robust SE); p-values are from "
        rf"{_NORMAL_TESTS}. Full "
        r"Professor (Full Prof.) is the reference category for academic title; academic-title "
        f"abbreviations are defined in {PROFESSOR_TITLES_TABLE}. "
        r"Research-field composition is represented by "
        r"fractional publication shares across 27 major fields of the All Science Journal "
        r"Classification (ASJC), with Medicine as the reference field because it has the "
        rf"largest overall publication share. {SIGNIFICANCE_NOTE_LATEX} "
        f"{_transformation_note(columns)}{VARIABLE_DEFINITIONS_NOTE} "
        f"{spec_description} denote different regression "
        r"specifications. Dashes indicate terms omitted from a specification. "
        + r"AIC denotes the Akaike information criterion; BIC denotes the Bayesian information "
        r"criterion. Lower AIC and BIC indicate a preferable balance between model fit and "
        r"complexity for comparable models fitted to the same outcome and sample."
    )
