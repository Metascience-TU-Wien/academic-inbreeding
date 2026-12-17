# Copyright © 2026 TU Wien

"""Describe model covariates, references, and transformations in LaTeX."""

from __future__ import annotations

from acib.regression.constants import (
    LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION,
    MOBILITY_RATIO_TERMS,
)
from acib.regression.data import required_columns_from_formula
from acib.regression.presentation import (
    LOG1P_MEDIAN_COAUTHORS_NOTE,
    PROFESSOR_TITLES_TABLE,
)
from acib.regression.transformations import (
    log10_label,
    log10_notes,
)

from ..cells import LatexModelColumn


def _transformation_note(columns: list[LatexModelColumn]) -> str:
    """Describe transformations that are present in the displayed fitted formulas.

    :param columns: Fitted outcome and model columns shown in the table.
    :return: Notes for transformations used by the displayed models.
    """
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
            f"abbreviations are defined in {PROFESSOR_TITLES_TABLE}."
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
