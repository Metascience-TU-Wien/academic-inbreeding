# Copyright © 2026 TU Wien

"""Canonical regression model specifications and formula expansion."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from acib.constants import FIRST_YEAR
from acib.mobility.constants import (
    COAFFILIATION_PUBLICATION_SHARE,
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_AUTHOR_AWAY_YEARS_ABROAD,
    N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
    N_AWAY_YEARS,
    N_AWAY_YEARS_ABROAD,
    N_AWAY_YEARS_DOMESTIC,
)
from acib.regression.constants import (
    ACADEMIC_AGE_MODEL_TERM,
    ACADEMIC_AGE_SQUARED_MODEL_TERM,
    ACADEMIC_TITLE_MODEL_TERM,
    BROAD_FIELD_SHARE_TERMS,
    COAUTHORS_50_REACHABLE,
    FIELD_SHARE_TERMS,
    INBREEDING_MODEL_TERM,
    LOG1P_N_COAUTHORS_50,
    N_COAUTHORS_50,
)
from acib.regression.fields import (
    included_domain_share_terms,
    included_field_share_terms,
    omitted_reference_domain,
    omitted_reference_field,
)

MODEL9_REFERENCE_TERMS = (
    INBREEDING_MODEL_TERM,
    ACADEMIC_AGE_MODEL_TERM,
    ACADEMIC_TITLE_MODEL_TERM,
    COAFFILIATION_PUBLICATION_SHARE,
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    N_AUTHOR_AWAY_YEARS_ABROAD,
    FIRST_YEAR,
    FIELD_SHARE_TERMS,
)
MODEL9_LOG_ROBUSTNESS_TERMS = (
    *MODEL9_REFERENCE_TERMS,
    LOG1P_N_COAUTHORS_50,
    COAUTHORS_50_REACHABLE,
)
MODEL9_PERIOD_TERMS = (
    INBREEDING_MODEL_TERM,
    ACADEMIC_AGE_MODEL_TERM,
    ACADEMIC_TITLE_MODEL_TERM,
    COAFFILIATION_PUBLICATION_SHARE,
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
    N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    FIRST_YEAR,
    FIELD_SHARE_TERMS,
    N_COAUTHORS_50,
    COAUTHORS_50_REACHABLE,
)

PAPER_REGRESSION_MODEL_TERMS: dict[str, tuple[str, ...]] = {
    "m1": (INBREEDING_MODEL_TERM, ACADEMIC_AGE_MODEL_TERM, ACADEMIC_TITLE_MODEL_TERM),
    "m2": (
        INBREEDING_MODEL_TERM,
        ACADEMIC_AGE_MODEL_TERM,
        ACADEMIC_TITLE_MODEL_TERM,
        N_AWAY_YEARS,
    ),
    "m3": (
        INBREEDING_MODEL_TERM,
        ACADEMIC_AGE_MODEL_TERM,
        ACADEMIC_TITLE_MODEL_TERM,
        N_AWAY_YEARS_DOMESTIC,
        N_AWAY_YEARS_ABROAD,
    ),
    "m4": (
        INBREEDING_MODEL_TERM,
        ACADEMIC_AGE_MODEL_TERM,
        ACADEMIC_TITLE_MODEL_TERM,
        N_AWAY_YEARS,
        N_AWAY_YEARS_ABROAD,
    ),
    "m5": (
        INBREEDING_MODEL_TERM,
        ACADEMIC_AGE_MODEL_TERM,
        ACADEMIC_TITLE_MODEL_TERM,
        N_AWAY_YEARS_DOMESTIC,
        N_AWAY_YEARS_ABROAD,
        COAFFILIATION_PUBLICATION_SHARE,
    ),
    "m6": (
        INBREEDING_MODEL_TERM,
        ACADEMIC_AGE_MODEL_TERM,
        ACADEMIC_TITLE_MODEL_TERM,
        COAFFILIATION_PUBLICATION_SHARE,
        MEDIAN_COAUTHORS_PER_PUBLICATION,
        N_AWAY_YEARS_DOMESTIC,
        N_AWAY_YEARS_ABROAD,
    ),
    "m7": (
        INBREEDING_MODEL_TERM,
        ACADEMIC_AGE_MODEL_TERM,
        ACADEMIC_TITLE_MODEL_TERM,
        COAFFILIATION_PUBLICATION_SHARE,
        MEDIAN_COAUTHORS_PER_PUBLICATION,
        N_AWAY_YEARS_DOMESTIC,
        N_AWAY_YEARS_ABROAD,
        ACADEMIC_AGE_SQUARED_MODEL_TERM,
    ),
    "m8": (
        INBREEDING_MODEL_TERM,
        ACADEMIC_AGE_MODEL_TERM,
        ACADEMIC_TITLE_MODEL_TERM,
        COAFFILIATION_PUBLICATION_SHARE,
        MEDIAN_COAUTHORS_PER_PUBLICATION,
        N_AWAY_YEARS_DOMESTIC,
        N_AWAY_YEARS_ABROAD,
        FIELD_SHARE_TERMS,
    ),
    "m9": (*MODEL9_REFERENCE_TERMS, N_COAUTHORS_50, COAUTHORS_50_REACHABLE),
    "m10": (
        INBREEDING_MODEL_TERM,
        ACADEMIC_AGE_MODEL_TERM,
        ACADEMIC_TITLE_MODEL_TERM,
        COAFFILIATION_PUBLICATION_SHARE,
        MEDIAN_COAUTHORS_PER_PUBLICATION,
        N_AWAY_YEARS_DOMESTIC,
        FIRST_YEAR,
        FIELD_SHARE_TERMS,
        N_COAUTHORS_50,
        COAUTHORS_50_REACHABLE,
    ),
}


@dataclass(frozen=True, slots=True)
class RegressionModelSpec:
    """Represent one named model and its ordered right-hand-side terms.

    :param model_id: Stable model identifier.
    :param terms: Ordered formula terms, including optional share-term markers.
    """

    model_id: str
    terms: tuple[str, ...]

    def formula(self, dependent_variable: str, *, data: pd.DataFrame | None = None) -> str:
        """Build a statsmodels formula for this specification.

        :param dependent_variable: Dependent variable placed on the left-hand side.
        :param data: Data used to resolve share controls and their reference category.
        :return: Complete statsmodels formula string.
        """
        return f"{dependent_variable} ~ {' + '.join(self.expanded_terms(data=data))}"

    def expanded_terms(self, *, data: pd.DataFrame | None = None) -> tuple[str, ...]:
        """Expand dynamic field-share markers into included share columns.

        :param data: Data used to resolve share controls.
        :return: Ordered formula terms.
        :raises ValueError: If share terms are requested without data.
        """
        if not self.requires_share_terms:
            return self.terms
        if data is None:
            raise ValueError("Share model terms require regression data.")
        terms: list[str] = []
        field_reference = omitted_reference_field(data)
        domain_reference = omitted_reference_domain(data)
        for term in self.terms:
            if term == FIELD_SHARE_TERMS:
                terms.extend(included_field_share_terms(data, reference_field=field_reference))
            elif term == BROAD_FIELD_SHARE_TERMS:
                terms.extend(included_domain_share_terms(data, reference_domain=domain_reference))
            else:
                terms.append(term)
        return tuple(terms)

    @property
    def requires_share_terms(self) -> bool:
        """Return whether this specification contains dynamic share controls."""
        return bool({FIELD_SHARE_TERMS, BROAD_FIELD_SHARE_TERMS}.intersection(self.terms))

    def field_share_reference(self, *, data: pd.DataFrame) -> str | None:
        """Return the omitted share reference used by this specification.

        :param data: Regression data containing share columns.
        :return: Omitted detailed/domain share field, when applicable.
        """
        if FIELD_SHARE_TERMS in self.terms:
            return omitted_reference_field(data)
        if BROAD_FIELD_SHARE_TERMS in self.terms:
            return omitted_reference_domain(data)
        return None

    def share_control_type(self) -> str | None:
        """Return the label identifying this specification's share controls."""
        if FIELD_SHARE_TERMS in self.terms:
            return "detailed_asjc_shares"
        if BROAD_FIELD_SHARE_TERMS in self.terms:
            return "broad_asjc_shares"
        return None


def regression_model_specs() -> list[RegressionModelSpec]:
    """Return paper regression models and configured M9 alternatives.

    :return: Default m1 through m10 models followed by M9 reference and alternatives.
    """
    specs = [
        RegressionModelSpec(model_id=model_id, terms=terms)
        for model_id, terms in PAPER_REGRESSION_MODEL_TERMS.items()
    ]
    specs.extend(
        (
            RegressionModelSpec("m9_period", MODEL9_PERIOD_TERMS),
            RegressionModelSpec("m9_reference", MODEL9_REFERENCE_TERMS),
            RegressionModelSpec("m9_log_robustness", MODEL9_LOG_ROBUSTNESS_TERMS),
        )
    )
    return specs
