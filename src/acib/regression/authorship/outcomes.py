# Copyright © 2026 TU Wien

"""Build regression outcomes for single, first, and last authorships."""

import pandas as pd

from acib.constants import EID, N_PUBLIC, RESEARCHER_ID
from acib.regression.authorship.positions import (
    SINGLE_FIRST_LAST_POSITIONS,
    decode_authorship_positions,
)
from acib.regression.constants import (
    ABSOLUTE_TOP_PERCENTILE_OUTCOMES,
    AUTHORSHIP_POSITIONS,
    FRACTIONAL_TOP_COLUMNS,
    PUBYEAR,
    RELATIVE_PERFORMANCE_OUTCOMES,
)
from acib.regression.input import (
    aggregate_regression_input,
    filter_regression_article_impacts,
)

AUTHORSHIP_OUTCOMES = (*RELATIVE_PERFORMANCE_OUTCOMES, N_PUBLIC, *ABSOLUTE_TOP_PERCENTILE_OUTCOMES)


def build_authorship_regression_inputs(
    baseline: pd.DataFrame, professor_articles: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace only performance outcomes for baseline researchers.

    :param baseline: One unfiltered regression input row per researcher.
    :param professor_articles: Deduplicated researcher-paper rows with authorship roles.
    :return: Researcher input with replaced outcomes and its qualifying professor-paper rows.
    :raises KeyError: If required identity or authorship columns are absent.
    :raises ValueError: For invalid roles, duplicate keys, or unidentified qualifying papers.
    """
    if AUTHORSHIP_POSITIONS not in professor_articles:
        raise KeyError(
            f"Professor-article input lacks {AUTHORSHIP_POSITIONS!r}; "
            "rebuild with the current regression builder."
        )
    if baseline[RESEARCHER_ID].isna().any() or baseline[RESEARCHER_ID].duplicated().any():
        raise ValueError("Baseline regression requires non-null, unique researcher IDs.")
    articles = professor_articles.loc[
        professor_articles[RESEARCHER_ID].isin(baseline[RESEARCHER_ID])
    ]
    qualifying = articles.loc[
        articles[AUTHORSHIP_POSITIONS].map(
            lambda value: not SINGLE_FIRST_LAST_POSITIONS.isdisjoint(
                decode_authorship_positions(value)
            )
        )
    ].copy()
    if qualifying[EID].isna().any() or qualifying.duplicated([RESEARCHER_ID, EID]).any():
        raise ValueError(
            "Qualifying professor-publication rows require non-null, unique pair keys."
        )

    publication_counts = qualifying.groupby(RESEARCHER_ID)[EID].size()
    impact_columns = (
        RESEARCHER_ID,
        EID,
        PUBYEAR,
        *RELATIVE_PERFORMANCE_OUTCOMES,
        *FRACTIONAL_TOP_COLUMNS,
    )
    impact_articles = filter_regression_article_impacts(
        qualifying.loc[:, [column for column in impact_columns if column in qualifying]]
    )
    impact_outcomes = (*RELATIVE_PERFORMANCE_OUTCOMES, *ABSOLUTE_TOP_PERCENTILE_OUTCOMES)
    impact = (
        aggregate_regression_input(impact_articles)
        .set_index(RESEARCHER_ID)
        .reindex(columns=list(impact_outcomes))
    )
    result = baseline.copy()
    result[N_PUBLIC] = result[RESEARCHER_ID].map(publication_counts).fillna(0).astype("int64")
    for column in impact_outcomes:
        values = result[RESEARCHER_ID].map(impact[column])
        if column in ABSOLUTE_TOP_PERCENTILE_OUTCOMES:
            values = values.mask(result[N_PUBLIC].eq(0), 0.0)
        result[column] = values
    return result, qualifying
