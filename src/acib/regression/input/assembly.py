# Copyright © 2026 TU Wien

"""Assemble the publication-level and researcher-level regression inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import structlog

from acib.mobility.constants import (
    ARTICLE_COVER_DATE as COVER_DATE,
    ARTICLE_SUBTYPE,
)
from acib.name_disambiguation.constants import AUTHOR_IDS
from acib.regression.constants import (
    COAUTHORS_50_REACHABLE,
    N_COAUTHORS_50,
    PUBYEAR,
)
from acib.regression.fields import (
    FieldShareResult,
    professor_field_shares,
)
from acib.regression.input.history import resolve_mobility_proxy_history

from .aggregation import (
    aggregate_regression_input,
    coauthor_concentration_by_professor,
    empty_research_field_shares,
    regression_field_share_source_column,
    regression_grouping_column,
)
from .linkage import (
    filter_regression_article_impacts,
    merge_professor_article_data,
    select_professor_article_output_columns,
)
from .publications import (
    _research_subtype_mask,
    prepare_author_articles,
    research_subtype_articles,
)
from .sample import (
    filter_regression_authors,
    prepare_author_summary,
)

_logger = structlog.getLogger("acib.regression.input")


@dataclass(frozen=True, slots=True)
class RegressionInputBuildResult:
    """Contain both prepared outputs and field-share diagnostics.

    :param professor_articles: Publication-level professor records.
    :param regression_input: Aggregated researcher-level regression rows.
    :param field_shares: Field-share tables and diagnostics.
    """

    professor_articles: pd.DataFrame
    regression_input: pd.DataFrame
    field_shares: FieldShareResult


def build_regression_input(
    *,
    author_articles: pd.DataFrame,
    authors: pd.DataFrame,
    article_impacts: pd.DataFrame | None = None,
    disruption_indicators: pd.DataFrame | None = None,
    min_publications: int = 4,
    min_first_year: int | None = None,
    professor_title_pattern: str = "prof",
) -> pd.DataFrame:
    """Build researcher-level regression data.

    :param author_articles: Publication-author records.
    :param authors: Researcher summary records.
    :param article_impacts: Optional impact indicators keyed by item ID or EID.
    :param disruption_indicators: Optional publication disruption metrics.
    :param min_publications: Minimum publication count; the source keeps counts strictly greater
        than ``min_publications - 1``.
    :param min_first_year: Optional lower bound on career start year.
    :param professor_title_pattern: Case-insensitive professor title pattern.
    :return: Aggregated regression input.
    """
    return build_regression_inputs(
        author_articles=author_articles,
        authors=authors,
        article_impacts=article_impacts,
        disruption_indicators=disruption_indicators,
        min_publications=min_publications,
        min_first_year=min_first_year,
        professor_title_pattern=professor_title_pattern,
    ).regression_input


def build_professor_article_input(
    *,
    author_articles: pd.DataFrame,
    authors: pd.DataFrame,
    article_impacts: pd.DataFrame | None = None,
    disruption_indicators: pd.DataFrame | None = None,
    min_publications: int = 4,
    min_first_year: int | None = None,
    professor_title_pattern: str = "prof",
) -> pd.DataFrame:
    """Build one row per professor-publication pair.

    Duplicate affiliation rows for the same researcher and publication are removed while a
    publication authored by distinct researchers remains represented for each researcher.

    :param author_articles: Publication-author records.
    :param authors: Researcher summary records.
    :param article_impacts: Optional impact indicators keyed by item ID or EID.
    :param disruption_indicators: Optional publication disruption metrics.
    :param min_publications: Minimum publications under the source's strict threshold semantics.
    :param min_first_year: Optional lower bound on career start year.
    :param professor_title_pattern: Case-insensitive professor title pattern.
    :return: Selected publication-level output columns.
    """
    result = prepare_author_articles(
        author_articles=author_articles,
        article_impacts=article_impacts,
        disruption_indicators=disruption_indicators,
        author_aliases=resolve_mobility_proxy_history(authors),
    )
    authors_result = filter_regression_authors(
        authors=prepare_author_summary(authors),
        min_publications=min_publications,
        min_first_year=min_first_year,
        professor_title_pattern=professor_title_pattern,
    )
    return select_professor_article_output_columns(
        merge_professor_article_data(author_articles=result, authors=authors_result)
    )


def build_regression_inputs(
    *,
    author_articles: pd.DataFrame,
    authors: pd.DataFrame,
    article_impacts: pd.DataFrame | None = None,
    disruption_indicators: pd.DataFrame | None = None,
    min_publications: int = 4,
    min_first_year: int | None = None,
    professor_title_pattern: str = "prof",
) -> RegressionInputBuildResult:
    """Build publication-level and researcher-level regression inputs together.

    :param author_articles: Publication-author records.
    :param authors: Researcher summary records.
    :param article_impacts: Optional impact indicators keyed by item ID or EID.
    :param disruption_indicators: Optional publication disruption metrics.
    :param min_publications: Minimum publication count under source strict semantics.
    :param min_first_year: Optional lower bound on career start year.
    :param professor_title_pattern: Case-insensitive professor title pattern.
    :return: Both output tables and field-share result.
    """
    _logger.info(
        "Building regression inputs",
        author_article_rows=len(author_articles),
        author_rows=len(authors),
    )
    articles = prepare_author_articles(
        author_articles=author_articles,
        article_impacts=article_impacts,
        disruption_indicators=disruption_indicators,
        author_aliases=resolve_mobility_proxy_history(authors),
    )
    if ARTICLE_SUBTYPE not in articles.columns:
        raise KeyError(f"Regression article input is missing required column '{ARTICLE_SUBTYPE}'.")
    year_evidence_columns = [
        column for column in (AUTHOR_IDS, COVER_DATE, PUBYEAR) if column in articles
    ]
    author_summary = filter_regression_authors(
        authors=prepare_author_summary(
            authors,
            research_articles=articles.loc[_research_subtype_mask(articles), year_evidence_columns],
        ),
        min_publications=min_publications,
        min_first_year=min_first_year,
        professor_title_pattern=professor_title_pattern,
    )
    professor_articles = merge_professor_article_data(
        author_articles=articles, authors=author_summary
    )
    # Release the expanded author-slot table before allocating per-professor summaries.
    del articles
    group = regression_grouping_column(professor_articles)
    research_professor_articles = research_subtype_articles(professor_articles)
    if research_professor_articles.empty:
        researcher_ids = professor_articles[group].drop_duplicates().tolist()
        coauthor_concentration = pd.DataFrame(
            {
                group: researcher_ids,
                N_COAUTHORS_50: np.zeros(len(researcher_ids), dtype=int),
                COAUTHORS_50_REACHABLE: np.zeros(len(researcher_ids), dtype=int),
            }
        )
    else:
        coauthor_concentration = coauthor_concentration_by_professor(research_professor_articles)
    shares = (
        empty_research_field_shares(professor_articles, group)
        if research_professor_articles.empty
        else professor_field_shares(
            research_professor_articles,
            group_column=group,
            field_column=regression_field_share_source_column(professor_articles),
        )
    )
    regression = aggregate_regression_input(filter_regression_article_impacts(professor_articles))
    regression = regression.merge(coauthor_concentration, on=group, how="left")
    regression[N_COAUTHORS_50] = regression[N_COAUTHORS_50].fillna(0).astype(int)
    regression[COAUTHORS_50_REACHABLE] = regression[COAUTHORS_50_REACHABLE].fillna(0).astype(int)
    regression = regression.merge(shares.shares, on=group, how="left")
    return RegressionInputBuildResult(
        select_professor_article_output_columns(professor_articles), regression, shares
    )
