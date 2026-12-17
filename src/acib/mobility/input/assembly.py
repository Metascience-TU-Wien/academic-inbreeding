# Copyright © 2026 TU Wien

"""Prepare article-author rows for Mobility in their processing order."""

from __future__ import annotations

import pandas as pd

from acib.mobility.constants import (
    AFFILIATION_PUBLICATION_SUBTYPES,
    ARTICLE_AFFILIATION_ID,
    ARTICLE_SUBTYPE,
)

from .affiliations import (
    clean_affiliations,
    explode_affiliations,
    explode_articles_to_author_affiliations,
)
from .profiles import (
    add_mobility_author_profile_ids,
    apply_disambiguated_author_ids,
    apply_historical_author_ids,
    keep_resolved_authors,
)
from .publications import (
    attach_publication_author_counts,
    attach_publication_general_asjc_subject_areas,
    count_publication_authors,
    extract_publication_general_asjc_subject_areas,
)


def process_input_data(
    *,
    author_affiliations: pd.DataFrame,
    articles: pd.DataFrame,
    resolved_authors: pd.DataFrame,
    explode_by_affiliations: bool = True,
    max_workers: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare publication-author rows and cleaned affiliations.

    Publication counts and ASJC summaries are computed before filtering to local
    resolved authors, preserving full-publication evidence.

    :param author_affiliations: Affiliation metadata table.
    :param articles: Article-author evidence rows.
    :param resolved_authors: Final disambiguation selections.
    :param explode_by_affiliations: Whether to return one row per affiliation.
    :param max_workers: Maximum worker count for large affiliation batches.
    :return: Prepared article-author rows and normalized affiliations.
    """
    resolved_authors = add_mobility_author_profile_ids(resolved_authors)
    affiliations = clean_affiliations(author_affiliations)
    article_authors = articles.loc[articles[ARTICLE_AFFILIATION_ID].notna()].copy()
    if ARTICLE_SUBTYPE not in article_authors:
        raise KeyError(f"Mobility article input is missing required column '{ARTICLE_SUBTYPE}'.")
    subtype = article_authors[ARTICLE_SUBTYPE].astype("string").str.strip().str.casefold()
    article_authors = article_authors.loc[subtype.isin(AFFILIATION_PUBLICATION_SUBTYPES)].copy()
    article_authors = explode_articles_to_author_affiliations(
        article_authors, affiliations, max_workers=max_workers
    )
    article_authors = apply_historical_author_ids(article_authors, resolved_authors)
    article_authors = apply_disambiguated_author_ids(article_authors, resolved_authors)
    publication_author_counts = count_publication_authors(article_authors)
    publication_subject_areas = extract_publication_general_asjc_subject_areas(article_authors)
    article_authors = keep_resolved_authors(article_authors, resolved_authors)
    article_authors = attach_publication_author_counts(article_authors, publication_author_counts)
    article_authors = attach_publication_general_asjc_subject_areas(
        article_authors, publication_subject_areas
    )
    if explode_by_affiliations:
        article_authors = explode_affiliations(article_authors)
    return article_authors, affiliations
