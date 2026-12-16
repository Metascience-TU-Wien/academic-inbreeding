# Copyright © 2026 TU Wien

"""Attach outgoing references and index incoming citations."""

from __future__ import annotations

import pandas as pd

from acib.constants import EID as EID_COLUMN
from acib.name_disambiguation.constants import (
    CITED_EID,
    CITING_EID,
)
from acib.name_disambiguation.scoring.common import normalize_identifier


def add_cited_side_reference_edges(
    *,
    article_reference_df: pd.DataFrame | None,
    cited_article_ids: set[str],
    citing_papers_by_cited_article: dict[str, set[str]],
) -> None:
    """Index external papers citing candidate articles for co-citation evidence.

    :param article_reference_df: Citation-edge table.
    :param cited_article_ids: Candidate-owned articles to search for.
    :param citing_papers_by_cited_article: Mutable citation index to update.
    """
    if (
        article_reference_df is None
        or article_reference_df.empty
        or not cited_article_ids
        or not {CITING_EID, CITED_EID}.issubset(article_reference_df.columns)
    ):
        return
    references = article_reference_df.loc[:, [CITING_EID, CITED_EID]].copy()
    references[CITING_EID] = normalized_identifier_series(references[CITING_EID])
    references[CITED_EID] = normalized_identifier_series(references[CITED_EID])
    references = references[
        references[CITING_EID].ne("") & references[CITED_EID].isin(cited_article_ids)
    ]
    for cited_eid, citing_eids in references.groupby(CITED_EID)[CITING_EID]:
        citing_papers_by_cited_article[cited_eid].update(citing_eids)


def attach_article_references(
    *,
    article_author_df: pd.DataFrame,
    article_reference_df: pd.DataFrame | None,
    author_id_column: str,
) -> pd.DataFrame:
    """Attach cited references to author-article rows via `eid -> citing_eid`.

    The article-author table remains the source of author/article ownership. The
    reference table is only an edge list from citing article to cited article.

    :param article_author_df: Article ownership rows.
    :param article_reference_df: Optional citation edges.
    :param author_id_column: Author identifier column in the ownership table.
    :return: Ownership rows with cited-reference values attached.
    """
    article_author_df = article_author_df.copy()
    article_author_df[EID_COLUMN] = normalized_identifier_series(
        series=article_author_df[EID_COLUMN]
    )

    if article_reference_df is None or article_reference_df.empty:
        return article_author_df
    if not {CITING_EID, CITED_EID}.issubset(article_reference_df.columns):
        return article_author_df

    article_keys = article_author_df.loc[:, [EID_COLUMN, author_id_column]].dropna(
        subset=[EID_COLUMN]
    )
    if article_keys.empty:
        return article_author_df

    references = article_reference_df.loc[:, [CITING_EID, CITED_EID]].copy()
    references[CITING_EID] = normalized_identifier_series(references[CITING_EID])
    references[CITED_EID] = normalized_identifier_series(references[CITED_EID])
    references = references[(references[CITING_EID] != "") & (references[CITED_EID] != "")]
    references = references.drop_duplicates()
    if references.empty:
        return article_author_df

    reference_rows = article_keys.merge(
        references,
        left_on=EID_COLUMN,
        right_on=CITING_EID,
        how="inner",
        copy=False,
    )
    if reference_rows.empty:
        return article_author_df

    reference_rows = reference_rows.loc[:, [EID_COLUMN, author_id_column, CITED_EID]]
    reference_rows = reference_rows.drop_duplicates()

    return pd.concat([article_author_df, reference_rows], ignore_index=True, sort=False)


def normalized_identifier_series(series: pd.Series) -> pd.Series:
    """Normalize identifier values in a Series while preserving its index.

    :param series: Source identifier values.
    :return: Normalized string identifiers with empty missing values.
    """
    return series.map(normalize_identifier).fillna("")
