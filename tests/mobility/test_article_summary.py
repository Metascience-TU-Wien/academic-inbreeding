# Copyright © 2026 TU Wien

from __future__ import annotations

import pandas as pd

from acib.mobility.article_summary import (
    coauthor_summary,
    unique_mobility_article_export,
)
from acib.mobility.schemas import MobilityAuthorArticlesOutputSchema


def test_coauthor_summary_calculates_median_from_unique_valid_publications() -> None:
    """Use one coauthor count per valid EID and include solo-authored papers."""
    articles = pd.DataFrame(
        {
            "eid": ["solo", "two-coauthors", "many-coauthors", "many-coauthors", None],
            "n_authors_on_publication": [1, 3, 8, 100, 20],
        }
    )

    result = coauthor_summary(articles)

    assert result["total_coauthors_across_publications"] == 9
    assert result["mean_coauthors_per_publication"] == 3.0
    assert result["median_coauthors_per_publication"] == 2.0


def test_coauthor_summary_returns_missing_median_when_counts_are_unavailable() -> None:
    """Return missing summaries when no usable publication author counts exist."""
    result = coauthor_summary(
        pd.DataFrame(
            {
                "eid": ["bad-count"],
                "n_authors_on_publication": ["not-a-number"],
            }
        )
    )

    assert pd.isna(result["median_coauthors_per_publication"])


def test_unique_article_export_preserves_integer_author_id_dtype() -> None:
    """Keep identifiers integral after combining profile and article row data."""
    articles = pd.DataFrame(
        {
            "eid": ["e1"],
            "author_ids": [12345.0],
            "author_afids": ["10"],
            "unmapped_id": [""],
            "mobility_author_profile_id": [12345],
            "selected_author_ids": ["[12345]"],
            "subtype": ["ar"],
        }
    )
    authors = pd.DataFrame(
        {
            "mobility_author_profile_id": [12345],
            "selected_author_ids": ["[12345]"],
        }
    )

    exported = unique_mobility_article_export(articles, authors)

    assert exported["author_ids"].dtype == "int64"
    assert exported["author_ids"].tolist() == [12345]
    MobilityAuthorArticlesOutputSchema.validate(exported, lazy=True)
