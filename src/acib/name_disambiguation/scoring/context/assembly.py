# Copyright © 2026 TU Wien

"""Assemble reusable context for pair scoring, clustering, and selection."""

from __future__ import annotations

from dataclasses import (
    dataclass,
    field,
)

import pandas as pd

from acib.common.geography import CityCountry
from acib.constants import AUTHOR_ID as AUTHOR_SCOPUS_ID_COLUMN
from acib.name_disambiguation.constants import (
    DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD,
    DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS,
    TEMPORAL_HARD_GAP_YEARS,
)
from acib.name_disambiguation.current_affiliations import CurrentAffiliationIndex
from acib.name_disambiguation.models import (
    AuthorRecord,
    StructuredProfileName,
)
from acib.name_disambiguation.scoring.common import (
    canonical_first_name,
    normalize_identifier,
)
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR,
    PairScoringWeights,
)

from .first_names import (
    FirstNameFrequencyIndex,
    build_first_name_frequency_index,
)
from .publications import (
    PublicationEvidenceIndex,
    build_publication_evidence_index,
)


@dataclass(slots=True)
class ScoringContext:
    """Reusable evidence indices for one scoring run.

    :param publication_index: Optional publication evidence lookup.
    :param first_name_index: Optional corpus frequency lookup.
    :param author_addresses: Direct affiliation address pairs keyed by Scopus ID.
    :param affiliation_addresses: Normalized location pairs keyed by affiliation ID.
    :param structured_profile_names: Original normalized profile names keyed by Scopus ID.
    :param weighted_asjc_min_publications: Minimum distinct publications per eligible profile.
    :param weighted_asjc_merge_threshold: Minimum score for merging an eligible pair.
    :param scoring_weights: Numeric weights for pair evidence.
    :param require_initial_only_anchor: Require strong evidence for an initial-only name match.
    :param max_publication_gap_years: Maximum newly introduced publication gap during clustering.
    :param picker_profile_asjc: Supplemental profile codes used only by regular final selection.
    :param current_affiliations: Original current-affiliation evidence for scoring and selection.
    """

    publication_index: PublicationEvidenceIndex | None = None
    first_name_index: FirstNameFrequencyIndex | None = None
    author_addresses: dict[str, frozenset[CityCountry]] = field(default_factory=dict)
    affiliation_addresses: dict[str, CityCountry] = field(default_factory=dict)
    structured_profile_names: dict[str, StructuredProfileName] = field(default_factory=dict)
    weighted_asjc_min_publications: int = DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS
    weighted_asjc_merge_threshold: float = DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD
    scoring_weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS
    require_initial_only_anchor: bool = DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR
    max_publication_gap_years: int = TEMPORAL_HARD_GAP_YEARS
    picker_profile_asjc: dict[str, frozenset[int]] = field(default_factory=dict)
    current_affiliations: CurrentAffiliationIndex | None = None

    def uses_weighted_asjc(self, left_id: str, right_id: str) -> bool:
        """Check whether both profiles meet the distinct publication minimum.

        :param left_id: First Scopus author ID.
        :param right_id: Second Scopus author ID.
        :return: Whether to apply weighted specific ASJC and its merge threshold.
        """
        if self.publication_index is None:
            return False
        articles = self.publication_index.author_articles
        return all(
            author_id in articles
            and len(articles[author_id]) >= self.weighted_asjc_min_publications
            for author_id in (left_id, right_id)
        )


def pair_scoring_weights(context: ScoringContext | None) -> PairScoringWeights:
    """Get the configured pair weights or the original context-free defaults.

    :param context: Optional scoring context.
    :return: Pair evidence weights.
    """
    return context.scoring_weights if context is not None else DEFAULT_PAIR_SCORING_WEIGHTS


def build_scoring_context(
    authors: list[AuthorRecord] | None = None,
    article_author_df: pd.DataFrame | None = None,
    name_frequency_df: pd.DataFrame | None = None,
    *,
    article_reference_df: pd.DataFrame | None = None,
    author_addresses: dict[str, frozenset[CityCountry]] | None = None,
    affiliation_addresses: dict[str, CityCountry] | None = None,
    structured_profile_names: dict[str, StructuredProfileName] | None = None,
    current_affiliations: CurrentAffiliationIndex | None = None,
    author_aliases: dict[str, str] | None = None,
    weighted_asjc_min_publications: int = DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS,
    weighted_asjc_merge_threshold: float = DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD,
    scoring_weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS,
    require_initial_only_anchor: bool = DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR,
    max_publication_gap_years: int = TEMPORAL_HARD_GAP_YEARS,
) -> ScoringContext:
    """Assemble reusable scoring indices from author and article corpora.

    :param authors: Candidate author records or a prepared author frame.
    :param article_author_df: Optional article-author evidence table.
    :param name_frequency_df: Optional broad author corpus for name frequency.
    :param article_reference_df: Optional citation-edge table.
    :param author_addresses: Optional normalized direct affiliation address index.
    :param affiliation_addresses: Optional normalized affiliation location lookup.
    :param structured_profile_names: Optional original normalized profile names by Scopus ID.
    :param current_affiliations: Original current-affiliation evidence for scoring and selection.
    :param author_aliases: Resolved historical publication-owner IDs.
    :param weighted_asjc_min_publications: Minimum distinct publications per eligible profile.
    :param weighted_asjc_merge_threshold: Minimum score for merging an eligible pair.
    :param scoring_weights: Numeric weights for pair evidence.
    :param require_initial_only_anchor: Require strong evidence for an initial-only name match.
    :param max_publication_gap_years: Maximum newly introduced publication gap during clustering.
    :return: Context shared by pair and cluster scoring.
    """
    if isinstance(authors, pd.DataFrame) and article_author_df is None:
        article_author_df = authors
        authors = None

    candidate_author_ids = candidate_author_ids_from_authors(authors)

    return ScoringContext(
        publication_index=build_publication_evidence_index(
            article_author_df,
            article_reference_df=article_reference_df,
            candidate_author_ids=candidate_author_ids,
            index_addresses=True,
            author_aliases=author_aliases,
        ),
        first_name_index=build_first_name_frequency_index(authors, name_frequency_df),
        author_addresses=author_addresses if author_addresses is not None else {},
        affiliation_addresses=affiliation_addresses if affiliation_addresses is not None else {},
        structured_profile_names=structured_profile_names or {},
        current_affiliations=current_affiliations,
        weighted_asjc_min_publications=weighted_asjc_min_publications,
        weighted_asjc_merge_threshold=weighted_asjc_merge_threshold,
        scoring_weights=scoring_weights,
        require_initial_only_anchor=require_initial_only_anchor,
        max_publication_gap_years=max_publication_gap_years,
    )


def candidate_author_ids_from_authors(
    authors: pd.DataFrame | list[AuthorRecord] | None,
) -> set[str] | None:
    """Collect normalized Scopus IDs to restrict publication indexing.

    :param authors: Candidate author rows, parsed records, or ``None``.
    :return: Candidate ID set, or ``None`` when IDs are unavailable.
    """
    if authors is None:
        return None
    if isinstance(authors, pd.DataFrame):
        if AUTHOR_SCOPUS_ID_COLUMN not in authors.columns:
            return None
        return {
            normalize_identifier(value)
            for value in authors[AUTHOR_SCOPUS_ID_COLUMN].dropna().astype(str)
            if normalize_identifier(value)
        }
    return {author.author_id for author in authors if author.author_id}


def is_general_first_name(name: str, context: ScoringContext | None) -> bool:
    """Return whether a shared first name should receive the lower common-name score.

    :param name: Given-name token to check.
    :param context: Optional corpus frequency index.
    :return: Whether the token is classified as general/common.
    """
    canonical = canonical_first_name(name)
    if not canonical or context is None or context.first_name_index is None:
        return True
    return canonical in context.first_name_index.general_names
