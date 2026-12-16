# Copyright © 2026 TU Wien

"""Run disambiguation batches and retain the original service entry points."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pandas as pd
import structlog

from acib.common.geography import CityCountry
from acib.constants import (
    EID as EID_COLUMN,
    RESEARCHER_ID as RESEARCHER_ID_COLUMN_NAME,
)
from acib.name_disambiguation.constants import (
    DEFAULT_REQUIRE_STAFF_ASJC,
    DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD,
    DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS,
    TEMPORAL_HARD_GAP_YEARS,
)
from acib.name_disambiguation.input.candidates import (
    prepare_disambiguation_author_frame,
)
from acib.name_disambiguation.scoring.context import build_scoring_context
from acib.name_disambiguation.scoring.pairs import score_all_pairs
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR,
    PairScoringWeights,
)
from acib.name_disambiguation.selection.evidence import (
    asjc_code_matches_cluster,
    build_final_selection_scores,
    cluster_subject_codes_by_cluster,
    current_affiliation_ids_by_author,
    extract_inferred_asjc_codes,
    extract_inferred_asjc_labels,
    extract_inferred_parent_asjc_codes,
    extract_researcher_given_name_tokens,
    extract_researcher_university_name,
    extract_scopus_asjc_codes,
    full_given_name_tokens,
    infer_researcher_gender,
    scopus_affiliation_ids_for_university,
)
from acib.name_disambiguation.selection.picker import (
    apply_publication_span_quality_control,
    publication_span,
    select_final_author,
)

from .affiliations.current import CurrentAffiliationIndex
from .clustering import cluster_authors
from .models import (
    BatchDisambiguationResult,
    StructuredProfileName,
)

__all__ = [
    "apply_publication_span_quality_control",
    "asjc_code_matches_cluster",
    "build_final_selection_scores",
    "cluster_subject_codes_by_cluster",
    "current_affiliation_ids_by_author",
    "disambiguate_batch",
    "disambiguate_batch_worker",
    "disambiguate_batches",
    "extract_inferred_asjc_codes",
    "extract_inferred_asjc_labels",
    "extract_inferred_parent_asjc_codes",
    "extract_researcher_given_name_tokens",
    "extract_researcher_university_name",
    "extract_scopus_asjc_codes",
    "full_given_name_tokens",
    "infer_researcher_gender",
    "initialize_disambiguation_worker",
    "publication_span",
    "scopus_affiliation_ids_for_university",
    "select_final_author",
    "single_candidate_batch",
]

_logger = structlog.getLogger(__name__)
_WORKER_CONTEXT: Any = None


def initialize_disambiguation_worker(context: Any) -> None:
    """Set the process-local scoring context for batch workers.

    :param context: Shared publication and first-name scoring context.
    """
    global _WORKER_CONTEXT
    _WORKER_CONTEXT = context


def disambiguate_batch_worker(
    payload: tuple[str, pd.DataFrame, float, float, bool],
) -> BatchDisambiguationResult:
    """Run one process-pool payload using the initialized scoring context.

    :param payload: Researcher ID, author rows, pair-score thresholds, and picker policy.
    :return: Results for the supplied researcher batch.
    """
    sc_id, authors, same_author_score_threshold, possible_author_score_threshold, require_asjc = (
        payload
    )
    return disambiguate_batch(
        sc_id=sc_id,
        authors=authors,
        context=_WORKER_CONTEXT,
        same_author_score_threshold=same_author_score_threshold,
        possible_author_score_threshold=possible_author_score_threshold,
        require_staff_asjc=require_asjc,
    )


def disambiguate_batches(
    author_df: pd.DataFrame,
    *,
    article_author_df: pd.DataFrame | None = None,
    article_reference_df: pd.DataFrame | None = None,
    author_addresses: dict[str, frozenset[CityCountry]] | None = None,
    affiliation_addresses: dict[str, CityCountry] | None = None,
    structured_profile_names: dict[str, StructuredProfileName] | None = None,
    current_affiliations: CurrentAffiliationIndex | None = None,
    name_frequency_df: pd.DataFrame | None = None,
    author_aliases: dict[str, str] | None = None,
    picker_profile_asjc: dict[str, frozenset[int]] | None = None,
    same_author_score_threshold: float = 6.0,
    possible_author_score_threshold: float = 3.0,
    weighted_asjc_min_publications: int = DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS,
    weighted_asjc_merge_threshold: float = DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD,
    scoring_weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS,
    max_workers: int = 1,
    require_initial_only_anchor: bool = DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR,
    max_publication_gap_years: int = TEMPORAL_HARD_GAP_YEARS,
    require_staff_asjc: bool = DEFAULT_REQUIRE_STAFF_ASJC,
) -> list[BatchDisambiguationResult]:
    """Run pair scoring, clustering, and selection for each researcher batch.

    :param author_df: Matched author candidate rows.
    :param article_author_df: Optional publication-author evidence table.
    :param article_reference_df: Optional citation-edge table.
    :param author_addresses: Optional normalized direct affiliation address index.
    :param affiliation_addresses: Optional normalized affiliation location lookup.
    :param structured_profile_names: Optional original normalized profile names by Scopus ID.
    :param current_affiliations: Original current-affiliation evidence for scoring and selection.
    :param name_frequency_df: Optional broad author corpus.
    :param author_aliases: Resolved historical publication-owner IDs.
    :param picker_profile_asjc: Same-ID profile evidence for the regular final selector.
    :param same_author_score_threshold: Minimum score for a same-author decision.
    :param possible_author_score_threshold: Minimum score for a possible-match decision.
    :param require_staff_asjc: Require staff subject evidence for automatic final selection.
    :param weighted_asjc_min_publications: Minimum distinct publications per eligible profile.
    :param weighted_asjc_merge_threshold: Minimum score for merging an eligible pair.
    :param scoring_weights: Numeric weights for pair evidence.
    :param max_workers: Maximum parallel worker processes.
    :param require_initial_only_anchor: Require strong evidence for an initial-only name match.
    :param max_publication_gap_years: Maximum newly introduced publication gap during clustering.
    :return: One result per researcher batch.
    :raises ValueError: If no author candidates are supplied.
    """
    author_df = prepare_disambiguation_author_frame(author_df)
    _logger.info("Prepared author candidates", author_rows=len(author_df))

    if author_df.empty:
        raise ValueError("No author candidates were found in the configured author file.")

    _logger.info(
        "Building disambiguation scoring context",
        article_author_rows=0 if article_author_df is None else len(article_author_df),
        article_reference_rows=0 if article_reference_df is None else len(article_reference_df),
        name_frequency_rows=0 if name_frequency_df is None else len(name_frequency_df),
    )
    shared_context = build_scoring_context(
        authors=author_df,
        article_author_df=article_author_df,
        article_reference_df=article_reference_df,
        author_addresses=author_addresses,
        structured_profile_names=structured_profile_names,
        current_affiliations=current_affiliations,
        affiliation_addresses=affiliation_addresses,
        name_frequency_df=name_frequency_df,
        author_aliases=author_aliases,
        weighted_asjc_min_publications=weighted_asjc_min_publications,
        weighted_asjc_merge_threshold=weighted_asjc_merge_threshold,
        scoring_weights=scoring_weights,
        require_initial_only_anchor=require_initial_only_anchor,
        max_publication_gap_years=max_publication_gap_years,
    )
    shared_context.picker_profile_asjc = picker_profile_asjc or {}
    _logger.info("Built disambiguation scoring context")

    if RESEARCHER_ID_COLUMN_NAME not in author_df.columns:
        _logger.info(
            "Disambiguating one author batch without researcher ID grouping",
            author_rows=len(author_df),
        )
        return [
            disambiguate_batch(
                sc_id="",
                authors=author_df,
                context=shared_context,
                require_staff_asjc=require_staff_asjc,
            )
        ]

    results: list[BatchDisambiguationResult] = []
    group_sizes = author_df.groupby(RESEARCHER_ID_COLUMN_NAME)[EID_COLUMN].transform("size")
    ambiguous_authors = author_df.loc[group_sizes.gt(1)].reset_index(drop=True)
    singleton_authors = author_df.loc[group_sizes.eq(1)].reset_index(drop=True)
    _logger.info(
        "Partitioned author candidates",
        ambiguous_batch_count=ambiguous_authors[RESEARCHER_ID_COLUMN_NAME].nunique(),
        ambiguous_author_rows=len(ambiguous_authors),
        singleton_batch_count=singleton_authors[RESEARCHER_ID_COLUMN_NAME].nunique(),
        singleton_author_rows=len(singleton_authors),
    )

    max_workers = max(1, int(max_workers))
    _logger.info(
        "Processing ambiguous disambiguation batches",
        batch_count=ambiguous_authors[RESEARCHER_ID_COLUMN_NAME].nunique(),
        max_workers=max_workers,
    )
    if max_workers == 1:
        for sc_id, batch in ambiguous_authors.groupby(RESEARCHER_ID_COLUMN_NAME, sort=True):
            results.append(
                disambiguate_batch(
                    sc_id=str(sc_id),
                    authors=batch.reset_index(drop=True),
                    context=shared_context,
                    same_author_score_threshold=same_author_score_threshold,
                    possible_author_score_threshold=possible_author_score_threshold,
                    require_staff_asjc=require_staff_asjc,
                )
            )
    else:
        ambiguous_payloads = [
            (
                str(sc_id),
                batch.reset_index(drop=True),
                same_author_score_threshold,
                possible_author_score_threshold,
                require_staff_asjc,
            )
            for sc_id, batch in ambiguous_authors.groupby(RESEARCHER_ID_COLUMN_NAME, sort=True)
        ]
        if len(ambiguous_payloads) <= 1:
            for (
                sc_id,
                batch,
                same_threshold,
                possible_threshold,
                require_asjc,
            ) in ambiguous_payloads:
                results.append(
                    disambiguate_batch(
                        sc_id=sc_id,
                        authors=batch,
                        context=shared_context,
                        same_author_score_threshold=same_threshold,
                        possible_author_score_threshold=possible_threshold,
                        require_staff_asjc=require_asjc,
                    )
                )
            ambiguous_payloads = []
        if ambiguous_payloads:
            with ProcessPoolExecutor(
                max_workers=max_workers,
                initializer=initialize_disambiguation_worker,
                initargs=(shared_context,),
            ) as executor:
                results.extend(executor.map(disambiguate_batch_worker, ambiguous_payloads))

    _logger.info(
        "Processing single-candidate disambiguation batches",
        batch_count=singleton_authors[RESEARCHER_ID_COLUMN_NAME].nunique(),
    )
    for sc_id, batch in singleton_authors.groupby(RESEARCHER_ID_COLUMN_NAME, sort=True):
        results.append(
            single_candidate_batch(
                sc_id=str(sc_id),
                authors=batch.reset_index(drop=True),
                context=shared_context,
                require_staff_asjc=require_staff_asjc,
            )
        )
    _logger.info("Finished disambiguation batches", batch_count=len(results))
    return results


def single_candidate_batch(
    sc_id: str,
    authors: pd.DataFrame,
    *,
    context: Any = None,
    require_staff_asjc: bool = DEFAULT_REQUIRE_STAFF_ASJC,
) -> BatchDisambiguationResult:
    """Create a final selection for a researcher with one candidate author.

    :param sc_id: Researcher identifier.
    :param authors: Prepared candidate frame containing exactly one row.
    :param context: Shared publication evidence, if available.
    :param require_staff_asjc: Require staff subject evidence for automatic final selection.
    :return: Single-candidate selection and cluster result.
    """
    clusters = cluster_authors(authors=authors, decisions=pd.DataFrame())
    if not clusters.empty:
        clusters = clusters.copy()
        clusters[RESEARCHER_ID_COLUMN_NAME] = sc_id

    final_selection, selection_scores = select_final_author(
        authors=authors,
        clusters=clusters,
        sc_id=sc_id,
        context=context,
        require_staff_asjc=require_staff_asjc,
    )
    final_selection = apply_publication_span_quality_control(final_selection, clusters)
    return BatchDisambiguationResult(
        sc_id=sc_id,
        authors=authors,
        decisions=pd.DataFrame(),
        clusters=clusters,
        final_selection=final_selection,
        final_selection_scores=selection_scores,
    )


def disambiguate_batch(
    sc_id: str,
    authors: pd.DataFrame,
    context: Any,
    *,
    same_author_score_threshold: float = 6.0,
    possible_author_score_threshold: float = 3.0,
    require_staff_asjc: bool = DEFAULT_REQUIRE_STAFF_ASJC,
) -> BatchDisambiguationResult:
    """Disambiguate one candidate batch and select a linked author when possible.

    :param sc_id: Researcher identifier for this batch.
    :param authors: Prepared author candidate rows.
    :param context: Shared publication and name-frequency evidence.
    :param same_author_score_threshold: Minimum score for merging a pair.
    :param possible_author_score_threshold: Minimum score for a possible match.
    :param require_staff_asjc: Require staff subject evidence for automatic final selection.
    :return: Pair decisions, clusters, and final-selection evidence.
    """
    decisions = score_all_pairs(
        authors,
        context=context,
        same_author_score_threshold=same_author_score_threshold,
        possible_author_score_threshold=possible_author_score_threshold,
    )
    publication_index = context.publication_index if context is not None else None
    clusters = cluster_authors(
        authors=authors,
        decisions=decisions,
        publication_years=publication_index.author_publication_years if publication_index else None,
        max_publication_gap_years=(
            context.max_publication_gap_years if context is not None else TEMPORAL_HARD_GAP_YEARS
        ),
    )
    if not clusters.empty:
        clusters = clusters.copy()
        clusters[RESEARCHER_ID_COLUMN_NAME] = sc_id

    final_selection, selection_scores = select_final_author(
        authors=authors,
        clusters=clusters,
        sc_id=sc_id,
        context=context,
        require_staff_asjc=require_staff_asjc,
    )
    final_selection = apply_publication_span_quality_control(final_selection, clusters)
    return BatchDisambiguationResult(
        sc_id=sc_id,
        authors=authors,
        decisions=decisions,
        clusters=clusters,
        final_selection=final_selection,
        final_selection_scores=selection_scores,
    )
