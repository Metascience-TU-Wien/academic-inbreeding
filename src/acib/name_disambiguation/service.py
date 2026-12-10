# Copyright © 2026 TU Wien

"""Business logic for batched disambiguation and final author assignment."""

from __future__ import annotations

import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from typing import Any

import pandas as pd
import structlog

from acib.common.geography import CityCountry
from acib.common.names import given_tokens, split_name
from acib.constants import (
    AFFILIATION_ID_CURRENT,
    AFFILIATION_IDS_CURRENT,
    AFFILIATION_IDS_CURRENT_PARENT,
    AUTHOR_ID as AUTHOR_SCOPUS_ID_COLUMN,
    EID as EID_COLUMN,
    GIVEN_NAME,
    GIVEN_NAME_PREFERRED,
    INFERRED_ASJC_CODES,
    RESEARCHER_ID as RESEARCHER_ID_COLUMN_NAME,
    SUBJECT_AREAS,
    UNIVERSITY_NAME as UNIVERSITY_NAME_COLUMN,
)
from acib.name_disambiguation.constants import (
    ARTICLE_PARENT_SUBJECT_CODES,
    ARTICLE_PARENT_SUBJECT_COVERAGE,
    ARTICLE_PARENT_SUBJECT_OVERLAP_CODES,
    ARTICLE_PARENT_SUBJECT_OVERLAP_COUNT,
    AUTHOR_IDS,
    BROAD_PUBLICATION_MATCH_COUNT,
    CANONICAL_GIVEN_NAME,
    CLUSTER_CURRENT_AFFILIATION_IDS,
    CLUSTER_GENDER,
    CLUSTER_GENDER_SOURCE,
    CLUSTER_GIVEN_NAME_TOKENS,
    CLUSTER_ID,
    CLUSTER_LEVEL_TWO_SUBJECT_CODES,
    CLUSTER_SIZE,
    CLUSTER_SUBJECT_CODES,
    CLUSTER_SUBJECT_COUNT,
    CURRENT_AFFILIATION_OVERLAP_COUNT,
    CURRENT_AFFILIATION_OVERLAP_IDS,
    DEFAULT_REQUIRE_STAFF_ASJC,
    DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD,
    DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS,
    DISAMBIGUATED_CLUSTER_ID,
    EXACT_INFERRED_COVERAGE,
    EXACT_OVERLAP_CODES,
    EXACT_OVERLAP_COUNT,
    EXACT_SPECIFIC_COVERAGE,
    EXACT_SPECIFIC_OVERLAP_CODES,
    EXACT_SPECIFIC_OVERLAP_COUNT,
    GENDER_COMPATIBLE,
    INFERRED_ASJC_LABELS,
    INFERRED_CODE_COVERAGE,
    INFERRED_CODE_OVERLAP_CODES,
    INFERRED_CODE_OVERLAP_COUNT,
    INFERRED_COVERAGE,
    OVERLAP_CODES,
    OVERLAP_COUNT,
    PROFILE_PARENT_SUBJECT_CODES,
    PROFILE_PARENT_SUBJECT_COVERAGE,
    PROFILE_PARENT_SUBJECT_OVERLAP_CODES,
    PROFILE_PARENT_SUBJECT_OVERLAP_COUNT,
    PUBLICATION_END,
    PUBLICATION_START,
    RESEARCHER_GENDER,
    RESEARCHER_GENDER_SOURCE,
    RESEARCHER_GIVEN_NAME_COVERAGE,
    RESEARCHER_GIVEN_NAME_OVERLAP_COUNT,
    RESEARCHER_GIVEN_NAME_OVERLAP_TOKENS,
    RESEARCHER_GIVEN_NAME_TOKENS,
    SELECTION_PLAUSIBILITY,
    SPECIFIC_PUBLICATION_MATCH_COUNT,
    SUBJECT_AREAS_PARSED,
    TEMPORAL_HARD_GAP_YEARS,
    TEMPORAL_HARD_SPAN_YEARS,
    UNIVERSITY_AFFILIATION_IDS,
)
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR,
    PairScoringWeights,
)
from acib.name_matching.constants import NAME, RESEARCHER_NAME, SCOPUS_ID_MAPPING

from .asjc import is_level_two_asjc_code, level_two_asjc_code, level_two_asjc_codes
from .clustering import cluster_authors
from .current_affiliations import CurrentAffiliationIndex, lookup_current_affiliations
from .data import prepare_disambiguation_author_frame
from .gender import (
    GenderEvidence,
    combine_gender_evidence,
    genders_conflict,
    infer_gender_from_full_name,
    infer_gender_from_given_name,
)
from .models import (
    BatchDisambiguationResult,
    FinalAuthorSelection,
    StructuredProfileName,
)
from .name_alignment import align_shifted_preferred_surname
from .normalization import strip_parenthesized_given_name_text
from .parsing import (
    author_from_row,
    parse_embedded_json,
    parse_subject_area_triplet_codes,
    parse_subject_areas,
)
from .picker_compatibility import (
    REPORTED_COMPATIBILITY_STAFF_CODES,
    has_own_target_publication,
    institutional_compatibility_links,
    matching_first_names,
    reported_compatibility_pairs,
    specific_compatibility_pairs,
)
from .scoring import score_all_pairs
from .scoring_common import normalize_person_name, parse_collection_field
from .scoring_context import PublicationEvidenceIndex, build_scoring_context
from .scoring_evidence import (
    normalize_current_affiliation_id,
    parse_current_affiliation_id_values,
)

_logger = structlog.getLogger(__name__)
_WORKER_CONTEXT: Any = None
_INFERRED_ASJC_PARENT_CODES_COLUMN = "inferred_asjc_parent_codes"
_INFERRED_ASJC_PARENT_CODES_JSON_COLUMN = "inferred_asjc_parent_codes_json"
_ELIGIBLE = "eligible"
_COMPATIBILITY_LAYER = "asjc_compatibility_layer"
_COMPATIBILITY_PAIRS = "asjc_compatibility_pairs"
_FALLBACK_EVIDENCE_PASSED = "asjc_fallback_evidence_passed"
_FALLBACK_REJECTION = "asjc_fallback_rejection_reason"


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


def apply_publication_span_quality_control(
    selection: FinalAuthorSelection,
    clusters: pd.DataFrame,
) -> FinalAuthorSelection:
    """Suppress automatic selections with implausibly long publication histories.

    :param selection: Current final author selection.
    :param clusters: Cluster rows used to inspect the selected publication span.
    :return: Original selection or a manual-review selection.
    """
    if selection.selected_cluster_id is None or selection.status == "manual_selection_required":
        return selection
    if clusters.empty or CLUSTER_ID not in clusters:
        return selection

    cluster = clusters[clusters[CLUSTER_ID].astype(str).eq(str(selection.selected_cluster_id))]
    if cluster.empty:
        return selection
    span = publication_span(cluster)
    if span is None or span <= TEMPORAL_HARD_SPAN_YEARS:
        return selection

    start = int(pd.to_numeric(cluster[PUBLICATION_START], errors="coerce").min())
    end = int(pd.to_numeric(cluster[PUBLICATION_END], errors="coerce").max())
    return FinalAuthorSelection(
        sc_id=selection.sc_id,
        status="manual_selection_required",
        selected_cluster_id=None,
        selected_disambiguated_cluster_id="",
        selected_author_ids=[],
        possible_clusters=selection.possible_clusters or [selection.selected_author_ids],
        inferred_asjc_codes=selection.inferred_asjc_codes,
        scopus_asjc_codes=selection.scopus_asjc_codes,
        inferred_asjc_labels=selection.inferred_asjc_labels,
        reason=(
            "selected cluster has an implausible publication span "
            f"of {span} years ({start}-{end}); automatic selection suppressed for manual review. "
            f"Original reason: {selection.reason}"
        ),
    )


def publication_span(cluster: pd.DataFrame) -> int | None:
    """Calculate the span covered by cluster publication-year bounds.

    :param cluster: Cluster membership rows.
    :return: Difference between latest end and earliest start, or ``None``.
    """
    if PUBLICATION_START not in cluster or PUBLICATION_END not in cluster:
        return None
    starts = pd.to_numeric(cluster[PUBLICATION_START], errors="coerce").dropna()
    ends = pd.to_numeric(cluster[PUBLICATION_END], errors="coerce").dropna()
    if starts.empty or ends.empty:
        return None
    return int(ends.max() - starts.min())


def select_final_author(
    authors: pd.DataFrame,
    clusters: pd.DataFrame,
    sc_id: str,
    context: Any = None,
    *,
    require_staff_asjc: bool = DEFAULT_REQUIRE_STAFF_ASJC,
) -> tuple[FinalAuthorSelection, pd.DataFrame]:
    """Choose a final cluster using evidence, or request manual selection.

    :param authors: Prepared author rows for one researcher.
    :param clusters: Cluster memberships for those authors.
    :param sc_id: Researcher identifier.
    :param context: Optional shared scoring context.
    :param require_staff_asjc: Require staff subject evidence for automatic final selection.
    :return: Final selection and the per-cluster score table.
    """
    inferred_codes = sorted(extract_inferred_asjc_codes(authors=authors))
    inferred_labels = sorted(extract_inferred_asjc_labels(authors=authors))
    researcher_gender = infer_researcher_gender(authors=authors)

    if clusters.empty:
        return (
            FinalAuthorSelection(
                sc_id=sc_id,
                status="manual_selection_required",
                selected_cluster_id=None,
                selected_disambiguated_cluster_id="",
                selected_author_ids=[],
                possible_clusters=[],
                inferred_asjc_codes=inferred_codes,
                scopus_asjc_codes=sorted(extract_scopus_asjc_codes(authors=authors)),
                inferred_asjc_labels=inferred_labels,
                reason="no clusters available",
            ),
            pd.DataFrame(),
        )

    selection_scores = build_final_selection_scores(
        authors=authors,
        clusters=clusters,
        inferred_codes=inferred_codes,
        researcher_gender=researcher_gender,
        context=context,
    )
    has_staff_asjc = bool(inferred_codes or extract_inferred_parent_asjc_codes(authors))
    missing_required_asjc = require_staff_asjc and not has_staff_asjc
    if missing_required_asjc:
        eligible = selection_scores[SELECTION_PLAUSIBILITY].eq(_ELIGIBLE)
        selection_scores.loc[eligible, SELECTION_PLAUSIBILITY] = "staff_asjc_required"
    remaining = selection_scores.loc[selection_scores[SELECTION_PLAUSIBILITY].eq(_ELIGIBLE)]
    winner, status, reason = _pick_eligible_cluster(remaining)
    if missing_required_asjc:
        reason = "staff ASJC is required for automatic selection"
    elif remaining.empty and inferred_codes:
        fallback, rejection = _specific_fallback(authors, selection_scores, inferred_codes, context)
        if fallback is not None:
            winner = fallback
            status = "assigned_by_specific_asjc_compatibility"
            reason = "only one cluster passed specific ASJC compatibility and identity checks"
        elif rejection:
            reason = rejection
    if (
        not remaining.empty
        and not has_staff_asjc
        and not remaining[CURRENT_AFFILIATION_OVERLAP_COUNT].any()
    ):
        winner = None
        status = "manual_selection_required"
        reason = "no staff ASJC or current target-university affiliation supports selection"
    if winner is not None and len(remaining) == 1:
        if len(selection_scores) == 1 and len(winner[AUTHOR_IDS]) == 1:
            status = "assigned_single_candidate"
        else:
            status = "assigned_single_cluster"
    selection = FinalAuthorSelection(
        sc_id=sc_id,
        status=status,
        selected_cluster_id=int(winner[CLUSTER_ID]) if winner is not None else None,
        selected_disambiguated_cluster_id=(
            str(winner[DISAMBIGUATED_CLUSTER_ID]) if winner is not None else ""
        ),
        selected_author_ids=winner[AUTHOR_IDS] if winner is not None else [],
        possible_clusters=selection_scores[AUTHOR_IDS].tolist(),
        inferred_asjc_codes=inferred_codes,
        scopus_asjc_codes=(
            winner[CLUSTER_SUBJECT_CODES]
            if winner is not None
            else cluster_subject_codes_by_cluster(selection_scores)
        ),
        inferred_asjc_labels=inferred_labels,
        reason=reason,
    )
    if status == "assigned_by_specific_asjc_compatibility":
        selection = apply_publication_span_quality_control(selection, clusters)
        if selection.status == "manual_selection_required" and winner is not None:
            selection_scores.at[winner.name, _FALLBACK_REJECTION] = "publication_span_over_70_years"
    return selection, selection_scores


def _pick_eligible_cluster(
    remaining: pd.DataFrame,
) -> tuple[pd.Series | None, str, str]:
    """Narrow eligible clusters in priority order, retaining every tie.

    :param remaining: Clusters that passed the gender and ASJC checks.
    :return: Winning row, status, and explanatory reason, or a manual decision.
    """
    if remaining.empty:
        return (
            None,
            "manual_selection_required",
            "no cluster passed gender and broad staff ASJC plausibility checks",
        )
    if len(remaining) == 1:
        return remaining.iloc[0], "assigned_single_cluster", "only one plausible cluster"

    criteria = (
        (
            (remaining[CURRENT_AFFILIATION_OVERLAP_COUNT].gt(0),),
            "assigned_by_current_affiliation",
            "current target-university affiliation",
        ),
        (
            (remaining[RESEARCHER_GIVEN_NAME_OVERLAP_COUNT],),
            "assigned_by_researcher_given_name",
            "best positive full staff given-name overlap",
        ),
        (
            (remaining[SPECIFIC_PUBLICATION_MATCH_COUNT],),
            "assigned_by_article_asjc",
            "most publications with exact specific staff ASJC matches",
        ),
        (
            (remaining[BROAD_PUBLICATION_MATCH_COUNT],),
            "assigned_by_article_asjc",
            "most publications with staff ASJC parent matches",
        ),
        (
            (
                remaining[INFERRED_CODE_OVERLAP_COUNT],
                remaining[EXACT_SPECIFIC_OVERLAP_COUNT],
                remaining[PROFILE_PARENT_SUBJECT_OVERLAP_COUNT],
            ),
            "assigned_by_profile_asjc",
            "best hierarchical staff ASJC profile match",
        ),
    )
    for evidence, status, reason in criteria:
        for values in evidence:
            values = values.loc[remaining.index]
            best = values.max()
            if best > 0:
                remaining = remaining.loc[values.eq(best)]
        if len(remaining) == 1:
            return remaining.iloc[0], status, reason
    return None, "manual_selection_required", "plausible clusters remain tied after ranking"


def _specific_fallback(
    authors: pd.DataFrame,
    scores: pd.DataFrame,
    staff_codes: list[int],
    context: Any,
) -> tuple[pd.Series | None, str]:
    """Evaluate the specific fallback without ranking or mixing identity evidence across IDs.

    :param authors: Prepared candidate profiles for one staff record.
    :param scores: Per-cluster diagnostics to annotate in place.
    :param staff_codes: Actual inferred staff codes.
    :param context: Optional publication context.
    :return: Unique supported cluster and an optional manual-review reason.
    """
    index: PublicationEvidenceIndex | None = getattr(context, "publication_index", None)
    people = authors.drop_duplicates(subset=[AUTHOR_SCOPUS_ID_COLUMN])
    profiles = [author_from_row(row) for row in people.to_dict("records")]
    profile_codes = {
        p.author_id: {code for area in p.subject_areas if (code := area.code) is not None}
        for p in profiles
    }
    compatible = []
    staff = set(staff_codes)
    institutional_links = institutional_compatibility_links(authors, staff)
    reported_profile_codes = (
        _reported_profile_codes(authors) if staff & REPORTED_COMPATIBILITY_STAFF_CODES else None
    )
    for row_id, row in scores.iterrows():
        ids = row[AUTHOR_IDS]
        codes = set().union(*(profile_codes.get(a, set()) for a in ids))
        if index is not None:
            for author_id in ids:
                for publication_codes in index.author_publication_asjc_codes.get(
                    author_id, {}
                ).values():
                    codes.update(publication_codes)
        pairs = specific_compatibility_pairs(staff, codes)
        if reported_profile_codes is not None:
            reported_codes = codes.union(*(reported_profile_codes.get(a, set()) for a in ids))
            if index is not None:
                for author_id in ids:
                    for triplet_codes in index.author_publication_triplet_codes.get(
                        author_id, {}
                    ).values():
                        reported_codes.update(triplet_codes)
            pairs = sorted(set(pairs + reported_compatibility_pairs(staff, reported_codes)))
        scoped_pairs = [
            pair for pair in institutional_links if pair[1] in row[CLUSTER_SUBJECT_CODES]
        ]
        if not pairs and not scoped_pairs:
            continue
        scores.at[row_id, _COMPATIBILITY_LAYER] = (
            "institutional_compatibility" if scoped_pairs else "specific_compatibility"
        )
        scores.at[row_id, _COMPATIBILITY_PAIRS] = sorted(set(pairs + scoped_pairs))
        if row[GENDER_COMPATIBLE]:
            compatible.append(row_id)
        else:
            scores.at[row_id, _FALLBACK_REJECTION] = "gender_conflict"
    if not compatible:
        return None, ""

    staff_names = people.get(RESEARCHER_NAME, pd.Series(dtype=str)).dropna().astype(str).unique()
    name_ids = matching_first_names(staff_names[0], profiles) if len(staff_names) == 1 else set()
    affiliations = current_affiliation_ids_by_author(
        authors, index=getattr(context, "current_affiliations", None)
    )
    accepted = []
    for row_id in compatible:
        row = scores.loc[row_id]
        ids = set(row[AUTHOR_IDS])
        target = set(row[UNIVERSITY_AFFILIATION_IDS])
        current_ids = {a for a in ids if target & affiliations.get(a, set())}
        same_id = current_ids & name_ids
        if not current_ids:
            reason = "no_current_target_affiliation"
        elif not ids & name_ids:
            reason = "no_matching_first_given_name"
        elif not same_id:
            reason = "name_and_affiliation_on_different_ids"
        elif not any(has_own_target_publication(index, a, target) for a in same_id):
            reason = "no_target_publication_at_own_position"
        else:
            scores.at[row_id, _FALLBACK_EVIDENCE_PASSED] = True
            accepted.append(row_id)
            continue
        scores.at[row_id, _FALLBACK_REJECTION] = reason
    if len(accepted) == 1:
        return scores.loc[accepted[0]], ""
    if accepted:
        scores.loc[accepted, _FALLBACK_REJECTION] = "multiple_eligible_fallback_clusters"
        return None, "multiple clusters passed specific ASJC fallback checks"
    return None, "no cluster with specific ASJC compatibility passed identity checks"


def _reported_profile_codes(authors: pd.DataFrame) -> dict[str, set[int]]:
    """Collect raw profile evidence for the fallback links that allow it.

    :param authors: Candidate rows, including repeated profile metadata.
    :return: Explicit dictionary and triplet codes keyed by active author ID.
    """
    result: dict[str, set[int]] = defaultdict(set)
    if SUBJECT_AREAS in authors:
        for author_id, subjects in authors[[AUTHOR_SCOPUS_ID_COLUMN, SUBJECT_AREAS]].itertuples(
            index=False, name=None
        ):
            result[str(author_id)].update(
                area.code for area in parse_subject_areas(subjects) if area.code is not None
            )
            result[str(author_id)].update(parse_subject_area_triplet_codes(subjects))
    return result


def _matched_publications(
    index: PublicationEvidenceIndex | None,
    member_ids: list[str],
    specific: set[int],
    parents: set[int],
) -> tuple[int, int, set[int]]:
    """Count distinct matched publications across both stored code formats.

    :param index: Shared publication evidence, if available.
    :param member_ids: Active author IDs assigned to the cluster.
    :param specific: Exact staff ASJC child codes.
    :param parents: Staff ASJC parent codes.
    :return: Specific hit count, broad hit count, and observed publication parent codes.
    """
    if index is None:
        return 0, 0, set()
    exact_hits: set[str] = set()
    broad_hits: set[str] = set()
    observed_parents: set[int] = set()
    for by_author in (
        index.author_publication_asjc_codes,
        index.author_publication_triplet_codes,
    ):
        for author_id in member_ids:
            for eid, codes in by_author.get(author_id, {}).items():
                if not specific.isdisjoint(codes):
                    exact_hits.add(eid)
                publication_parents = level_two_asjc_codes(codes)
                if not parents.isdisjoint(publication_parents):
                    broad_hits.add(eid)
                observed_parents.update(publication_parents)
    return len(exact_hits), len(broad_hits), observed_parents


def _picker_profile_codes(raw: object, supplemental: frozenset[int]) -> frozenset[int]:
    """Supply export codes only when the matching metadata is structurally empty.

    :param raw: Original candidate subject metadata.
    :param supplemental: Unambiguous recognized codes for this active ID.
    :return: Additional codes, leaving nonempty or malformed values untouched.
    """
    if not supplemental:
        return frozenset()
    if raw is None or raw is pd.NA or (isinstance(raw, str) and not raw.strip()):
        return supplemental
    decoded = parse_embedded_json(raw)
    if isinstance(decoded, (dict, list, tuple)) and not decoded:
        return supplemental
    return frozenset()


def build_final_selection_scores(
    authors: pd.DataFrame,
    clusters: pd.DataFrame,
    inferred_codes: list[int],
    *,
    researcher_gender: GenderEvidence | None = None,
    context: Any = None,
) -> pd.DataFrame:
    """Summarize cluster-level evidence against inferred ASJC codes.

    :param authors: Prepared author candidates for one researcher.
    :param clusters: Cluster membership rows.
    :param inferred_codes: Inferred ASJC codes for the researcher.
    :param researcher_gender: Optional precomputed researcher gender evidence.
    :param context: Optional publication evidence context.
    :return: One evidence-score row per candidate cluster.
    """
    inferred_specific_code_set = {
        code
        for code in inferred_codes
        if level_two_asjc_code(code) is not None and not is_level_two_asjc_code(code)
    }
    inferred_parent_code_set = extract_inferred_parent_asjc_codes(authors=authors)
    if not inferred_parent_code_set:
        inferred_parent_code_set = level_two_asjc_codes(codes=inferred_codes)
    has_staff_asjc = bool(inferred_codes or inferred_parent_code_set)
    publication_index: PublicationEvidenceIndex | None = getattr(context, "publication_index", None)
    picker_profile_asjc: dict[str, frozenset[int]] = getattr(context, "picker_profile_asjc", {})
    researcher_gender = researcher_gender or infer_researcher_gender(authors=authors)
    university_name = extract_researcher_university_name(authors=authors)
    university_affiliation_ids = scopus_affiliation_ids_for_university(university_name)
    researcher_given_name_tokens = extract_researcher_given_name_tokens(authors=authors)
    authors = authors.copy()
    if CANONICAL_GIVEN_NAME not in authors.columns:
        authors[CANONICAL_GIVEN_NAME] = ""
    if SUBJECT_AREAS not in authors.columns:
        authors[SUBJECT_AREAS] = None
    author_subjects = (
        authors[
            [AUTHOR_SCOPUS_ID_COLUMN, SUBJECT_AREAS, SUBJECT_AREAS_PARSED, CANONICAL_GIVEN_NAME]
        ]
        .assign(
            **{AUTHOR_SCOPUS_ID_COLUMN: lambda frame: frame[AUTHOR_SCOPUS_ID_COLUMN].astype(str)}
        )
        .drop_duplicates(subset=[AUTHOR_SCOPUS_ID_COLUMN])
    )
    given_names_by_author = _picker_given_names(authors)
    author_current_affiliations = current_affiliation_ids_by_author(
        authors, index=getattr(context, "current_affiliations", None)
    )

    rows: list[dict[str, object]] = []
    for cluster_id, members in clusters.groupby(CLUSTER_ID, sort=True):
        member_ids = members[AUTHOR_SCOPUS_ID_COLUMN].astype(str).tolist()
        exact_hits, broad_hits, article_parent_subject_codes = _matched_publications(
            publication_index, member_ids, inferred_specific_code_set, inferred_parent_code_set
        )
        cluster_current_affiliation_ids = sorted(
            {
                affiliation_id
                for member_id in member_ids
                for affiliation_id in author_current_affiliations.get(member_id, set())
            }
        )
        current_affiliation_overlap_ids = sorted(
            set(cluster_current_affiliation_ids) & set(university_affiliation_ids)
        )
        matched_subjects = author_subjects[
            author_subjects[AUTHOR_SCOPUS_ID_COLUMN].isin(member_ids)
        ]
        cluster_gender = combine_gender_evidence(
            infer_gender_from_given_name(given_name)
            for given_name in matched_subjects[CANONICAL_GIVEN_NAME].tolist()
        )
        cluster_given_name_tokens = sorted(
            {
                token
                for member_id in member_ids
                for token in given_names_by_author.get(member_id, set())
            }
        )
        researcher_given_name_overlap_tokens = sorted(
            set(researcher_given_name_tokens) & set(cluster_given_name_tokens)
        )
        researcher_given_name_coverage = (
            len(researcher_given_name_overlap_tokens) / len(researcher_given_name_tokens)
            if researcher_given_name_tokens
            else 0.0
        )
        profile_subject_codes: set[int] = set()
        for author_id, raw, areas in matched_subjects[
            [AUTHOR_SCOPUS_ID_COLUMN, SUBJECT_AREAS, SUBJECT_AREAS_PARSED]
        ].itertuples(index=False, name=None):
            profile_subject_codes.update(
                int(area.code) for area in areas if getattr(area, "code", None) not in {None, 0}
            )
            profile_subject_codes.update(parse_subject_area_triplet_codes(raw))
            if not areas and author_id in picker_profile_asjc:
                profile_subject_codes.update(
                    _picker_profile_codes(raw, picker_profile_asjc[author_id])
                )
        profile_parent_subject_codes = level_two_asjc_codes(codes=profile_subject_codes)
        combined_parent_subject_codes = article_parent_subject_codes | profile_parent_subject_codes

        article_overlap_codes = sorted(inferred_parent_code_set & article_parent_subject_codes)
        profile_overlap_codes = sorted(inferred_parent_code_set & profile_parent_subject_codes)
        article_overlap_count = len(article_overlap_codes)
        profile_overlap_count = len(profile_overlap_codes)
        gender_compatible = not genders_conflict(researcher_gender, cluster_gender)
        if not gender_compatible:
            plausibility = "gender_conflict"
        elif has_staff_asjc and not (article_overlap_count or profile_overlap_count):
            plausibility = (
                "no_broad_asjc_overlap"
                if combined_parent_subject_codes
                else "scopus_asjc_unavailable"
            )
        else:
            plausibility = _ELIGIBLE
        article_coverage = (
            article_overlap_count / len(inferred_parent_code_set)
            if inferred_parent_code_set
            else 0.0
        )
        profile_coverage = (
            profile_overlap_count / len(inferred_parent_code_set)
            if inferred_parent_code_set
            else 0.0
        )
        inferred_code_overlap_codes = sorted(
            code
            for code in inferred_codes
            if asjc_code_matches_cluster(code, profile_subject_codes)
        )
        inferred_code_overlap_count = len(inferred_code_overlap_codes)
        inferred_code_coverage = (
            inferred_code_overlap_count / len(inferred_codes) if inferred_codes else 0.0
        )
        exact_specific_overlap_codes = sorted(inferred_specific_code_set & profile_subject_codes)
        exact_specific_overlap_count = len(exact_specific_overlap_codes)
        exact_specific_coverage = (
            exact_specific_overlap_count / len(inferred_specific_code_set)
            if inferred_specific_code_set
            else 0.0
        )
        rows.append(
            {
                CLUSTER_ID: int(cluster_id),
                DISAMBIGUATED_CLUSTER_ID: members[DISAMBIGUATED_CLUSTER_ID].iloc[0],
                CLUSTER_SIZE: int(members[CLUSTER_SIZE].iloc[0]),
                AUTHOR_IDS: member_ids,
                UNIVERSITY_NAME_COLUMN: university_name,
                UNIVERSITY_AFFILIATION_IDS: university_affiliation_ids,
                CLUSTER_CURRENT_AFFILIATION_IDS: cluster_current_affiliation_ids,
                CURRENT_AFFILIATION_OVERLAP_IDS: current_affiliation_overlap_ids,
                CURRENT_AFFILIATION_OVERLAP_COUNT: len(current_affiliation_overlap_ids),
                RESEARCHER_GIVEN_NAME_TOKENS: researcher_given_name_tokens,
                CLUSTER_GIVEN_NAME_TOKENS: cluster_given_name_tokens,
                RESEARCHER_GIVEN_NAME_OVERLAP_TOKENS: researcher_given_name_overlap_tokens,
                RESEARCHER_GIVEN_NAME_OVERLAP_COUNT: len(researcher_given_name_overlap_tokens),
                RESEARCHER_GIVEN_NAME_COVERAGE: round(researcher_given_name_coverage, 3),
                ARTICLE_PARENT_SUBJECT_CODES: sorted(article_parent_subject_codes),
                ARTICLE_PARENT_SUBJECT_OVERLAP_CODES: article_overlap_codes,
                ARTICLE_PARENT_SUBJECT_OVERLAP_COUNT: article_overlap_count,
                ARTICLE_PARENT_SUBJECT_COVERAGE: round(article_coverage, 3),
                PROFILE_PARENT_SUBJECT_CODES: sorted(profile_parent_subject_codes),
                PROFILE_PARENT_SUBJECT_OVERLAP_CODES: profile_overlap_codes,
                PROFILE_PARENT_SUBJECT_OVERLAP_COUNT: profile_overlap_count,
                PROFILE_PARENT_SUBJECT_COVERAGE: round(profile_coverage, 3),
                CLUSTER_SUBJECT_CODES: sorted(combined_parent_subject_codes),
                CLUSTER_SUBJECT_COUNT: len(combined_parent_subject_codes),
                CLUSTER_LEVEL_TWO_SUBJECT_CODES: sorted(combined_parent_subject_codes),
                EXACT_OVERLAP_CODES: inferred_code_overlap_codes,
                EXACT_OVERLAP_COUNT: inferred_code_overlap_count,
                EXACT_INFERRED_COVERAGE: round(inferred_code_coverage, 3),
                EXACT_SPECIFIC_OVERLAP_CODES: exact_specific_overlap_codes,
                EXACT_SPECIFIC_OVERLAP_COUNT: exact_specific_overlap_count,
                EXACT_SPECIFIC_COVERAGE: round(exact_specific_coverage, 3),
                INFERRED_CODE_OVERLAP_CODES: inferred_code_overlap_codes,
                INFERRED_CODE_OVERLAP_COUNT: inferred_code_overlap_count,
                INFERRED_CODE_COVERAGE: round(inferred_code_coverage, 3),
                OVERLAP_CODES: profile_overlap_codes,
                OVERLAP_COUNT: profile_overlap_count,
                INFERRED_COVERAGE: round(profile_coverage, 3),
                RESEARCHER_GENDER: researcher_gender.gender,
                RESEARCHER_GENDER_SOURCE: researcher_gender.source_name,
                CLUSTER_GENDER: cluster_gender.gender,
                CLUSTER_GENDER_SOURCE: cluster_gender.source_name,
                GENDER_COMPATIBLE: gender_compatible,
                SELECTION_PLAUSIBILITY: plausibility,
                _COMPATIBILITY_LAYER: (
                    "not_applicable"
                    if not has_staff_asjc
                    else "regular" if plausibility == _ELIGIBLE else "no_match"
                ),
                _COMPATIBILITY_PAIRS: [],
                _FALLBACK_EVIDENCE_PASSED: False,
                _FALLBACK_REJECTION: "",
                SPECIFIC_PUBLICATION_MATCH_COUNT: exact_hits,
                BROAD_PUBLICATION_MATCH_COUNT: broad_hits,
            }
        )
    return pd.DataFrame(rows)


def extract_researcher_given_name_tokens(*, authors: pd.DataFrame) -> list[str]:
    """Collect normalized, fully spelled tokens from researcher names.

    :param authors: Candidate rows carrying the researcher-name field.
    :return: Sorted distinct given-name tokens.
    """
    if RESEARCHER_NAME not in authors.columns:
        return []

    tokens: set[str] = set()
    names = authors[RESEARCHER_NAME].dropna().astype(str).unique()
    for name in names:
        _, given_name = split_name(name)
        if given_name:
            tokens.update(full_given_name_tokens(given_name))
    return sorted(tokens)


def full_given_name_tokens(value: str) -> set[str]:
    """Return normalized given-name tokens longer than initials.

    :param value: Given-name text.
    :return: Unique full given-name tokens.
    """
    unabbreviated = " ".join(part for part in re.split(r"[\s-]+", value) if "." not in part)
    return {token for token in given_tokens(normalize_person_name(unabbreviated)) if len(token) > 1}


def _picker_given_names(authors: pd.DataFrame) -> dict[str, set[str]]:
    """Reuse normalized names and corroborated alignment without changing pair evidence.

    :param authors: Prepared rows of one researcher batch.
    :return: Spelled-out given-name tokens keyed by active Scopus ID.
    """
    rows = authors.drop_duplicates(subset=[AUTHOR_SCOPUS_ID_COLUMN]).to_dict("records")
    tokens: dict[str, set[str]] = {}
    preferred = []
    for row in rows:
        author_id = str(row[AUTHOR_SCOPUS_ID_COLUMN])
        given = row.get(CANONICAL_GIVEN_NAME)
        raw_given = row.get(GIVEN_NAME)
        if not isinstance(raw_given, str) or not raw_given:
            name = row.get(NAME)
            _, raw_given = split_name(name) if isinstance(name, str) else (None, None)
        if isinstance(raw_given, str):
            without_annotations = strip_parenthesized_given_name_text(raw_given)
            if "." in without_annotations:
                given = without_annotations
        tokens[author_id] = full_given_name_tokens(given) if isinstance(given, str) else set()
        preferred_given = row.get(GIVEN_NAME_PREFERRED)
        if len(rows) > 1 and isinstance(preferred_given, str) and preferred_given:
            preferred.append(author_from_row(row))
    for left, right in combinations(preferred, 2):
        aligned = align_shifted_preferred_surname(left, right, preferred)
        if aligned is None:
            continue
        for author, given_name in zip((left, right), aligned.given_names, strict=True):
            if aligned.shifted_token not in given_name.split():
                tokens[author.author_id].discard(aligned.shifted_token)
    return tokens


def cluster_subject_codes_by_cluster(selection_scores: pd.DataFrame) -> list[list[int]]:
    """Return sorted subject-code lists for each scored cluster.

    :param selection_scores: Final-selection score table.
    :return: One normalized subject-code list per row.
    """
    if CLUSTER_SUBJECT_CODES not in selection_scores.columns:
        return []
    return [
        sorted(int(code) for code in cluster_codes if code not in {None, 0})
        for cluster_codes in selection_scores[CLUSTER_SUBJECT_CODES].tolist()
    ]


def asjc_code_matches_cluster(inferred_code: int, cluster_codes: set[int]) -> bool:
    """Return whether a cluster covers one inferred ASJC code hierarchically.

    :param inferred_code: Inferred child or parent ASJC code.
    :param cluster_codes: Codes represented by a candidate cluster.
    :return: Whether the cluster covers the inferred code.
    """
    inferred_parent = level_two_asjc_code(inferred_code)
    if inferred_parent is None:
        return inferred_code in cluster_codes
    if is_level_two_asjc_code(inferred_code):
        return any(
            level_two_asjc_code(cluster_code) == inferred_code for cluster_code in cluster_codes
        )
    for cluster_code in cluster_codes:
        if cluster_code == inferred_code:
            return True
        if cluster_code == inferred_parent:
            return True
    return False


def infer_researcher_gender(authors: pd.DataFrame) -> GenderEvidence:
    """Infer combined gender evidence from distinct researcher-name values.

    :param authors: Candidate rows carrying researcher-name metadata.
    :return: Combined gender evidence.
    """
    if RESEARCHER_NAME not in authors.columns:
        return combine_gender_evidence([])
    return combine_gender_evidence(
        infer_gender_from_full_name(name)
        for name in authors[RESEARCHER_NAME].dropna().astype(str).unique()
    )


def extract_researcher_university_name(authors: pd.DataFrame) -> str:
    """Return the first nonblank university name in a candidate batch.

    :param authors: Candidate author rows with researcher metadata.
    :return: University name or empty text.
    """
    if UNIVERSITY_NAME_COLUMN not in authors.columns:
        return ""
    values = authors[UNIVERSITY_NAME_COLUMN].dropna().astype(str).str.strip()
    values = values[values.ne("") & ~values.str.lower().isin({"nan", "none", "null"})]
    return values.iloc[0] if not values.empty else ""


def scopus_affiliation_ids_for_university(university_name: str) -> list[str]:
    """Look up normalized Scopus affiliation IDs for a university name.

    :param university_name: Researcher university label.
    :return: Sorted matching affiliation ID strings.
    """
    if not university_name:
        return []

    mapped_ids = SCOPUS_ID_MAPPING.get(university_name)
    if mapped_ids is None:
        normalized_university_name = university_name.casefold()
        mapped_ids = next(
            (
                ids
                for mapped_university_name, ids in SCOPUS_ID_MAPPING.items()
                if mapped_university_name.casefold() == normalized_university_name
            ),
            [],
        )

    normalized_ids = {
        normalized_id
        for affiliation_id in mapped_ids
        if (normalized_id := normalize_current_affiliation_id(affiliation_id))
    }
    return sorted(normalized_ids)


def current_affiliation_ids_by_author(
    authors: pd.DataFrame, *, index: CurrentAffiliationIndex | None = None
) -> dict[str, set[str]]:
    """Collect the picker's current affiliation evidence by active Scopus ID.

    :param authors: Candidate rows, optionally carrying legacy affiliation fields.
    :param index: Original current links and resolved parents, when available.
    :return: Unique direct or parent IDs per author with current evidence.
    """
    if index is not None:
        result: dict[str, set[str]] = {}
        for author_id in authors[AUTHOR_SCOPUS_ID_COLUMN].astype(str).unique():
            evidence = lookup_current_affiliations(index, author_id)
            if evidence is not None and (source_ids := evidence.direct | evidence.parents):
                result[author_id] = set(source_ids)
        return result

    if (
        AFFILIATION_IDS_CURRENT not in authors.columns
        and AFFILIATION_ID_CURRENT not in authors.columns
        and AFFILIATION_IDS_CURRENT_PARENT not in authors.columns
    ):
        return {}

    result = {}
    for row in authors.itertuples(index=False):
        author_id = str(getattr(row, AUTHOR_SCOPUS_ID_COLUMN))
        raw_values = parse_collection_field(getattr(row, AFFILIATION_IDS_CURRENT, None))
        if not raw_values:
            raw_values = parse_collection_field(getattr(row, AFFILIATION_ID_CURRENT, None))
        raw_values = [
            *raw_values,
            *parse_current_affiliation_id_values(
                getattr(row, AFFILIATION_IDS_CURRENT_PARENT, None)
            ),
        ]
        affiliation_ids = {
            normalized_id
            for value in raw_values
            if (normalized_id := normalize_current_affiliation_id(value))
        }
        if affiliation_ids:
            result.setdefault(author_id, set()).update(affiliation_ids)
    return result


def extract_inferred_asjc_codes(authors: pd.DataFrame) -> set[int]:
    """Parse inferred ASJC code values from enrichment columns.

    :param authors: Candidate rows carrying inferred-code fields.
    :return: Unique inferred ASJC codes.
    """
    if INFERRED_ASJC_CODES not in authors.columns:
        return set()
    codes: set[int] = set()
    for value in authors[INFERRED_ASJC_CODES].dropna().astype(str):
        for match in re.findall(r"\d+", value):
            codes.add(int(match))
    return codes


def extract_inferred_parent_asjc_codes(authors: pd.DataFrame) -> set[int]:
    """Prefer explicit parent codes, falling back to collapsed child codes.

    :param authors: Candidate rows with inferred ASJC fields.
    :return: Inferred level-two parent codes.
    """
    for column in (
        _INFERRED_ASJC_PARENT_CODES_COLUMN,
        _INFERRED_ASJC_PARENT_CODES_JSON_COLUMN,
    ):
        if column not in authors.columns:
            continue
        codes: set[int] = set()
        for value in authors[column].dropna().astype(str):
            for match in re.findall(r"\d+", value):
                parent = level_two_asjc_code(int(match))
                if parent is not None:
                    codes.add(parent)
        if codes:
            return codes
    return level_two_asjc_codes(codes=extract_inferred_asjc_codes(authors=authors))


def extract_scopus_asjc_codes(authors: pd.DataFrame) -> set[int]:
    """Collect ASJC codes from parsed Scopus author subject areas.

    :param authors: Prepared author rows.
    :return: Unique nonzero subject-area codes.
    """
    if SUBJECT_AREAS_PARSED not in authors.columns:
        return set()
    codes: set[int] = set()
    for areas in authors[SUBJECT_AREAS_PARSED].tolist():
        for area in areas:
            code = getattr(area, "code", None)
            if code is not None and code != 0:
                codes.add(int(code))
    return codes


def extract_inferred_asjc_labels(authors: pd.DataFrame) -> set[str]:
    """Collect inferred ASJC labels for reports and manual review.

    :param authors: Candidate rows carrying inferred-label fields.
    :return: Unique nonblank labels.
    """
    if INFERRED_ASJC_LABELS not in authors.columns:
        return set()
    labels: set[str] = set()
    for value in authors[INFERRED_ASJC_LABELS].dropna().astype(str):
        for label in re.split(r"[;|,]", value):
            cleaned = label.strip()
            if cleaned:
                labels.add(cleaned)
    return labels
