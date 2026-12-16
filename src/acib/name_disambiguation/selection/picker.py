# Copyright © 2026 TU Wien

"""Choose a final author cluster or request manual review."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd

from acib.constants import (
    AUTHOR_ID as AUTHOR_SCOPUS_ID_COLUMN,
    SUBJECT_AREAS,
)
from acib.name_disambiguation.constants import (
    ASJC_COMPATIBILITY_LAYER,
    ASJC_COMPATIBILITY_PAIRS,
    ASJC_FALLBACK_EVIDENCE_PASSED,
    ASJC_FALLBACK_REJECTION_REASON,
    AUTHOR_IDS,
    BROAD_PUBLICATION_MATCH_COUNT,
    CLUSTER_ID,
    CLUSTER_SUBJECT_CODES,
    CURRENT_AFFILIATION_OVERLAP_COUNT,
    DEFAULT_REQUIRE_STAFF_ASJC,
    DISAMBIGUATED_CLUSTER_ID,
    EXACT_SPECIFIC_OVERLAP_COUNT,
    GENDER_COMPATIBLE,
    INFERRED_CODE_OVERLAP_COUNT,
    PROFILE_PARENT_SUBJECT_OVERLAP_COUNT,
    PUBLICATION_END,
    PUBLICATION_START,
    RESEARCHER_GIVEN_NAME_OVERLAP_COUNT,
    SELECTION_ELIGIBLE,
    SELECTION_PLAUSIBILITY,
    SPECIFIC_PUBLICATION_MATCH_COUNT,
    TEMPORAL_HARD_SPAN_YEARS,
    UNIVERSITY_AFFILIATION_IDS,
)
from acib.name_disambiguation.models import FinalAuthorSelection
from acib.name_disambiguation.parsing import (
    author_from_row,
    parse_subject_area_triplet_codes,
    parse_subject_areas,
)
from acib.name_disambiguation.scoring.context import PublicationEvidenceIndex
from acib.name_disambiguation.selection.compatibility import (
    REPORTED_COMPATIBILITY_STAFF_CODES,
    has_own_target_publication,
    institutional_compatibility_links,
    matching_first_names,
    reported_compatibility_pairs,
    specific_compatibility_pairs,
)
from acib.name_disambiguation.selection.evidence import (
    build_final_selection_scores,
    cluster_subject_codes_by_cluster,
    current_affiliation_ids_by_author,
    extract_inferred_asjc_codes,
    extract_inferred_asjc_labels,
    extract_inferred_parent_asjc_codes,
    extract_scopus_asjc_codes,
    infer_researcher_gender,
)
from acib.name_matching.constants import RESEARCHER_NAME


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
        eligible = selection_scores[SELECTION_PLAUSIBILITY].eq(SELECTION_ELIGIBLE)
        selection_scores.loc[eligible, SELECTION_PLAUSIBILITY] = "staff_asjc_required"
    remaining = selection_scores.loc[
        selection_scores[SELECTION_PLAUSIBILITY].eq(SELECTION_ELIGIBLE)
    ]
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
            selection_scores.at[winner.name, ASJC_FALLBACK_REJECTION_REASON] = (
                "publication_span_over_70_years"
            )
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
        scores.at[row_id, ASJC_COMPATIBILITY_LAYER] = (
            "institutional_compatibility" if scoped_pairs else "specific_compatibility"
        )
        scores.at[row_id, ASJC_COMPATIBILITY_PAIRS] = sorted(set(pairs + scoped_pairs))
        if row[GENDER_COMPATIBLE]:
            compatible.append(row_id)
        else:
            scores.at[row_id, ASJC_FALLBACK_REJECTION_REASON] = "gender_conflict"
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
            scores.at[row_id, ASJC_FALLBACK_EVIDENCE_PASSED] = True
            accepted.append(row_id)
            continue
        scores.at[row_id, ASJC_FALLBACK_REJECTION_REASON] = reason
    if len(accepted) == 1:
        return scores.loc[accepted[0]], ""
    if accepted:
        scores.loc[accepted, ASJC_FALLBACK_REJECTION_REASON] = "multiple_eligible_fallback_clusters"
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
