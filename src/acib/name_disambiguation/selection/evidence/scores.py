# Copyright © 2026 TU Wien

"""Assemble cluster-level diagnostics for final author selection."""

from __future__ import annotations

from typing import Any

import pandas as pd

from acib.constants import (
    AUTHOR_ID as AUTHOR_SCOPUS_ID_COLUMN,
    SUBJECT_AREAS,
    UNIVERSITY_NAME as UNIVERSITY_NAME_COLUMN,
)
from acib.name_disambiguation.asjc import (
    is_level_two_asjc_code,
    level_two_asjc_code,
    level_two_asjc_codes,
)
from acib.name_disambiguation.constants import (
    ARTICLE_PARENT_SUBJECT_CODES,
    ARTICLE_PARENT_SUBJECT_COVERAGE,
    ARTICLE_PARENT_SUBJECT_OVERLAP_CODES,
    ARTICLE_PARENT_SUBJECT_OVERLAP_COUNT,
    ASJC_COMPATIBILITY_LAYER,
    ASJC_COMPATIBILITY_PAIRS,
    ASJC_FALLBACK_EVIDENCE_PASSED,
    ASJC_FALLBACK_REJECTION_REASON,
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
    DISAMBIGUATED_CLUSTER_ID,
    EXACT_INFERRED_COVERAGE,
    EXACT_OVERLAP_CODES,
    EXACT_OVERLAP_COUNT,
    EXACT_SPECIFIC_COVERAGE,
    EXACT_SPECIFIC_OVERLAP_CODES,
    EXACT_SPECIFIC_OVERLAP_COUNT,
    GENDER_COMPATIBLE,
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
    RESEARCHER_GENDER,
    RESEARCHER_GENDER_SOURCE,
    RESEARCHER_GIVEN_NAME_COVERAGE,
    RESEARCHER_GIVEN_NAME_OVERLAP_COUNT,
    RESEARCHER_GIVEN_NAME_OVERLAP_TOKENS,
    RESEARCHER_GIVEN_NAME_TOKENS,
    SELECTION_ELIGIBLE,
    SELECTION_PLAUSIBILITY,
    SPECIFIC_PUBLICATION_MATCH_COUNT,
    SUBJECT_AREAS_PARSED,
    UNIVERSITY_AFFILIATION_IDS,
)
from acib.name_disambiguation.gender import (
    GenderEvidence,
    combine_gender_evidence,
    genders_conflict,
    infer_gender_from_given_name,
)
from acib.name_disambiguation.parsing import parse_subject_area_triplet_codes
from acib.name_disambiguation.scoring.context import PublicationEvidenceIndex

from .affiliations import (
    current_affiliation_ids_by_author,
    extract_researcher_university_name,
    scopus_affiliation_ids_for_university,
)
from .names import (
    _picker_given_names,
    extract_researcher_given_name_tokens,
    infer_researcher_gender,
)
from .subjects import (
    _matched_publications,
    _picker_profile_codes,
    asjc_code_matches_cluster,
    extract_inferred_parent_asjc_codes,
)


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
            plausibility = SELECTION_ELIGIBLE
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
                ASJC_COMPATIBILITY_LAYER: (
                    "not_applicable"
                    if not has_staff_asjc
                    else "regular" if plausibility == SELECTION_ELIGIBLE else "no_match"
                ),
                ASJC_COMPATIBILITY_PAIRS: [],
                ASJC_FALLBACK_EVIDENCE_PASSED: False,
                ASJC_FALLBACK_REJECTION_REASON: "",
                SPECIFIC_PUBLICATION_MATCH_COUNT: exact_hits,
                BROAD_PUBLICATION_MATCH_COUNT: broad_hits,
            }
        )
    return pd.DataFrame(rows)
