# Copyright © 2026 TU Wien

"""Mobility summary functions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from acib.common.titles import (
    TITLE_OUTPUT_COLUMN,
    adjust_title_for_institution,
    classify_title_for_institution,
)
from acib.constants import (
    AFFILIATION_ID as AFFILIATION_ID_COLUMN,
    AFFILIATION_ID_PARENT as AFFILIATION_ID_PARENT_COLUMN,
    AFFILIATION_NAME as AFFILIATION_NAME_COLUMN,
    EID as EID_COLUMN,
    PERSON_TITLE as PERSON_TITLE_COLUMN,
    RESEARCHER_ID as RESEARCHER_ID_COLUMN_NAME,
    UNIVERSITY_NAME as UNIVERSITY_NAME_COLUMN,
)
from acib.mobility.constants import (
    ACADEMIC_AGE_YEARS,
    ADDRESS as ADDRESS_COLUMN,
    AFFILIATION_ADDRESS as AFFILIATION_ADDRESS_COLUMN,
    AFFILIATION_PREFERRED_NAME as AFFILIATION_PREFERRED_NAME_COLUMN,
    AFFILIATION_TYPE as AFFILIATION_TYPE_COLUMN,
    ARTICLE_AFFILIATION_ID as ARTICLE_AFFILIATION_ID_COLUMN,
    ARTICLE_COVER_DATE as ARTICLE_COVER_DATE_COLUMN,
    ARTICLE_E_ISSN as ARTICLE_E_ISSN_COLUMN,
    ARTICLE_FUND_ACRONYM as ARTICLE_FUND_ACRONYM_COLUMN,
    ARTICLE_FUND_SPONSOR as ARTICLE_FUND_SPONSOR_COLUMN,
    ARTICLE_ISSN as ARTICLE_ISSN_COLUMN,
    ARTICLE_SOURCE_ID as ARTICLE_SOURCE_ID_COLUMN,
    AUTHOR_AFFILIATION_TYPE as AUTHOR_AFFILIATION_TYPE_COLUMN,
    AUTHOR_PROFILE_AMBIGUITY_REASON as AUTHOR_PROFILE_AMBIGUITY_REASON_COLUMN,
    AUTHOR_PROFILE_AMBIGUOUS as AUTHOR_PROFILE_AMBIGUOUS_COLUMN,
    AUTHOR_PROFILE_ARTICLE_EIDS,
    CITY as CITY_COLUMN,
    COAFFILIATED_PROFESSOR_UNIVERSITIES as COAFFILIATED_PROFESSOR_UNIVERSITIES_COLUMN,
    COAFFILIATION_PUBLICATION_SHARE,
    COUNTRY as COUNTRY_COLUMN,
    DATE_FIRST,
    DATE_LAST,
    EARLY_AFFILIATION_FIRST_N_PUBLICATIONS,
    EARLY_AFFILIATION_METHOD,
    EARLY_WINDOW_END_YEAR,
    ESTIMATED_FIRST_AFFILIATION_COUNTS,
    ESTIMATED_FIRST_AFFILIATION_IDS,
    FIRST_AFFILIATION_PUBLICATION_COUNT_OBSERVED,
    FIRST_AFFILIATION_PUBLICATION_COUNT_REQUIRED,
    FIRST_AFFILIATION_YEAR_COUNT,
    FIRST_DATE,
    FIRST_INST_SET,
    FIRST_PUBLICATION_YEAR,
    FIRST_UNIVERSITY_AFFILIATION_OVERLAP_IDS,
    HAS_ANY_COAFFILIATION,
    INBREEDING_DETECTION_METHOD,
    INBREEDING_DETECTION_STATUS,
    INBREEDING_MANUAL_REVIEW_REQUIRED,
    IS_COAFFILIATED_PROFESSOR as IS_COAFFILIATED_PROFESSOR_COLUMN,
    IS_INBREEDING_PROXY,
    IS_MERGED_PROFESSOR_PROFILE as IS_MERGED_PROFESSOR_PROFILE_COLUMN,
    LAST_DATE,
    LAST_INST_SET,
    LAST_UNIVERSITY_AFFILIATION_OVERLAP_IDS,
    MERGED_PROFESSOR_ROWS as MERGED_PROFESSOR_ROWS_COLUMN,
    MIN_PUBLICATION_HISTORY_REQUIREMENT_MET,
    MIN_PUBLICATION_HISTORY_YEARS,
    MOBILITY_AUTHOR_PROFILE_ID as MOBILITY_AUTHOR_PROFILE_ID_COLUMN,
    MOBILITY_INSTITUTION_KEY as MOBILITY_INSTITUTION_KEY_COLUMN,
    MOBILITY_RESEARCHER_NAME,
    N_AFFILIATIONS,
    N_COAFFILIATED_PROFESSOR_UNIVERSITIES as N_COAFFILIATED_PROFESSOR_UNIVERSITIES_COLUMN,
    N_COAFFILIATION_PUBLICATIONS,
    N_COAFFILIATIONS,
    N_PARENT_INSTITUTIONS,
    N_PUBLICATIONS_IN_EARLY_WINDOW,
    N_ROWS,
    N_UNIQUE,
    PERSON_TITLE_RAW,
    PROFESSOR_NAMES as PROFESSOR_NAMES_COLUMN,
    PROFESSOR_SC_IDS as PROFESSOR_SC_IDS_COLUMN,
    PROFESSOR_TITLE_CLASSES as PROFESSOR_TITLE_CLASSES_COLUMN,
    PROFESSOR_TITLES as PROFESSOR_TITLES_COLUMN,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREA_PUBLICATION_COUNTS as PUBLICATION_ASJC_COUNTS_COLUMN,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS as PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS_COLUMN,
    PUBLICATION_HISTORY_YEARS,
    SHARED_INST_SET,
    TARGET_IN_EARLY_WINDOW,
    UNIVERSITY_AFFILIATION_IDS,
)
from acib.name_disambiguation.constants import (
    ARTICLE_AFFILIATION_CITY as ARTICLE_AFFILIATION_CITY_COLUMN,
    ARTICLE_AFFILIATION_COUNTRY as ARTICLE_AFFILIATION_COUNTRY_COLUMN,
    ARTICLE_FUND_NUMBER as ARTICLE_FUND_NO_COLUMN,
    AUTHOR_IDS as ARTICLE_AUTHOR_ID_COLUMN,
    SELECTED_AUTHOR_IDS as DISAMBIGUATED_AUTHOR_IDS_COLUMN,
    SELECTED_DISAMBIGUATED_CLUSTER_ID as DISAMBIGUATED_AUTHOR_ID_COLUMN,
    SELECTED_HISTORY as DISAMBIGUATED_AUTHOR_HISTORY_COLUMN,
)
from acib.name_matching.constants import (
    RESEARCHER_NAME as RESEARCHER_PROCESSED_NAME_COLUMN,
)

from .analysis import classification as _classification_module
from .analysis.classification import (
    _detect_inbreeding_proxy,
    academic_age_years,
    first_value,
)
from .analysis.early_affiliation import (
    first_publication_year,
    institution_sets,
)
from .analysis.spells import (
    detect_publication_mobility_spell,
)
from .article_summary import (
    article_general_asjc_subject_area_publication_counts,
    article_general_asjc_subject_areas,
    author_article_eids,
    coauthor_summary,
)


def _scopus_id_mapping_provider() -> dict[str, list[int]]:
    """Return the mapping supplied by the classification module."""
    return _classification_module._SCOPUS_ID_MAPPING_PROVIDER()


_SCOPUS_ID_MAPPING_PROVIDER: Callable[[], dict[str, list[int]]] = _scopus_id_mapping_provider


def build_author_summary_row(
    author_id: int,
    author_match: pd.DataFrame,
    raw_group: pd.DataFrame,
    prepared_group: pd.DataFrame,
    research_group: pd.DataFrame,
    prepared_research_group: pd.DataFrame,
    *,
    enable_university_affiliation_inbreeding_detection: bool = False,
    first_affiliation_publication_count: int = 3,
    early_affiliation_method: str = EARLY_AFFILIATION_FIRST_N_PUBLICATIONS,
    first_affiliation_year_count: int = 2,
    min_publication_history_years: int | None = None,
    inbreeding_detection_method: str = "existing",
    institution_publication_share_threshold: float = 0.10,
    min_qualifying_institutions: int = 2,
) -> dict[str, Any]:
    first_date, last_date, first_set, last_set, shared_set = institution_sets(group=prepared_group)
    research_first_date = prepared_research_group[ARTICLE_COVER_DATE_COLUMN].min()
    research_last_date = prepared_research_group[ARTICLE_COVER_DATE_COLUMN].max()
    inbreeding_detection = _detect_inbreeding_proxy(
        author_match=author_match,
        prepared_group=prepared_group,
        first_set=first_set,
        shared_set=shared_set,
        enable_university_affiliation_inbreeding_detection=(
            enable_university_affiliation_inbreeding_detection
        ),
        first_affiliation_publication_count=first_affiliation_publication_count,
        early_affiliation_method=early_affiliation_method,
        first_affiliation_year_count=first_affiliation_year_count,
        min_publication_history_years=min_publication_history_years,
        inbreeding_detection_method=inbreeding_detection_method,
        institution_publication_share_threshold=institution_publication_share_threshold,
        min_qualifying_institutions=min_qualifying_institutions,
        scopus_id_mapping=_SCOPUS_ID_MAPPING_PROVIDER(),
    )

    return_mobility = detect_publication_mobility_spell(
        prepared_group=prepared_group,
        home_inst_set=inbreeding_detection.university_affiliation_ids,
        long_stay_threshold_years=2,
    )
    research_coaffiliation = detect_publication_mobility_spell(
        prepared_group=prepared_research_group,
    )

    result_dict = {
        RESEARCHER_ID_COLUMN_NAME: first_value(
            frame=author_match, column=RESEARCHER_ID_COLUMN_NAME
        ),
        ARTICLE_AUTHOR_ID_COLUMN: author_id,
        DISAMBIGUATED_AUTHOR_ID_COLUMN: first_value(
            frame=author_match, column=DISAMBIGUATED_AUTHOR_ID_COLUMN
        )
        or author_id,
        DISAMBIGUATED_AUTHOR_IDS_COLUMN: first_value(
            frame=author_match, column=DISAMBIGUATED_AUTHOR_IDS_COLUMN
        ),
        DISAMBIGUATED_AUTHOR_HISTORY_COLUMN: first_value(
            frame=author_match, column=DISAMBIGUATED_AUTHOR_HISTORY_COLUMN
        ),
        MOBILITY_AUTHOR_PROFILE_ID_COLUMN: first_value(
            frame=author_match, column=MOBILITY_AUTHOR_PROFILE_ID_COLUMN
        ),
        AUTHOR_PROFILE_AMBIGUOUS_COLUMN: first_value(
            frame=author_match, column=AUTHOR_PROFILE_AMBIGUOUS_COLUMN
        ),
        AUTHOR_PROFILE_AMBIGUITY_REASON_COLUMN: first_value(
            frame=author_match, column=AUTHOR_PROFILE_AMBIGUITY_REASON_COLUMN
        ),
        PERSON_TITLE_RAW: first_value(frame=author_match, column=PERSON_TITLE_COLUMN),
        TITLE_OUTPUT_COLUMN: final_author_title(author_match),
        MOBILITY_RESEARCHER_NAME: first_value(
            frame=author_match, column=RESEARCHER_PROCESSED_NAME_COLUMN
        ),
        UNIVERSITY_NAME_COLUMN: first_value(frame=author_match, column=UNIVERSITY_NAME_COLUMN),
        PROFESSOR_SC_IDS_COLUMN: first_value(frame=author_match, column=PROFESSOR_SC_IDS_COLUMN),
        PROFESSOR_NAMES_COLUMN: first_value(frame=author_match, column=PROFESSOR_NAMES_COLUMN),
        PROFESSOR_TITLES_COLUMN: first_value(frame=author_match, column=PROFESSOR_TITLES_COLUMN),
        PROFESSOR_TITLE_CLASSES_COLUMN: first_value(
            frame=author_match,
            column=PROFESSOR_TITLE_CLASSES_COLUMN,
        ),
        IS_COAFFILIATED_PROFESSOR_COLUMN: first_value(
            frame=author_match,
            column=IS_COAFFILIATED_PROFESSOR_COLUMN,
        ),
        COAFFILIATED_PROFESSOR_UNIVERSITIES_COLUMN: first_value(
            frame=author_match,
            column=COAFFILIATED_PROFESSOR_UNIVERSITIES_COLUMN,
        ),
        N_COAFFILIATED_PROFESSOR_UNIVERSITIES_COLUMN: first_value(
            frame=author_match,
            column=N_COAFFILIATED_PROFESSOR_UNIVERSITIES_COLUMN,
        ),
        IS_MERGED_PROFESSOR_PROFILE_COLUMN: first_value(
            frame=author_match,
            column=IS_MERGED_PROFESSOR_PROFILE_COLUMN,
        ),
        MERGED_PROFESSOR_ROWS_COLUMN: first_value(
            frame=author_match,
            column=MERGED_PROFESSOR_ROWS_COLUMN,
        ),
        FIRST_DATE: first_date,
        LAST_DATE: last_date,
        ACADEMIC_AGE_YEARS: academic_age_years(
            first_date=research_first_date,
            last_date=research_last_date,
        ),
        FIRST_INST_SET: sorted(first_set),
        LAST_INST_SET: sorted(last_set),
        SHARED_INST_SET: sorted(shared_set),
        IS_INBREEDING_PROXY: inbreeding_detection.is_inbreeding_proxy,
        INBREEDING_DETECTION_METHOD: inbreeding_detection.method,
        INBREEDING_DETECTION_STATUS: inbreeding_detection.status,
        INBREEDING_MANUAL_REVIEW_REQUIRED: inbreeding_detection.manual_review_required,
        UNIVERSITY_AFFILIATION_IDS: inbreeding_detection.university_affiliation_ids,
        LAST_UNIVERSITY_AFFILIATION_OVERLAP_IDS: (
            inbreeding_detection.last_university_affiliation_overlap_ids
        ),
        ESTIMATED_FIRST_AFFILIATION_IDS: inbreeding_detection.estimated_first_affiliation_ids,
        ESTIMATED_FIRST_AFFILIATION_COUNTS: (
            inbreeding_detection.estimated_first_affiliation_counts
        ),
        FIRST_UNIVERSITY_AFFILIATION_OVERLAP_IDS: (
            inbreeding_detection.first_university_affiliation_overlap_ids
        ),
        FIRST_AFFILIATION_PUBLICATION_COUNT_REQUIRED: (
            inbreeding_detection.first_affiliation_publication_count_required
        ),
        FIRST_AFFILIATION_PUBLICATION_COUNT_OBSERVED: (
            inbreeding_detection.first_affiliation_publication_count_observed
        ),
        EARLY_AFFILIATION_METHOD: inbreeding_detection.early_affiliation_method,
        FIRST_AFFILIATION_YEAR_COUNT: inbreeding_detection.first_affiliation_year_count,
        FIRST_PUBLICATION_YEAR: first_publication_year(research_group),
        EARLY_WINDOW_END_YEAR: inbreeding_detection.early_window_end_year,
        N_PUBLICATIONS_IN_EARLY_WINDOW: inbreeding_detection.n_publications_in_early_window,
        PUBLICATION_HISTORY_YEARS: inbreeding_detection.publication_history_years,
        MIN_PUBLICATION_HISTORY_YEARS: inbreeding_detection.min_publication_history_years,
        MIN_PUBLICATION_HISTORY_REQUIREMENT_MET: (
            inbreeding_detection.min_publication_history_requirement_met
        ),
        TARGET_IN_EARLY_WINDOW: inbreeding_detection.target_in_early_window,
        AUTHOR_PROFILE_ARTICLE_EIDS: author_article_eids(raw_group),
        N_UNIQUE: unique_publication_count(frame=research_group),
        **coauthor_summary(frame=research_group),
        PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS_COLUMN: article_general_asjc_subject_areas(
            frame=research_group
        ),
        PUBLICATION_ASJC_COUNTS_COLUMN: (
            article_general_asjc_subject_area_publication_counts(frame=research_group)
        ),
        N_ROWS: len(prepared_group),
        N_AFFILIATIONS: prepared_group[ARTICLE_AFFILIATION_ID_COLUMN].nunique(),
        N_PARENT_INSTITUTIONS: pd.Series(
            prepared_group[MOBILITY_INSTITUTION_KEY_COLUMN].dropna().unique()
        ).nunique(),
        ARTICLE_AFFILIATION_ID_COLUMN: unique_values(
            frame=raw_group, column=ARTICLE_AFFILIATION_ID_COLUMN
        ),
        ARTICLE_FUND_NO_COLUMN: unique_values(frame=raw_group, column=ARTICLE_FUND_NO_COLUMN),
        ARTICLE_FUND_SPONSOR_COLUMN: unique_values(
            frame=raw_group, column=ARTICLE_FUND_SPONSOR_COLUMN
        ),
        ARTICLE_FUND_ACRONYM_COLUMN: unique_values(
            frame=raw_group, column=ARTICLE_FUND_ACRONYM_COLUMN
        ),
        ARTICLE_AFFILIATION_CITY_COLUMN: unique_values(
            frame=raw_group, column=ARTICLE_AFFILIATION_CITY_COLUMN
        ),
        ARTICLE_AFFILIATION_COUNTRY_COLUMN: unique_values(
            frame=raw_group, column=ARTICLE_AFFILIATION_COUNTRY_COLUMN
        ),
        ARTICLE_SOURCE_ID_COLUMN: unique_values(frame=raw_group, column=ARTICLE_SOURCE_ID_COLUMN),
        ARTICLE_ISSN_COLUMN: unique_values(frame=raw_group, column=ARTICLE_ISSN_COLUMN),
        ARTICLE_E_ISSN_COLUMN: unique_values(frame=raw_group, column=ARTICLE_E_ISSN_COLUMN),
    }
    result_dict.update(return_mobility)
    result_dict.update(
        {
            key: research_coaffiliation[key]
            for key in (
                HAS_ANY_COAFFILIATION,
                N_COAFFILIATION_PUBLICATIONS,
                N_COAFFILIATIONS,
                COAFFILIATION_PUBLICATION_SHARE,
            )
        }
    )
    return result_dict


def build_author_affiliation_rows(
    author_id: int,
    author_match: pd.DataFrame,
    prepared_group: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows = []
    for affiliation_id, affiliation_group in sorted_affiliation_groups(group=prepared_group):
        affiliation = affiliation_group.iloc[0]
        rows.append(
            {
                RESEARCHER_ID_COLUMN_NAME: first_value(
                    frame=author_match, column=RESEARCHER_ID_COLUMN_NAME
                ),
                ARTICLE_AUTHOR_ID_COLUMN: author_id,
                MOBILITY_RESEARCHER_NAME: first_value(
                    frame=author_match, column=RESEARCHER_PROCESSED_NAME_COLUMN
                ),
                AFFILIATION_ID_COLUMN: affiliation_id,
                AFFILIATION_ID_PARENT_COLUMN: affiliation.get(AFFILIATION_ID_PARENT_COLUMN),
                AFFILIATION_NAME_COLUMN: affiliation.get(AFFILIATION_PREFERRED_NAME_COLUMN),
                AUTHOR_AFFILIATION_TYPE_COLUMN: affiliation.get(AFFILIATION_TYPE_COLUMN),
                ADDRESS_COLUMN: affiliation.get(AFFILIATION_ADDRESS_COLUMN),
                CITY_COLUMN: affiliation.get(CITY_COLUMN),
                COUNTRY_COLUMN: affiliation.get(COUNTRY_COLUMN),
                DATE_FIRST: affiliation_group[ARTICLE_COVER_DATE_COLUMN].min(),
                DATE_LAST: affiliation_group[ARTICLE_COVER_DATE_COLUMN].max(),
                N_ROWS: len(affiliation_group),
            }
        )
    return rows


def sorted_affiliation_groups(group: pd.DataFrame) -> list[tuple[int, pd.DataFrame]]:
    """Group affiliation rows and order groups by latest observed date.

    :param group: Prepared publication-affiliation rows.
    :return: Affiliation IDs and corresponding row groups, newest first.
    """
    grouped = group.groupby(ARTICLE_AFFILIATION_ID_COLUMN, sort=False)
    ordered_ids = grouped[ARTICLE_COVER_DATE_COLUMN].max().sort_values(ascending=False).index
    return [
        (int(affiliation_id), grouped.get_group(affiliation_id)) for affiliation_id in ordered_ids
    ]


def unique_values(frame: pd.DataFrame, column: str) -> list[Any]:
    """Return distinct nonmissing values from an available column.

    :param frame: Source records.
    :param column: Column to read.
    :return: Distinct values in source order, or an empty list if absent.
    """
    if column not in frame.columns:
        return []
    return frame[column].dropna().drop_duplicates().tolist()


def unique_publication_count(frame: pd.DataFrame) -> int:
    """Count distinct publication identifiers in a frame.

    :param frame: Publication records.
    :return: Number of distinct nonmissing publications.
    """
    if EID_COLUMN not in frame.columns:
        return 0
    return int(frame[EID_COLUMN].dropna().nunique())


def final_author_title(author_match: pd.DataFrame) -> str:
    """Resolve the final output title using available university metadata.

    :param author_match: Matching profile records.
    :return: Institution-adjusted title classification.
    """
    universities = first_value(
        frame=author_match, column=COAFFILIATED_PROFESSOR_UNIVERSITIES_COLUMN
    )
    if universities is None:
        universities = first_value(frame=author_match, column=UNIVERSITY_NAME_COLUMN)
    title = first_value(frame=author_match, column=TITLE_OUTPUT_COLUMN)
    if title is not None and str(title).strip():
        return adjust_title_for_institution(str(title).strip(), universities=universities)
    return classify_title_for_institution(
        first_value(frame=author_match, column=PERSON_TITLE_COLUMN),
        universities=universities,
    )
