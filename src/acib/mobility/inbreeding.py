# Copyright © 2026 TU Wien

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pandas as pd
import structlog

from acib.common.titles import (  # noqa: F401
    TITLE_OUTPUT_COLUMN,
    adjust_title_for_institution,
    classify_title_for_institution,
)
from acib.constants import (  # noqa: F401
    AFFILIATION_ID as AFFILIATION_ID_COLUMN,
    AFFILIATION_ID_PARENT as AFFILIATION_ID_PARENT_COLUMN,
    AFFILIATION_NAME as AFFILIATION_NAME_COLUMN,
    AUTHOR_ID as AUTHOR_SCOPUS_ID_COLUMN,
    EID as EID_COLUMN,
    PERSON_TITLE as PERSON_TITLE_COLUMN,
    RESEARCHER_ID as RESEARCHER_ID_COLUMN_NAME,
    UNIVERSITY_NAME as UNIVERSITY_NAME_COLUMN,
)
from acib.mobility.config import MobilityOutputs  # noqa: F401
from acib.mobility.constants import (  # noqa: F401
    ACADEMIC_AGE_YEARS,
    ADDRESS as ADDRESS_COLUMN,
    AFFILIATION_ADDRESS as AFFILIATION_ADDRESS_COLUMN,
    AFFILIATION_PREFERRED_NAME as AFFILIATION_PREFERRED_NAME_COLUMN,
    AFFILIATION_TYPE as AFFILIATION_TYPE_COLUMN,
    ARTICLE_AFFILIATION_ID as ARTICLE_AFFILIATION_ID_COLUMN,
    ARTICLE_COVER_DATE as ARTICLE_COVER_DATE_COLUMN,
    ARTICLE_DOI,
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
    EARLY_AFFILIATION_METHODS,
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
    HAS_PUBLICATION_MOBILITY,
    INBREEDING_DETECTION_METHOD,
    INBREEDING_DETECTION_STATUS,
    INBREEDING_MANUAL_REVIEW_REQUIRED,
    IS_COAFFILIATED_PROFESSOR as IS_COAFFILIATED_PROFESSOR_COLUMN,
    IS_INBREEDING_PROXY,
    IS_MERGED_PROFESSOR_PROFILE as IS_MERGED_PROFESSOR_PROFILE_COLUMN,
    LAST_DATE,
    LAST_INST_SET,
    LAST_UNIVERSITY_AFFILIATION_OVERLAP_IDS,
    LONG_PUBLICATION_MOBILITY,
    MAX_AWAY_SPELL_YEARS,
    MEAN_COAUTHORS_PER_PUBLICATION,
    MERGED_PROFESSOR_ROWS as MERGED_PROFESSOR_ROWS_COLUMN,
    MIN_PUBLICATION_HISTORY_REQUIREMENT_MET,
    MIN_PUBLICATION_HISTORY_YEARS,
    MOBILITY_AUTHOR_PROFILE_ID as MOBILITY_AUTHOR_PROFILE_ID_COLUMN,
    MOBILITY_INSTITUTION_KEY as MOBILITY_INSTITUTION_KEY_COLUMN,
    MOBILITY_RESEARCHER_NAME,
    N_AFFILIATIONS,
    N_AWAY_PUBLICATIONS,
    N_AWAY_YEARS,
    N_AWAY_YEARS_ABROAD,
    N_AWAY_YEARS_ABROAD_PERIOD,
    N_AWAY_YEARS_DOMESTIC,
    N_AWAY_YEARS_DOMESTIC_PERIOD,
    N_COAFFILIATED_PROFESSOR_UNIVERSITIES as N_COAFFILIATED_PROFESSOR_UNIVERSITIES_COLUMN,
    N_COAFFILIATION_PUBLICATIONS,
    N_COAFFILIATIONS,
    N_PARENT_INSTITUTIONS,
    N_PUBLICATIONS_IN_EARLY_WINDOW,
    N_ROWS,
    N_UNIQUE,
    N_UNIQUE_AFFILIATIONS,
    PERSON_TITLE_RAW,
    PROFESSOR_NAMES as PROFESSOR_NAMES_COLUMN,
    PROFESSOR_SC_IDS as PROFESSOR_SC_IDS_COLUMN,
    PROFESSOR_TITLE_CLASSES as PROFESSOR_TITLE_CLASSES_COLUMN,
    PROFESSOR_TITLES as PROFESSOR_TITLES_COLUMN,
    PUBLICATION_AUTHOR_COUNT as PUBLICATION_AUTHOR_COUNT_COLUMN,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREA_PUBLICATION_COUNTS as PUBLICATION_ASJC_COUNTS_COLUMN,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS as PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS_COLUMN,
    PUBLICATION_HISTORY_YEARS,
    SHARED_INST_SET,
    SHORT_PUBLICATION_MOBILITY,
    TARGET_IN_EARLY_WINDOW,
    TOTAL_COAUTHORS_ACROSS_PUBLICATIONS,
    UNIQUE_AFFILIATIONS,
    UNIVERSITY_AFFILIATION_IDS,
    UNMAPPED_AFFILIATION_ID,
)
from acib.mobility.input import (  # noqa: F401
    add_mobility_author_profile_ids,
    parse_literal,
    process_input_data,
)
from acib.name_disambiguation.constants import (  # noqa: F401
    ARTICLE_AFFILIATION_CITY as ARTICLE_AFFILIATION_CITY_COLUMN,
    ARTICLE_AFFILIATION_COUNTRY as ARTICLE_AFFILIATION_COUNTRY_COLUMN,
    ARTICLE_FUND_NUMBER as ARTICLE_FUND_NO_COLUMN,
    ARTICLE_PUBLICATION_NAME,
    AUTHOR_IDS as ARTICLE_AUTHOR_ID_COLUMN,
    SELECTED_AUTHOR_IDS as DISAMBIGUATED_AUTHOR_IDS_COLUMN,
    SELECTED_DISAMBIGUATED_CLUSTER_ID as DISAMBIGUATED_AUTHOR_ID_COLUMN,
    SELECTED_HISTORY as DISAMBIGUATED_AUTHOR_HISTORY_COLUMN,
)
from acib.name_matching.constants import (  # noqa: F401
    RESEARCHER_NAME as RESEARCHER_PROCESSED_NAME_COLUMN,
    SCOPUS_ID_MAPPING,
)

from .analysis import classification as _classification_module
from .analysis.classification import (  # noqa: F401
    academic_age_years,
    first_value,
    normalized_bool,
    professor_university_names,
    scopus_affiliation_ids_for_universities,
    scopus_affiliation_ids_for_university,
)
from .analysis.early_affiliation import (  # noqa: F401
    affiliation_set_at_date,
    conservative_publication_event_keys,
    first_publication_affiliation_estimate,
    first_publication_year,
    first_year_affiliation_presence_estimate,
    institution_set_at_date,
    institution_sets,
    normalized_int_set,
    normalized_publication_doi,
    normalized_publication_text,
    parse_text_list,
    publication_event_frame,
    publication_rows_for_early_affiliation,
    validate_early_affiliation_parameters,
)
from .analysis.spells import (  # noqa: F401
    detect_publication_mobility_spell,
    has_non_austrian_country,
    normalized_country_set,
    publication_country_column,
    safe_ratio,
    union_sets,
)
from .article_summary import (  # noqa: F401
    _joined_unique_ids,
    article_general_asjc_subject_area_publication_counts,
    article_general_asjc_subject_areas,
    author_article_eids,
    author_article_export,
    coauthor_summary,
    unique_mobility_article_export,
)
from .models import InbreedingDetection, InbreedingResult
from .output import (  # noqa: F401
    write_inbreeding_outputs,
    write_unique_affiliation_chunks,
)
from .preparation import (  # noqa: F401
    build_affiliation_metadata,
    prepare_article_author_frame,
    prepare_author_publications,
    prepare_resolved_authors,
)
from .summary import (  # noqa: F401
    build_author_affiliation_rows,
    build_author_summary_row,
    final_author_title,
    sorted_affiliation_groups,
    unique_publication_count,
    unique_values,
)
from .worker import (  # noqa: F401
    analyze_author_chunk,
    analyze_author_chunk_worker,
    article_chunk_for_author_ids,
    initialize_inbreeding_worker,
    process_author_chunks_bounded,
    split_author_ids,
    validate_unique_researcher_summaries,
)

_logger = structlog.getLogger(__name__)

_WORKER_RESOLVED_AUTHORS: pd.DataFrame | None = None

_WORKER_AFFILIATION_METADATA: pd.DataFrame | None = None

_WORKER_MIN_PUBLICATION_HISTORY_YEARS: int | None = None


def analyze_academic_inbreeding(
    *,
    author_affiliations: pd.DataFrame,
    articles: pd.DataFrame,
    resolved_authors: pd.DataFrame,
    enable_university_affiliation_inbreeding_detection: bool = False,
    first_affiliation_publication_count: int = 3,
    early_affiliation_method: str = EARLY_AFFILIATION_FIRST_N_PUBLICATIONS,
    first_affiliation_year_count: int = 2,
    min_publication_history_years: int | None = None,
    inbreeding_detection_method: str = "existing",
    institution_publication_share_threshold: float = 0.10,
    min_qualifying_institutions: int = 2,
    max_workers: int = 3,
) -> InbreedingResult:
    """Prepare mobility evidence and classify resolved academic profiles.

    :param author_affiliations: Affiliation metadata table.
    :param articles: Article-author-affiliation evidence.
    :param resolved_authors: Final selected researcher-author profiles.
    :return: Affiliation history, profile summary, and author-article rows.
    """
    validate_early_affiliation_parameters(
        early_affiliation_method=early_affiliation_method,
        first_affiliation_publication_count=first_affiliation_publication_count,
        first_affiliation_year_count=first_affiliation_year_count,
        min_publication_history_years=min_publication_history_years,
    )
    if inbreeding_detection_method not in {"existing", "institution_publication_share"}:
        raise ValueError("Unsupported inbreeding_detection_method")
    if not 0 < institution_publication_share_threshold < 1 or min_qualifying_institutions < 1:
        raise ValueError("Invalid institution publication-share options")
    article_author_df, normalized_affiliations = process_input_data(
        author_affiliations=author_affiliations,
        articles=articles,
        resolved_authors=resolved_authors,
        max_workers=max_workers,
    )
    affiliation_history, author_summary = analyze_authors(
        article_author_df=article_author_df,
        resolved_authors=resolved_authors,
        affiliations=normalized_affiliations,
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
        max_workers=max_workers,
    )
    return InbreedingResult(
        author_affiliations=affiliation_history,
        author_summary=author_summary,
        author_articles=unique_mobility_article_export(
            article_author_df,
            author_summary,
        ),
    )


def analyze_authors(
    *,
    article_author_df: pd.DataFrame,
    resolved_authors: pd.DataFrame,
    affiliations: pd.DataFrame,
    enable_university_affiliation_inbreeding_detection: bool = False,
    first_affiliation_publication_count: int = 3,
    early_affiliation_method: str = EARLY_AFFILIATION_FIRST_N_PUBLICATIONS,
    first_affiliation_year_count: int = 2,
    min_publication_history_years: int | None = None,
    inbreeding_detection_method: str = "existing",
    institution_publication_share_threshold: float = 0.10,
    min_qualifying_institutions: int = 2,
    max_workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build affiliation histories and inbreeding proxy rows.

    :param article_author_df: Prepared publication-author-affiliation rows.
    :param resolved_authors: Resolved author profile records.
    :param affiliations: Normalized affiliation metadata.
    :param enable_university_affiliation_inbreeding_detection: Enable the stricter rule.
    :param first_affiliation_publication_count: Early publications to consider.
    :param early_affiliation_method: Method for estimating early affiliations.
    :param first_affiliation_year_count: Years in the early-affiliation window.
    :param min_publication_history_years: Optional minimum history required.
    :param max_workers: Maximum analysis worker processes.
    :return: Affiliation-history and author-summary frames.
    :raises ValueError: If options are invalid or researcher summaries are duplicated.
    """
    validate_early_affiliation_parameters(
        early_affiliation_method=early_affiliation_method,
        first_affiliation_publication_count=first_affiliation_publication_count,
        first_affiliation_year_count=first_affiliation_year_count,
        min_publication_history_years=min_publication_history_years,
    )
    affiliation_metadata = build_affiliation_metadata(affiliations=affiliations)
    resolved_authors = prepare_resolved_authors(resolved_authors=resolved_authors)
    article_author_df = prepare_article_author_frame(article_author_df=article_author_df)
    max_workers = max(1, int(max_workers))
    author_ids = sorted(article_author_df[ARTICLE_AUTHOR_ID_COLUMN].dropna().unique().tolist())
    _logger.info(
        "Analyzing academic inbreeding authors",
        author_count=len(author_ids),
        article_author_rows=len(article_author_df),
        max_workers=max_workers,
    )

    if max_workers == 1 or len(author_ids) <= 1:
        affiliation_rows, author_rows = analyze_author_chunk(
            article_author_chunk=article_author_df,
            resolved_authors=resolved_authors,
            affiliation_metadata=affiliation_metadata,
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
        )
        _logger.info(
            "Finished academic inbreeding author analysis",
            author_summary_rows=len(author_rows),
            affiliation_rows=len(affiliation_rows),
        )
        affiliation_history = pd.DataFrame(affiliation_rows)
        author_summary = pd.DataFrame(author_rows)
        validate_unique_researcher_summaries(author_summary)
        return affiliation_history, author_summary

    author_id_chunks = split_author_ids(author_ids=author_ids, max_workers=max_workers)
    _logger.info(
        "Processing academic inbreeding author chunks",
        chunk_count=len(author_id_chunks),
        max_workers=max_workers,
    )

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=initialize_inbreeding_worker,
        initargs=(
            resolved_authors,
            affiliation_metadata,
            enable_university_affiliation_inbreeding_detection,
            first_affiliation_publication_count,
            early_affiliation_method,
            first_affiliation_year_count,
            min_publication_history_years,
            inbreeding_detection_method,
            institution_publication_share_threshold,
            min_qualifying_institutions,
        ),
    ) as executor:
        chunk_results = process_author_chunks_bounded(
            executor=executor,
            article_author_df=article_author_df,
            author_id_chunks=author_id_chunks,
            max_workers=max_workers,
        )

    affiliation_rows = [
        row for chunk_affiliations, _ in chunk_results for row in chunk_affiliations
    ]
    author_rows = [row for _, chunk_authors in chunk_results for row in chunk_authors]
    _logger.info(
        "Finished academic inbreeding author analysis",
        author_summary_rows=len(author_rows),
        affiliation_rows=len(affiliation_rows),
    )
    affiliation_history = pd.DataFrame(affiliation_rows)
    author_summary = pd.DataFrame(author_rows)
    validate_unique_researcher_summaries(author_summary)
    return affiliation_history, author_summary


def detect_inbreeding_proxy(
    *,
    author_match: pd.DataFrame,
    prepared_group: pd.DataFrame,
    first_set: set[Any],
    shared_set: set[Any],
    enable_university_affiliation_inbreeding_detection: bool,
    first_affiliation_publication_count: int,
    early_affiliation_method: str,
    first_affiliation_year_count: int,
    min_publication_history_years: int | None,
    inbreeding_detection_method: str = "existing",
    institution_publication_share_threshold: float = 0.10,
    min_qualifying_institutions: int = 2,
) -> InbreedingDetection:
    """Classify an author using the facade's current university mapping."""
    return _classification_module._detect_inbreeding_proxy(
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
        scopus_id_mapping=SCOPUS_ID_MAPPING,
    )


def _scopus_id_mapping_provider() -> dict[str, list[int]]:
    """Return the facade's current Scopus affiliation mapping."""
    return SCOPUS_ID_MAPPING


_classification_module._SCOPUS_ID_MAPPING_PROVIDER = _scopus_id_mapping_provider
