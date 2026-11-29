# Copyright © 2026 TU Wien

"""Mobility classification functions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from acib.constants import (
    EID as EID_COLUMN,
    UNIVERSITY_NAME as UNIVERSITY_NAME_COLUMN,
)
from acib.mobility.constants import (
    AUTHOR_PROFILE_AMBIGUOUS as AUTHOR_PROFILE_AMBIGUOUS_COLUMN,
    COAFFILIATED_PROFESSOR_UNIVERSITIES as COAFFILIATED_PROFESSOR_UNIVERSITIES_COLUMN,
    EARLY_AFFILIATION_FIRST_N_PUBLICATIONS,
    MOBILITY_INSTITUTION_KEY as MOBILITY_INSTITUTION_KEY_COLUMN,
)
from acib.name_matching.constants import (
    SCOPUS_ID_MAPPING,
)

from .early_affiliation import (
    affiliation_set_at_date,
    first_publication_affiliation_estimate,
    first_publication_year,
    first_year_affiliation_presence_estimate,
    institution_sets,
    normalized_int_set,
    parse_text_list,
)
from .models import (
    InbreedingDetection,
)


def _scopus_id_mapping_provider() -> dict[str, list[int]]:
    """Return the current Scopus affiliation mapping."""
    return SCOPUS_ID_MAPPING


_SCOPUS_ID_MAPPING_PROVIDER: Callable[[], dict[str, list[int]]] = _scopus_id_mapping_provider

_MAX_PLAUSIBLE_PUBLICATION_HISTORY_YEARS = 70


def scopus_affiliation_ids_for_university(
    university_name: Any, mapping: dict[str, list[int]] | None = None
) -> list[int]:
    """Look up Scopus affiliation IDs for a university name.

    :param university_name: University name to match.
    :return: Sorted unique affiliation IDs, or an empty list if unmatched.
    """
    if university_name is None:
        return []

    name = str(university_name).strip()
    if not name or name.lower() in {"nan", "none", "null"}:
        return []

    id_mapping = SCOPUS_ID_MAPPING if mapping is None else mapping
    mapped_ids = id_mapping.get(name)
    if mapped_ids is None:
        normalized_name = name.casefold()
        mapped_ids = next(
            (
                ids
                for mapped_name, ids in id_mapping.items()
                if mapped_name.casefold() == normalized_name
            ),
            [],
        )
    return sorted(normalized_int_set(mapped_ids))


def scopus_affiliation_ids_for_universities(
    university_names: list[str], mapping: dict[str, list[int]] | None = None
) -> list[int]:
    """Combine Scopus affiliation IDs for multiple university names.

    :param university_names: University names to look up.
    :return: Sorted unique affiliation IDs.
    """
    affiliation_ids: set[int] = set()
    for university_name in university_names:
        affiliation_ids.update(
            scopus_affiliation_ids_for_university(university_name, mapping=mapping)
        )
    return sorted(affiliation_ids)


def professor_university_names(author_match: pd.DataFrame) -> list[str]:
    """Get co-affiliated university names, falling back to the university field.

    :param author_match: Matching profile rows.
    :return: Normalized university names.
    """
    universities = parse_text_list(
        first_value(frame=author_match, column=COAFFILIATED_PROFESSOR_UNIVERSITIES_COLUMN)
    )
    if universities:
        return universities
    return parse_text_list(first_value(frame=author_match, column=UNIVERSITY_NAME_COLUMN))


def _detect_inbreeding_proxy(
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
    scopus_id_mapping: dict[str, list[int]] | None = None,
) -> InbreedingDetection:
    if scopus_id_mapping is None:
        scopus_id_mapping = _SCOPUS_ID_MAPPING_PROVIDER()
    first_date, last_date, _, _, _ = institution_sets(group=prepared_group)
    publication_history_years = academic_age_years(first_date=first_date, last_date=last_date)
    observed_first_year = first_publication_year(prepared_group)
    min_history_met = (
        None
        if min_publication_history_years is None
        else publication_history_years is not None
        and publication_history_years >= min_publication_history_years
    )
    if normalized_bool(first_value(frame=author_match, column=AUTHOR_PROFILE_AMBIGUOUS_COLUMN)):
        if inbreeding_detection_method == "institution_publication_share":
            method = inbreeding_detection_method
        elif enable_university_affiliation_inbreeding_detection:
            method = "university_first_publication_affiliation"
        else:
            method = "first_last_intersection"
        return InbreedingDetection(
            is_inbreeding_proxy=None,
            method=method,
            status="manual_review_overlapping_selected_author_profile",
            manual_review_required=True,
            university_affiliation_ids=[],
            last_university_affiliation_overlap_ids=[],
            estimated_first_affiliation_ids=[],
            estimated_first_affiliation_counts={},
            first_university_affiliation_overlap_ids=[],
            first_affiliation_publication_count_required=first_affiliation_publication_count,
            first_affiliation_publication_count_observed=0,
            early_affiliation_method=early_affiliation_method,
            first_affiliation_year_count=first_affiliation_year_count,
            first_publication_year=observed_first_year,
            early_window_end_year=None,
            n_publications_in_early_window=None,
            publication_history_years=publication_history_years,
            min_publication_history_years=min_publication_history_years,
            min_publication_history_requirement_met=min_history_met,
            target_in_early_window=None,
        )
    if inbreeding_detection_method == "institution_publication_share":
        university_affiliation_ids = scopus_affiliation_ids_for_universities(
            professor_university_names(author_match), mapping=scopus_id_mapping
        )
        last_affiliation_ids = affiliation_set_at_date(group=prepared_group, date=last_date)
        last_overlap = sorted(last_affiliation_ids & set(university_affiliation_ids))
        eligible = prepared_group.dropna(subset=[EID_COLUMN]).copy()
        publication_institutions = eligible.groupby(EID_COLUMN, sort=False)[
            MOBILITY_INSTITUTION_KEY_COLUMN
        ].agg(lambda values: set(values.dropna()))
        publication_institutions = publication_institutions[
            publication_institutions.map(len).between(1, 2)
        ]
        denominator = len(publication_institutions)
        counts: dict[Any, int] = {}
        for institutions in publication_institutions:
            for institution in institutions:
                counts[institution] = counts.get(institution, 0) + 1
        qualifying_count = (
            sum(
                count / denominator > institution_publication_share_threshold
                for count in counts.values()
            )
            if denominator
            else 0
        )
        return InbreedingDetection(
            is_inbreeding_proxy=qualifying_count < min_qualifying_institutions,
            method="institution_publication_share",
            status="assigned",
            manual_review_required=False,
            university_affiliation_ids=university_affiliation_ids,
            last_university_affiliation_overlap_ids=last_overlap,
            estimated_first_affiliation_ids=[],
            estimated_first_affiliation_counts=counts,
            first_university_affiliation_overlap_ids=[],
            first_affiliation_publication_count_required=first_affiliation_publication_count,
            first_affiliation_publication_count_observed=denominator,
            early_affiliation_method=early_affiliation_method,
            first_affiliation_year_count=first_affiliation_year_count,
            first_publication_year=observed_first_year,
            early_window_end_year=None,
            n_publications_in_early_window=None,
            publication_history_years=publication_history_years,
            min_publication_history_years=min_publication_history_years,
            min_publication_history_requirement_met=min_history_met,
            target_in_early_window=None,
        )
    if (
        publication_history_years is not None
        and publication_history_years > _MAX_PLAUSIBLE_PUBLICATION_HISTORY_YEARS
    ):
        return InbreedingDetection(
            is_inbreeding_proxy=None,
            method=(
                "university_first_publication_affiliation"
                if enable_university_affiliation_inbreeding_detection
                else "first_last_intersection"
            ),
            status="manual_review_publication_history_too_long",
            manual_review_required=True,
            university_affiliation_ids=[],
            last_university_affiliation_overlap_ids=[],
            estimated_first_affiliation_ids=[],
            estimated_first_affiliation_counts={},
            first_university_affiliation_overlap_ids=[],
            first_affiliation_publication_count_required=first_affiliation_publication_count,
            first_affiliation_publication_count_observed=0,
            early_affiliation_method=early_affiliation_method,
            first_affiliation_year_count=first_affiliation_year_count,
            first_publication_year=observed_first_year,
            early_window_end_year=None,
            n_publications_in_early_window=None,
            publication_history_years=publication_history_years,
            min_publication_history_years=min_publication_history_years,
            min_publication_history_requirement_met=min_history_met,
            target_in_early_window=None,
        )

    if not enable_university_affiliation_inbreeding_detection:
        return InbreedingDetection(
            is_inbreeding_proxy=bool(shared_set),
            method="first_last_intersection",
            status="assigned",
            manual_review_required=False,
            university_affiliation_ids=[],
            last_university_affiliation_overlap_ids=[],
            estimated_first_affiliation_ids=sorted(normalized_int_set(first_set)),
            estimated_first_affiliation_counts={},
            first_university_affiliation_overlap_ids=[],
            first_affiliation_publication_count_required=first_affiliation_publication_count,
            first_affiliation_publication_count_observed=0,
            early_affiliation_method=early_affiliation_method,
            first_affiliation_year_count=first_affiliation_year_count,
            first_publication_year=observed_first_year,
            early_window_end_year=None,
            n_publications_in_early_window=None,
            publication_history_years=publication_history_years,
            min_publication_history_years=min_publication_history_years,
            min_publication_history_requirement_met=min_history_met,
            target_in_early_window=None,
        )

    university_affiliation_ids = scopus_affiliation_ids_for_universities(
        professor_university_names(author_match)
    )
    if not university_affiliation_ids:
        return InbreedingDetection(
            is_inbreeding_proxy=None,
            method="university_first_publication_affiliation",
            status="manual_review_no_university_affiliation_mapping",
            manual_review_required=True,
            university_affiliation_ids=[],
            last_university_affiliation_overlap_ids=[],
            estimated_first_affiliation_ids=[],
            estimated_first_affiliation_counts={},
            first_university_affiliation_overlap_ids=[],
            first_affiliation_publication_count_required=first_affiliation_publication_count,
            first_affiliation_publication_count_observed=0,
            early_affiliation_method=early_affiliation_method,
            first_affiliation_year_count=first_affiliation_year_count,
            first_publication_year=observed_first_year,
            early_window_end_year=None,
            n_publications_in_early_window=None,
            publication_history_years=publication_history_years,
            min_publication_history_years=min_publication_history_years,
            min_publication_history_requirement_met=min_history_met,
            target_in_early_window=None,
        )

    university_set = set(university_affiliation_ids)
    last_affiliation_ids = affiliation_set_at_date(group=prepared_group, date=last_date)
    last_overlap = sorted(last_affiliation_ids & university_set)

    if min_history_met is False:
        return InbreedingDetection(
            is_inbreeding_proxy=None,
            method="university_first_publication_affiliation",
            status="not_classified_publication_history_too_short",
            manual_review_required=False,
            university_affiliation_ids=university_affiliation_ids,
            last_university_affiliation_overlap_ids=last_overlap,
            estimated_first_affiliation_ids=[],
            estimated_first_affiliation_counts={},
            first_university_affiliation_overlap_ids=[],
            first_affiliation_publication_count_required=first_affiliation_publication_count,
            first_affiliation_publication_count_observed=0,
            early_affiliation_method=early_affiliation_method,
            first_affiliation_year_count=first_affiliation_year_count,
            first_publication_year=observed_first_year,
            early_window_end_year=None,
            n_publications_in_early_window=None,
            publication_history_years=publication_history_years,
            min_publication_history_years=min_publication_history_years,
            min_publication_history_requirement_met=False,
            target_in_early_window=None,
        )

    if early_affiliation_method == EARLY_AFFILIATION_FIRST_N_PUBLICATIONS:
        first_ids, counts, observed_count, first_status = first_publication_affiliation_estimate(
            prepared_group,
            publication_count=first_affiliation_publication_count,
        )
        early_window_end_year = None
        n_publications_in_early_window = None
        target_in_early_window = None
    else:
        (
            first_ids,
            counts,
            observed_count,
            first_status,
            observed_first_year,
            early_window_end_year,
        ) = first_year_affiliation_presence_estimate(
            prepared_group,
            year_count=first_affiliation_year_count,
        )
        n_publications_in_early_window = observed_count
        target_in_early_window = (
            bool(set(first_ids) & university_set)
            if not first_status.startswith("manual_review")
            else None
        )

    first_overlap = sorted(set(first_ids) & university_set)
    manual_review_required = first_status.startswith("manual_review")

    if manual_review_required:
        is_inbreeding_proxy = None
        status = first_status
    else:
        is_inbreeding_proxy = bool(last_overlap and first_overlap)
        status = "assigned" if first_status == "assigned" else first_status
        if not last_overlap:
            status = "assigned_no_current_university_affiliation"
        elif not first_overlap:
            status = "assigned_first_affiliation_not_current_university"

    return InbreedingDetection(
        is_inbreeding_proxy=is_inbreeding_proxy,
        method="university_first_publication_affiliation",
        status=status,
        manual_review_required=manual_review_required,
        university_affiliation_ids=university_affiliation_ids,
        last_university_affiliation_overlap_ids=last_overlap,
        estimated_first_affiliation_ids=first_ids,
        estimated_first_affiliation_counts=counts,
        first_university_affiliation_overlap_ids=first_overlap,
        first_affiliation_publication_count_required=first_affiliation_publication_count,
        first_affiliation_publication_count_observed=observed_count,
        early_affiliation_method=early_affiliation_method,
        first_affiliation_year_count=first_affiliation_year_count,
        first_publication_year=observed_first_year,
        early_window_end_year=early_window_end_year,
        n_publications_in_early_window=n_publications_in_early_window,
        publication_history_years=publication_history_years,
        min_publication_history_years=min_publication_history_years,
        min_publication_history_requirement_met=min_history_met,
        target_in_early_window=target_in_early_window,
    )


def academic_age_years(first_date: pd.Timestamp, last_date: pd.Timestamp) -> int | None:
    """Calculate the year difference between first and last publication dates.

    :param first_date: Earliest publication date.
    :param last_date: Latest publication date.
    :return: Year difference, or ``None`` if either date is missing.
    """
    if pd.isna(first_date) or pd.isna(last_date):
        return None
    return int(last_date.year - first_date.year)


def first_value(frame: pd.DataFrame, column: str) -> Any:
    """Return the first nonmissing value from an available column.

    :param frame: Source records.
    :param column: Field to inspect.
    :return: First nonmissing value, or ``None`` when unavailable.
    """
    if column not in frame.columns or frame.empty:
        return None
    values = frame[column].dropna()
    return values.iloc[0] if not values.empty else None


def normalized_bool(value: Any) -> bool:
    """Interpret common affirmative scalar spellings as true.

    :param value: Value to interpret.
    :return: Whether the value represents a true value.
    """
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    text = str(value).strip().casefold()
    return text in {"1", "true", "yes", "y"}
