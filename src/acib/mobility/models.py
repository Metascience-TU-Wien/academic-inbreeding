# Copyright © 2026 TU Wien

"""Mobility result value objects."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True, slots=True)
class InbreedingResult:
    """Tabular outputs produced by academic inbreeding analysis.

    :param author_affiliations: Per-author affiliation history records.
    :param author_summary: Per-profile analysis and classification records.
    :param author_articles: Author-article rows with grouped affiliation identifiers.
    """

    author_affiliations: pd.DataFrame
    author_summary: pd.DataFrame
    author_articles: pd.DataFrame


@dataclass(frozen=True, slots=True)
class InbreedingDetection:
    """Proxy classification and diagnostics for one author profile.

    Attributes hold the classification, review status, and evidence used to
    estimate early and current university affiliations.
    """

    is_inbreeding_proxy: bool | None
    method: str
    status: str
    manual_review_required: bool
    university_affiliation_ids: list[int]
    last_university_affiliation_overlap_ids: list[int]
    estimated_first_affiliation_ids: list[int]
    estimated_first_affiliation_counts: dict[int, int]
    first_university_affiliation_overlap_ids: list[int]
    first_affiliation_publication_count_required: int
    first_affiliation_publication_count_observed: int
    early_affiliation_method: str
    first_affiliation_year_count: int
    first_publication_year: int | None
    early_window_end_year: int | None
    n_publications_in_early_window: int | None
    publication_history_years: int | None
    min_publication_history_years: int | None
    min_publication_history_requirement_met: bool | None
    target_in_early_window: bool | None
