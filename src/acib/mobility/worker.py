# Copyright © 2026 TU Wien

"""Top-level, pickleable mobility process-worker entry points."""

from __future__ import annotations

import math
from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed,
)
from typing import Any

import pandas as pd

from acib.constants import (
    RESEARCHER_ID as RESEARCHER_ID_COLUMN_NAME,
)
from acib.name_disambiguation.constants import (
    AUTHOR_IDS as ARTICLE_AUTHOR_ID_COLUMN,
)

from .constants import ARTICLE_SUBTYPE, RESEARCH_PUBLICATION_SUBTYPES
from .preparation import prepare_author_publications
from .summary import (
    build_author_affiliation_rows,
    build_author_summary_row,
)

_WORKER_RESOLVED_AUTHORS: pd.DataFrame | None = None
_WORKER_AFFILIATION_METADATA: pd.DataFrame | None = None
_WORKER_ENABLE_UNIVERSITY_AFFILIATION_INBREEDING_DETECTION = False
_WORKER_FIRST_AFFILIATION_PUBLICATION_COUNT = 3
_WORKER_EARLY_AFFILIATION_METHOD = "first_n_publications"
_WORKER_FIRST_AFFILIATION_YEAR_COUNT = 2
_WORKER_MIN_PUBLICATION_HISTORY_YEARS: int | None = None
_WORKER_INBREEDING_DETECTION_METHOD = "existing"
_WORKER_INSTITUTION_PUBLICATION_SHARE_THRESHOLD = 0.10
_WORKER_MIN_QUALIFYING_INSTITUTIONS = 2


def initialize_inbreeding_worker(
    resolved_authors: pd.DataFrame,
    affiliation_metadata: pd.DataFrame,
    enable_university_affiliation_inbreeding_detection: bool,
    first_affiliation_publication_count: int,
    early_affiliation_method: str,
    first_affiliation_year_count: int,
    min_publication_history_years: int | None,
    inbreeding_detection_method: str,
    institution_publication_share_threshold: float,
    min_qualifying_institutions: int,
) -> None:
    """Set process-local inputs and options used by chunk workers.

    :param resolved_authors: Resolved author profiles.
    :param affiliation_metadata: Normalized affiliation records.
    :param enable_university_affiliation_inbreeding_detection: Enable the stricter rule.
    :param first_affiliation_publication_count: Early publications to consider.
    :param early_affiliation_method: Method for estimating early affiliations.
    :param first_affiliation_year_count: Years in the early-affiliation window.
    :param min_publication_history_years: Optional minimum history required.
    """
    global _WORKER_RESOLVED_AUTHORS
    global _WORKER_AFFILIATION_METADATA
    global _WORKER_ENABLE_UNIVERSITY_AFFILIATION_INBREEDING_DETECTION
    global _WORKER_FIRST_AFFILIATION_PUBLICATION_COUNT
    global _WORKER_EARLY_AFFILIATION_METHOD
    global _WORKER_FIRST_AFFILIATION_YEAR_COUNT
    global _WORKER_MIN_PUBLICATION_HISTORY_YEARS
    global _WORKER_INBREEDING_DETECTION_METHOD
    global _WORKER_INSTITUTION_PUBLICATION_SHARE_THRESHOLD
    global _WORKER_MIN_QUALIFYING_INSTITUTIONS
    _WORKER_RESOLVED_AUTHORS = resolved_authors
    _WORKER_AFFILIATION_METADATA = affiliation_metadata
    _WORKER_ENABLE_UNIVERSITY_AFFILIATION_INBREEDING_DETECTION = (
        enable_university_affiliation_inbreeding_detection
    )
    _WORKER_FIRST_AFFILIATION_PUBLICATION_COUNT = first_affiliation_publication_count
    _WORKER_EARLY_AFFILIATION_METHOD = early_affiliation_method
    _WORKER_FIRST_AFFILIATION_YEAR_COUNT = first_affiliation_year_count
    _WORKER_MIN_PUBLICATION_HISTORY_YEARS = min_publication_history_years
    _WORKER_INBREEDING_DETECTION_METHOD = inbreeding_detection_method
    _WORKER_INSTITUTION_PUBLICATION_SHARE_THRESHOLD = institution_publication_share_threshold
    _WORKER_MIN_QUALIFYING_INSTITUTIONS = min_qualifying_institutions


def analyze_author_chunk_worker(
    article_author_chunk: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Analyze a worker chunk using process-local configuration.

    :param article_author_chunk: Publication rows for a subset of authors.
    :return: Affiliation and author-summary record lists.
    :raises RuntimeError: If the worker has not been initialized.
    """
    if _WORKER_RESOLVED_AUTHORS is None or _WORKER_AFFILIATION_METADATA is None:
        raise RuntimeError("Academic inbreeding worker was not initialized.")
    return analyze_author_chunk(
        article_author_chunk=article_author_chunk,
        resolved_authors=_WORKER_RESOLVED_AUTHORS,
        affiliation_metadata=_WORKER_AFFILIATION_METADATA,
        enable_university_affiliation_inbreeding_detection=(
            _WORKER_ENABLE_UNIVERSITY_AFFILIATION_INBREEDING_DETECTION
        ),
        first_affiliation_publication_count=_WORKER_FIRST_AFFILIATION_PUBLICATION_COUNT,
        early_affiliation_method=_WORKER_EARLY_AFFILIATION_METHOD,
        first_affiliation_year_count=_WORKER_FIRST_AFFILIATION_YEAR_COUNT,
        min_publication_history_years=_WORKER_MIN_PUBLICATION_HISTORY_YEARS,
        inbreeding_detection_method=_WORKER_INBREEDING_DETECTION_METHOD,
        institution_publication_share_threshold=_WORKER_INSTITUTION_PUBLICATION_SHARE_THRESHOLD,
        min_qualifying_institutions=_WORKER_MIN_QUALIFYING_INSTITUTIONS,
    )


def validate_unique_researcher_summaries(author_summary: pd.DataFrame) -> None:
    """Reject multiple mobility summary rows for the same researcher.

    :param author_summary: Per-researcher mobility summary records.
    :raises ValueError: If a nonmissing researcher ID occurs more than once.
    """
    if RESEARCHER_ID_COLUMN_NAME not in author_summary:
        return
    researcher_ids = author_summary[RESEARCHER_ID_COLUMN_NAME].dropna()
    if researcher_ids.duplicated().any():
        raise ValueError("Mobility author summary must contain at most one row per sc_id.")


def split_author_ids(author_ids: list[int], max_workers: int) -> list[list[int]]:
    """Partition author identifiers into balanced worker chunks.

    :param author_ids: Author identifiers to partition.
    :param max_workers: Maximum number of worker processes.
    :return: Ordered identifier chunks.
    """
    if not author_ids:
        return []
    target_chunk_count = min(len(author_ids), max_workers * 4)
    chunk_size = max(1, math.ceil(len(author_ids) / target_chunk_count))
    return [
        author_ids[index : index + chunk_size] for index in range(0, len(author_ids), chunk_size)
    ]


def article_chunk_for_author_ids(
    *,
    article_author_df: pd.DataFrame,
    author_ids: list[int],
) -> pd.DataFrame:
    """Select article-author rows for the requested identifiers.

    :param article_author_df: Complete prepared article-author frame.
    :param author_ids: Author identifiers to select.
    :return: Copy containing matching rows.
    """
    return article_author_df.loc[
        article_author_df[ARTICLE_AUTHOR_ID_COLUMN].isin(author_ids)
    ].copy()


def process_author_chunks_bounded(
    *,
    executor: ProcessPoolExecutor,
    article_author_df: pd.DataFrame,
    author_id_chunks: list[list[int]],
    max_workers: int,
) -> list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    """Submit bounded author chunks and return results in input order.

    :param executor: Process pool for chunk analysis.
    :param article_author_df: Complete prepared article-author frame.
    :param author_id_chunks: Ordered chunks of author identifiers.
    :param max_workers: Maximum number of in-flight tasks.
    :return: Per-chunk affiliation and author-summary records.
    """
    results: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    next_chunk_index = 0
    futures = {}

    def submit_next() -> None:
        """Submit the next available author chunk, if any remain."""
        nonlocal next_chunk_index
        if next_chunk_index >= len(author_id_chunks):
            return
        chunk = article_chunk_for_author_ids(
            article_author_df=article_author_df,
            author_ids=author_id_chunks[next_chunk_index],
        )
        future = executor.submit(analyze_author_chunk_worker, chunk)
        futures[future] = next_chunk_index
        next_chunk_index += 1

    for _ in range(min(max_workers, len(author_id_chunks))):
        submit_next()

    while futures:
        for future in as_completed(list(futures)):
            chunk_index = futures.pop(future)
            results[chunk_index] = future.result()
            submit_next()
            break

    return [results[index] for index in range(len(author_id_chunks))]


def analyze_author_chunk(
    *,
    article_author_chunk: pd.DataFrame,
    resolved_authors: pd.DataFrame,
    affiliation_metadata: pd.DataFrame,
    enable_university_affiliation_inbreeding_detection: bool,
    first_affiliation_publication_count: int,
    early_affiliation_method: str,
    first_affiliation_year_count: int,
    min_publication_history_years: int | None,
    inbreeding_detection_method: str = "existing",
    institution_publication_share_threshold: float = 0.10,
    min_qualifying_institutions: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    affiliation_rows: list[dict[str, Any]] = []
    author_rows: list[dict[str, Any]] = []
    for author_id, group in article_author_chunk.groupby(ARTICLE_AUTHOR_ID_COLUMN, sort=True):
        author_match = resolved_authors.loc[resolved_authors[ARTICLE_AUTHOR_ID_COLUMN] == author_id]
        prepared_group = prepare_author_publications(
            group=group,
            affiliation_metadata=affiliation_metadata,
        )
        research_group = group.loc[
            group[ARTICLE_SUBTYPE]
            .astype("string")
            .str.strip()
            .str.casefold()
            .isin(RESEARCH_PUBLICATION_SUBTYPES)
        ].copy()
        prepared_research_group = prepare_author_publications(
            group=research_group,
            affiliation_metadata=affiliation_metadata,
        )
        if author_match.empty or prepared_group.empty:
            continue

        for _, match_row in author_match.iterrows():
            single_author_match = match_row.to_frame().T
            author_rows.append(
                build_author_summary_row(
                    author_id=author_id,
                    author_match=single_author_match,
                    raw_group=group,
                    prepared_group=prepared_group,
                    research_group=research_group,
                    prepared_research_group=prepared_research_group,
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
            )
            affiliation_rows.extend(
                build_author_affiliation_rows(
                    author_id=author_id,
                    author_match=single_author_match,
                    prepared_group=prepared_group,
                )
            )
    return affiliation_rows, author_rows
