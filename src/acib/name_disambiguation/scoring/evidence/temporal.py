# Copyright © 2026 TU Wien

"""Evaluate publication ranges and temporal scoring diagnostics."""

from __future__ import annotations

import math
from typing import Any

from acib.name_disambiguation.constants import (
    TEMPORAL_GAP_CONFLICT_LABEL,
    TEMPORAL_HARD_GAP_YEARS,
    TEMPORAL_HARD_SPAN_YEARS,
    TEMPORAL_SPAN_CONFLICT_LABEL,
)
from acib.name_disambiguation.models import (
    AuthorRecord,
    ScoreComponent,
)


def score_publication_range_consistency(
    left: AuthorRecord,
    right: AuthorRecord,
    *,
    max_publication_gap_years: int = TEMPORAL_HARD_GAP_YEARS,
) -> list[ScoreComponent]:
    """Flag implausible temporal combinations before merging profiles.

    :param left: First author profile.
    :param right: Second author profile.
    :param max_publication_gap_years: Gap limit for the diagnostic and undated fallback.
    :return: Temporal diagnostics and hard conflict components, if present.
    """
    left_range = normalized_publication_range(left)
    right_range = normalized_publication_range(right)
    if left_range is None or right_range is None:
        return []

    left_start, left_end = left_range
    right_start, right_end = right_range
    combined_start = min(left_start, right_start)
    combined_end = max(left_end, right_end)
    combined_span = combined_end - combined_start
    gap = publication_range_gap(left_start, left_end, right_start, right_end)

    components: list[ScoreComponent] = []
    range_description = (
        f"{left_start}-{left_end} vs {right_start}-{right_end}; "
        f"combined span {combined_span} years"
    )
    if gap > max_publication_gap_years:
        components.append(
            ScoreComponent(
                TEMPORAL_GAP_CONFLICT_LABEL,
                0.0,
                f"non-overlapping publication ranges have a {gap}-year gap "
                f"({range_description})",
            )
        )
    if combined_span > TEMPORAL_HARD_SPAN_YEARS:
        components.append(
            ScoreComponent(
                TEMPORAL_SPAN_CONFLICT_LABEL,
                0.0,
                f"combined publication span exceeds {TEMPORAL_HARD_SPAN_YEARS} years "
                f"({range_description})",
            )
        )
    return components


def normalized_publication_range(author: AuthorRecord) -> tuple[int, int] | None:
    """Return normalized year bounds, filling a missing bound from the other.

    :param author: Author profile with parsed publication range.
    :return: Ordered year bounds, or ``None`` when both are absent.
    """
    start = normalized_publication_year(author.publication_range.start)
    end = normalized_publication_year(author.publication_range.end)
    if start is None and end is None:
        return None
    if start is None:
        start = end
    if end is None:
        end = start
    if start is None or end is None:
        return None
    return (min(start, end), max(start, end))


def normalized_publication_year(value: Any) -> int | None:
    """Normalize a finite, plausible publication year.

    :param value: Candidate year value.
    :return: Rounded year in the supported range, or ``None``.
    """
    if value is None:
        return None
    try:
        year = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(year):
        return None
    rounded = int(round(year))  # noqa: RUF046 - preserve legacy conversion
    if rounded < 1600 or rounded > 2200:
        return None
    return rounded


def publication_range_gap(left_start: int, left_end: int, right_start: int, right_end: int) -> int:
    """Calculate the gap between disjoint publication ranges.

    :param left_start: First range's start year.
    :param left_end: First range's end year.
    :param right_start: Second range's start year.
    :param right_end: Second range's end year.
    :return: Gap in years, or zero for overlapping ranges.
    """
    if left_end < right_start:
        return right_start - left_end
    if right_end < left_start:
        return left_start - right_end
    return 0
