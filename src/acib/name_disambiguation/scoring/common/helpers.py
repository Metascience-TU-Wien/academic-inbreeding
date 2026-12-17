# Copyright © 2026 TU Wien

"""Preserve evidence order and provide low-level scoring utilities."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

SEVERE_CONFLICT_LABELS = {
    "orcid_conflict",
    "given_conflict",
    "given_gender_conflict",
}


def unique_values(
    values: Iterable[Any],
) -> tuple[Any, ...]:
    """Return truthy values once each, preserving their first-seen order.

    :param values: Values to deduplicate.
    :return: Unique ordered tuple.
    """
    ordered: list[Any] = []
    seen: set[Any] = set()

    for value in values:
        if not value or value in seen:
            continue

        seen.add(value)
        ordered.append(value)

    return tuple(ordered)


def preview_values(
    values: Iterable[str],
    limit: int = 3,
) -> str:
    """Render a bounded comma-separated preview of values.

    :param values: Values to display.
    :param limit: Maximum number of values before ellipsis.
    :return: Human-readable preview.
    """
    items = list(values)

    if len(items) <= limit:
        return ", ".join(items)

    return ", ".join(items[:limit]) + ", ..."


def first_match(
    left_values: Iterable[str],
    right_values: Iterable[str],
    *,
    predicate: Any,
) -> tuple[str, str] | None:
    """Return the first cross-product pair accepted by a predicate.

    :param left_values: Values considered on the left side.
    :param right_values: Values considered on the right side.
    :param predicate: Pair compatibility function.
    :return: First compatible pair, or ``None``.
    """
    for left_value in left_values:
        for right_value in right_values:
            if predicate(
                left_value,
                right_value,
            ):
                return (
                    left_value,
                    right_value,
                )

    return None


def score_from_bins(
    count: int,
    mapping: dict[int, float],
    default_overflow: float,
) -> float:
    """Map a positive evidence count to a configured score bucket.

    :param count: Number of observed evidence items.
    :param mapping: Exact count-to-score bins.
    :param default_overflow: Score for counts absent from ``mapping``.
    :return: Score for the observed count.
    """
    if count <= 0:
        return 0.0

    if count in mapping:
        return mapping[count]

    return default_overflow


def sigmoid(value: float) -> float:
    """Calculate the logistic transform used for pair confidence.

    :param value: Raw score input.
    :return: Logistic probability.
    """
    return 1.0 / (1.0 + math.exp(-value))
