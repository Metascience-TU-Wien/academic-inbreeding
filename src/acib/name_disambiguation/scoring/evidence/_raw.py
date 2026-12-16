# Copyright © 2026 TU Wien

"""Extract normalized values from raw author-profile fields."""

from __future__ import annotations

from typing import Any

from acib.name_disambiguation.models import AuthorRecord
from acib.name_disambiguation.scoring.common import (
    normalize_text,
    parse_collection_field,
)


def matching_raw_values(
    author: AuthorRecord,
    *,
    exact_keys: tuple[str, ...] = (),
    contains: tuple[str, ...] = (),
    exclude_contains: tuple[str, ...] = (),
    normalizer: Any = None,
) -> set[str]:
    """Extract normalized values from selected raw author-profile fields.

    :param author: Parsed author profile with the raw source row.
    :param exact_keys: Exact source fields to include.
    :param contains: Source-key fragments to include.
    :param exclude_contains: Source-key fragments that disqualify a field.
    :param normalizer: Optional value normalizer; text normalization is the default.
    :return: Unique normalized values from matching fields.
    """
    values: set[str] = set()
    for key, value in author.raw.items():
        lowered_key = key.lower()
        if lowered_key in exact_keys or any(token in lowered_key for token in contains):
            if any(token in lowered_key for token in exclude_contains):
                continue
            for item in parse_collection_field(value):
                normalized = normalizer(item) if normalizer is not None else normalize_text(item)
                if normalized:
                    values.add(normalized)
    return values
