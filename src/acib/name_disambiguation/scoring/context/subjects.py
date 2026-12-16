# Copyright © 2026 TU Wien

"""Parse publication ASJC codes and calculate fractional subject shares."""

from __future__ import annotations

from collections import defaultdict

from acib.common.asjc import parse_subject_area_code
from acib.name_disambiguation.asjc import (
    asjc_entry,
    is_level_two_asjc_code,
    level_two_asjc_code,
)
from acib.name_disambiguation.parsing import parse_subject_areas


def _index_publication_codes(
    index: dict[str, dict[str, set[int]]],
    author_ids: set[str],
    eid: str,
    codes: set[int],
) -> None:
    if codes:
        for author_id in author_ids:
            index[author_id].setdefault(eid, set()).update(codes)


def _specific_codes(codes: set[int]) -> set[int]:
    return {code for code in codes if asjc_entry(code) and not is_level_two_asjc_code(code)}


def _fractional_specific_shares(
    codes_by_eid: dict[str, set[int]], publication_count: int
) -> dict[int, float]:
    """Weight each classified EID once, keeping unclassified EIDs in the denominator.

    :param codes_by_eid: Deduplicated, nonempty specific code sets by EID.
    :param publication_count: Distinct EID count, including unclassified EIDs.
    :return: Specific-code shares of the entire publication portfolio.
    """
    counts: dict[int, float] = defaultdict(float)
    for codes in codes_by_eid.values():
        fraction = 1 / len(codes)
        for code in codes:
            counts[code] += fraction
    return {code: weight / publication_count for code, weight in counts.items()}


def article_subject_area_codes(value: object) -> set[int]:
    """Parse article subject codes without losing their original specificity.

    :param value: Serialized or structured subject-area value.
    :return: Unique reported codes, without derived parents.
    """
    if isinstance(value, dict):
        value = [value]
    if isinstance(value, list):
        return {
            code
            for entry in value
            if isinstance(entry, dict)
            and (code := parse_subject_area_code(entry.get("code"))) is not None
        }
    return {area.code for area in parse_subject_areas(str(value)) if area.code is not None}


def general_article_subject_areas(codes: set[int]) -> dict[int, str]:
    """Preserve the parent-category view of article evidence for selection.

    :param codes: Original article subject codes.
    :return: Parent-code to description mapping.
    """
    result: dict[int, str] = {}
    for code in codes:
        parent_code = level_two_asjc_code(code)
        if parent_code is None:
            continue
        taxonomy_entry = asjc_entry(parent_code)
        if taxonomy_entry is not None:
            result[parent_code] = taxonomy_entry.description
    return dict(sorted(result.items()))
