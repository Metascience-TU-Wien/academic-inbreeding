# Copyright © 2026 TU Wien

"""Read subject codes and measure their overlap with cluster evidence."""

from __future__ import annotations

import re

import pandas as pd

from acib.constants import INFERRED_ASJC_CODES
from acib.name_disambiguation.asjc import (
    is_level_two_asjc_code,
    level_two_asjc_code,
    level_two_asjc_codes,
)
from acib.name_disambiguation.constants import (
    CLUSTER_SUBJECT_CODES,
    INFERRED_ASJC_LABELS,
    SUBJECT_AREAS_PARSED,
)
from acib.name_disambiguation.parsing import parse_embedded_json
from acib.name_disambiguation.scoring.context import PublicationEvidenceIndex

_INFERRED_ASJC_PARENT_CODES_COLUMN = "inferred_asjc_parent_codes"
_INFERRED_ASJC_PARENT_CODES_JSON_COLUMN = "inferred_asjc_parent_codes_json"


def _matched_publications(
    index: PublicationEvidenceIndex | None,
    member_ids: list[str],
    specific: set[int],
    parents: set[int],
) -> tuple[int, int, set[int]]:
    """Count distinct matched publications across both stored code formats.

    :param index: Shared publication evidence, if available.
    :param member_ids: Active author IDs assigned to the cluster.
    :param specific: Exact staff ASJC child codes.
    :param parents: Staff ASJC parent codes.
    :return: Specific hit count, broad hit count, and observed publication parent codes.
    """
    if index is None:
        return 0, 0, set()
    exact_hits: set[str] = set()
    broad_hits: set[str] = set()
    observed_parents: set[int] = set()
    for by_author in (
        index.author_publication_asjc_codes,
        index.author_publication_triplet_codes,
    ):
        for author_id in member_ids:
            for eid, codes in by_author.get(author_id, {}).items():
                if not specific.isdisjoint(codes):
                    exact_hits.add(eid)
                publication_parents = level_two_asjc_codes(codes)
                if not parents.isdisjoint(publication_parents):
                    broad_hits.add(eid)
                observed_parents.update(publication_parents)
    return len(exact_hits), len(broad_hits), observed_parents


def _picker_profile_codes(raw: object, supplemental: frozenset[int]) -> frozenset[int]:
    """Supply export codes only when the matching metadata is structurally empty.

    :param raw: Original candidate subject metadata.
    :param supplemental: Unambiguous recognized codes for this active ID.
    :return: Additional codes, leaving nonempty or malformed values untouched.
    """
    if not supplemental:
        return frozenset()
    if raw is None or raw is pd.NA or (isinstance(raw, str) and not raw.strip()):
        return supplemental
    decoded = parse_embedded_json(raw)
    if isinstance(decoded, (dict, list, tuple)) and not decoded:
        return supplemental
    return frozenset()


def cluster_subject_codes_by_cluster(selection_scores: pd.DataFrame) -> list[list[int]]:
    """Return sorted subject-code lists for each scored cluster.

    :param selection_scores: Final-selection score table.
    :return: One normalized subject-code list per row.
    """
    if CLUSTER_SUBJECT_CODES not in selection_scores.columns:
        return []
    return [
        sorted(int(code) for code in cluster_codes if code not in {None, 0})
        for cluster_codes in selection_scores[CLUSTER_SUBJECT_CODES].tolist()
    ]


def asjc_code_matches_cluster(inferred_code: int, cluster_codes: set[int]) -> bool:
    """Return whether a cluster covers one inferred ASJC code hierarchically.

    :param inferred_code: Inferred child or parent ASJC code.
    :param cluster_codes: Codes represented by a candidate cluster.
    :return: Whether the cluster covers the inferred code.
    """
    inferred_parent = level_two_asjc_code(inferred_code)
    if inferred_parent is None:
        return inferred_code in cluster_codes
    if is_level_two_asjc_code(inferred_code):
        return any(
            level_two_asjc_code(cluster_code) == inferred_code for cluster_code in cluster_codes
        )
    for cluster_code in cluster_codes:
        if cluster_code == inferred_code:
            return True
        if cluster_code == inferred_parent:
            return True
    return False


def extract_inferred_asjc_codes(authors: pd.DataFrame) -> set[int]:
    """Parse inferred ASJC code values from enrichment columns.

    :param authors: Candidate rows carrying inferred-code fields.
    :return: Unique inferred ASJC codes.
    """
    if INFERRED_ASJC_CODES not in authors.columns:
        return set()
    codes: set[int] = set()
    for value in authors[INFERRED_ASJC_CODES].dropna().astype(str):
        for match in re.findall(r"\d+", value):
            codes.add(int(match))
    return codes


def extract_inferred_parent_asjc_codes(authors: pd.DataFrame) -> set[int]:
    """Prefer explicit parent codes, falling back to collapsed child codes.

    :param authors: Candidate rows with inferred ASJC fields.
    :return: Inferred level-two parent codes.
    """
    for column in (
        _INFERRED_ASJC_PARENT_CODES_COLUMN,
        _INFERRED_ASJC_PARENT_CODES_JSON_COLUMN,
    ):
        if column not in authors.columns:
            continue
        codes: set[int] = set()
        for value in authors[column].dropna().astype(str):
            for match in re.findall(r"\d+", value):
                parent = level_two_asjc_code(int(match))
                if parent is not None:
                    codes.add(parent)
        if codes:
            return codes
    return level_two_asjc_codes(codes=extract_inferred_asjc_codes(authors=authors))


def extract_scopus_asjc_codes(authors: pd.DataFrame) -> set[int]:
    """Collect ASJC codes from parsed Scopus author subject areas.

    :param authors: Prepared author rows.
    :return: Unique nonzero subject-area codes.
    """
    if SUBJECT_AREAS_PARSED not in authors.columns:
        return set()
    codes: set[int] = set()
    for areas in authors[SUBJECT_AREAS_PARSED].tolist():
        for area in areas:
            code = getattr(area, "code", None)
            if code is not None and code != 0:
                codes.add(int(code))
    return codes


def extract_inferred_asjc_labels(authors: pd.DataFrame) -> set[str]:
    """Collect inferred ASJC labels for reports and manual review.

    :param authors: Candidate rows carrying inferred-label fields.
    :return: Unique nonblank labels.
    """
    if INFERRED_ASJC_LABELS not in authors.columns:
        return set()
    labels: set[str] = set()
    for value in authors[INFERRED_ASJC_LABELS].dropna().astype(str):
        for label in re.split(r"[;|,]", value):
            cleaned = label.strip()
            if cleaned:
                labels.add(cleaned)
    return labels
