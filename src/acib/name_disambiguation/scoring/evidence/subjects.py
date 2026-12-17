# Copyright © 2026 TU Wien

"""Score regular and weighted ASJC subject evidence."""

from __future__ import annotations

import math

from acib.name_disambiguation.asjc import (
    asjc_entry,
    describe_codes,
    is_level_two_asjc_code,
    level_two_asjc_codes,
)
from acib.name_disambiguation.constants import SUBJECT_AREA_OVERLAP_LABEL
from acib.name_disambiguation.models import (
    AuthorRecord,
    ScoreComponent,
)
from acib.name_disambiguation.scoring.context import (
    PublicationEvidenceIndex,
    ScoringContext,
    pair_scoring_weights,
)
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    PairScoringWeights,
)


def score_weighted_specific_subject_areas(
    left_id: str,
    right_id: str,
    index: PublicationEvidenceIndex,
    *,
    weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS,
) -> list[ScoreComponent]:
    """Score the histogram intersection of specific publication ASJC shares.

    :param left_id: First Scopus author ID.
    :param right_id: Second Scopus author ID.
    :param index: Publication evidence with fractional specific-code shares.
    :param weights: Numeric weights for pair evidence.
    :return: A weighted ASJC component, or none for zero overlap.
    """
    left = index.author_specific_asjc_shares.get(left_id, {})
    right = index.author_specific_asjc_shares.get(right_id, {})
    shared = left.keys() & right.keys()
    if not shared:
        return []
    overlap = min(1.0, math.fsum(min(left[code], right[code]) for code in shared))
    return [
        ScoreComponent(
            SUBJECT_AREA_OVERLAP_LABEL,
            weights.specific_asjc_overlap * overlap,
            f"weighted specific publication ASJC overlap ({overlap:.2%}); "
            f"shared codes: {describe_codes(shared)}",
        )
    ]


def score_subject_areas(
    left: AuthorRecord,
    right: AuthorRecord,
    context: ScoringContext | None = None,
) -> list[ScoreComponent]:
    """Score combined article and profile ASJC overlap at its strongest level.

    :param left: First author profile.
    :param right: Second author profile.
    :param context: Optional article-level subject evidence.
    :return: A single exact or parent component, or no component for no overlap.
    """
    left_codes = combined_subject_area_codes(left, context)
    right_codes = combined_subject_area_codes(right, context)
    parent_overlap = level_two_asjc_codes(left_codes) & level_two_asjc_codes(right_codes)
    if not parent_overlap:
        return []
    exact_overlap = {code for code in left_codes & right_codes if not is_level_two_asjc_code(code)}
    weights = pair_scoring_weights(context)
    if exact_overlap:
        level, weight = "exact subcategory", weights.specific_asjc_overlap
    else:
        level, weight = "parent-level", weights.parent_asjc_overlap
    return [
        ScoreComponent(
            SUBJECT_AREA_OVERLAP_LABEL,
            weight,
            f"{level} ASJC match (+{weight:.2f}); "
            f"specific codes: {describe_codes(exact_overlap) or 'none'}; "
            f"parent categories: {describe_codes(parent_overlap)}",
        )
    ]


def combined_subject_area_codes(author: AuthorRecord, context: ScoringContext | None) -> set[int]:
    """Unite reported profile and article codes without deriving specific codes.

    :param author: Author profile.
    :param context: Optional publication evidence index.
    :return: Known four-digit ASJC codes, including explicitly reported general codes.
    """
    codes = valid_subject_codes(author)
    if context is not None and context.publication_index is not None:
        codes.update(
            context.publication_index.author_article_raw_subject_codes.get(author.author_id, set())
        )
    return {code for code in codes if 1000 <= code <= 9999 and asjc_entry(code) is not None}


def valid_subject_codes(author: AuthorRecord) -> set[int]:
    """Return nonzero numeric subject codes for one author.

    :param author: Parsed author profile.
    :return: Valid Scopus subject-area codes.
    """
    return {
        int(area.code) for area in author.subject_areas if area.code is not None and area.code != 0
    }
