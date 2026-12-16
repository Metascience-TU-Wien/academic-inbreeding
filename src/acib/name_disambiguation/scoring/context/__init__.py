# Copyright © 2026 TU Wien

"""Public entry points for the disambiguation scoring context."""

from acib.common.asjc import parse_subject_area_code

from .assembly import (
    ScoringContext,
    build_scoring_context,
    candidate_author_ids_from_authors,
    is_general_first_name,
    pair_scoring_weights,
)
from .first_names import (
    FirstNameFrequencyIndex,
    build_first_name_frequency_index,
)
from .publications import (
    PublicationEvidenceIndex,
    build_publication_evidence_index,
    filter_article_rows_to_candidate_authors,
)
from .references import (
    add_cited_side_reference_edges,
    attach_article_references,
    normalized_identifier_series,
)
from .subjects import (
    article_subject_area_codes,
    general_article_subject_areas,
)

__all__ = [
    "FirstNameFrequencyIndex",
    "PublicationEvidenceIndex",
    "ScoringContext",
    "add_cited_side_reference_edges",
    "article_subject_area_codes",
    "attach_article_references",
    "build_first_name_frequency_index",
    "build_publication_evidence_index",
    "build_scoring_context",
    "candidate_author_ids_from_authors",
    "filter_article_rows_to_candidate_authors",
    "general_article_subject_areas",
    "is_general_first_name",
    "normalized_identifier_series",
    "pair_scoring_weights",
    "parse_subject_area_code",
]
