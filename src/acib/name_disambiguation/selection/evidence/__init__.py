# Copyright © 2026 TU Wien

"""Public entry points for cluster evidence used in final author selection."""

from .affiliations import (
    current_affiliation_ids_by_author,
    extract_researcher_university_name,
    scopus_affiliation_ids_for_university,
)
from .names import (
    extract_researcher_given_name_tokens,
    full_given_name_tokens,
    infer_researcher_gender,
)
from .scores import build_final_selection_scores
from .subjects import (
    asjc_code_matches_cluster,
    cluster_subject_codes_by_cluster,
    extract_inferred_asjc_codes,
    extract_inferred_asjc_labels,
    extract_inferred_parent_asjc_codes,
    extract_scopus_asjc_codes,
)

__all__ = [
    "asjc_code_matches_cluster",
    "build_final_selection_scores",
    "cluster_subject_codes_by_cluster",
    "current_affiliation_ids_by_author",
    "extract_inferred_asjc_codes",
    "extract_inferred_asjc_labels",
    "extract_inferred_parent_asjc_codes",
    "extract_researcher_given_name_tokens",
    "extract_researcher_university_name",
    "extract_scopus_asjc_codes",
    "full_given_name_tokens",
    "infer_researcher_gender",
    "scopus_affiliation_ids_for_university",
]
