# Copyright © 2026 TU Wien

"""Public interfaces for shared disambiguation scoring helpers."""

from .fields import (
    canonical_first_name,
    extract_publication_field_values,
    normalize_country,
    normalize_identifier,
    normalize_text,
    parse_collection_field,
    parse_identifier_collection,
)
from .helpers import (
    SEVERE_CONFLICT_LABELS,
    first_match,
    preview_values,
    score_from_bins,
    sigmoid,
    unique_values,
)
from .names import (
    best_initials_pair,
    compose_full_name,
    core_surname_tokens_from_values,
    count_shared_initials,
    full_given_names_conflict,
    full_given_tokens,
    given_name_compatible,
    incompatible_full_given_names,
    initials_conflict,
    normalize_person_name,
    surname_compatible,
)

__all__ = [
    "SEVERE_CONFLICT_LABELS",
    "best_initials_pair",
    "canonical_first_name",
    "compose_full_name",
    "core_surname_tokens_from_values",
    "count_shared_initials",
    "extract_publication_field_values",
    "first_match",
    "full_given_names_conflict",
    "full_given_tokens",
    "given_name_compatible",
    "incompatible_full_given_names",
    "initials_conflict",
    "normalize_country",
    "normalize_identifier",
    "normalize_person_name",
    "normalize_text",
    "parse_collection_field",
    "parse_identifier_collection",
    "preview_values",
    "score_from_bins",
    "sigmoid",
    "surname_compatible",
    "unique_values",
]
