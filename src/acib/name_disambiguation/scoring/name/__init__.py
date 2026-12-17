# Copyright © 2026 TU Wien

"""Public entry points for name evidence in author disambiguation."""

from .composition import (
    score_gender_evidence,
    score_name_evidence,
)
from .forms import (
    AuthorNames,
    build_author_names,
    find_transposed_name_pair,
    name_value_compatible,
    variant_names,
)
from .given_names import (
    initial_only_given_name_match,
    initial_only_given_name_pair,
    initial_only_later_given_initial_match,
    initial_only_later_given_initial_pair,
    score_given_name_evidence,
)
from .initials import score_initial_evidence
from .surnames import (
    score_shortened_primary_surname,
    score_surname_evidence,
)

__all__ = [
    "AuthorNames",
    "build_author_names",
    "find_transposed_name_pair",
    "initial_only_given_name_match",
    "initial_only_given_name_pair",
    "initial_only_later_given_initial_match",
    "initial_only_later_given_initial_pair",
    "name_value_compatible",
    "score_gender_evidence",
    "score_given_name_evidence",
    "score_initial_evidence",
    "score_name_evidence",
    "score_shortened_primary_surname",
    "score_surname_evidence",
    "variant_names",
]
