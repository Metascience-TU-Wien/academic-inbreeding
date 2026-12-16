# Copyright © 2026 TU Wien

"""Stage-independent person-name normalization and compatibility rules."""

from . import compatibility as _compatibility, compound as _compound
from .compatibility import (
    expand_given_name_variants,
    given_name_compatible,
    incompatible_full_given_names,
    normalize_given_tokens,
    split_fused_given_name,
    surname_compatible,
    surname_match_keys,
    unmatched_name_tokens,
)
from .compound import compound_match
from .normalization import (
    given_tokens,
    normalize_person_name,
    split_name,
    surname_tokens,
)

# Keep the existing private entry points used by Matching tests and Disambiguation.
_GIVEN_NAME_ALIASES = _compatibility._GIVEN_NAME_ALIASES
_p4_full_given_names_compatible = _compound._p4_full_given_names_compatible

__all__ = [
    "compound_match",
    "expand_given_name_variants",
    "given_name_compatible",
    "given_tokens",
    "incompatible_full_given_names",
    "normalize_given_tokens",
    "normalize_person_name",
    "split_fused_given_name",
    "split_name",
    "surname_compatible",
    "surname_match_keys",
    "surname_tokens",
    "unmatched_name_tokens",
]
