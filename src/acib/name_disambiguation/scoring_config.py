# Copyright © 2026 TU Wien

"""Configuration for pair-scoring weights and decision rules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from math import isfinite

from .constants import TEMPORAL_HARD_GAP_YEARS

DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR = True
INITIAL_ONLY_ANCHOR_RULE_KEY = "require_strong_anchor_for_initial_only_given_name_match"
MAX_PUBLICATION_GAP_YEARS_KEY = "max_publication_gap_years"
SCORING_RULE_KEYS = frozenset({INITIAL_ONLY_ANCHOR_RULE_KEY, MAX_PUBLICATION_GAP_YEARS_KEY})


@dataclass(frozen=True, slots=True)
class PairScoringRules:
    """Resolved safeguards from the disambiguation scoring profile."""

    require_initial_only_anchor: bool = DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR
    max_publication_gap_years: int = TEMPORAL_HARD_GAP_YEARS


def parse_pair_scoring_rules(values: Mapping[str, object]) -> PairScoringRules:
    """Load optional merge safeguards from the scoring profile.

    :param values: Contents of the scoring profile's ``[rules]`` table.
    :return: Resolved safeguards, with the established defaults for omitted rules.
    :raises ValueError: If a rule is unknown or the gap limit is invalid.
    :raises TypeError: If the initial-only anchor rule is not a boolean.
    """
    if unknown := values.keys() - SCORING_RULE_KEYS:
        raise ValueError(f"Unknown disambiguation scoring rules: {', '.join(sorted(unknown))}")
    anchor = values.get(INITIAL_ONLY_ANCHOR_RULE_KEY, DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR)
    if not isinstance(anchor, bool):
        raise TypeError(f"rules.{INITIAL_ONLY_ANCHOR_RULE_KEY} must be a TOML boolean")
    gap = values.get(MAX_PUBLICATION_GAP_YEARS_KEY, TEMPORAL_HARD_GAP_YEARS)
    return PairScoringRules(anchor, validate_max_publication_gap_years(gap))


def validate_max_publication_gap_years(value: object) -> int:
    """Validate the inclusive upper bound for a newly introduced publication gap.

    :param value: Configured year limit.
    :return: Valid year limit.
    :raises ValueError: If the limit is not a positive integer.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"rules.{MAX_PUBLICATION_GAP_YEARS_KEY} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class PairScoringWeights:
    """Define default scoring weights and overridable profile fields.

    Citation bins are ordered by count: one through four, then five or more.
    Fixed zero-weight diagnostics and decision rules do not belong to this model.
    """

    orcid_match: float = 100.0
    orcid_conflict: float = -100.0
    email_exact: float = 100.0
    given_gender_conflict: float = -100.0
    surname_conflict: float = -100.0
    shortened_primary_surname: float = -3.0
    common_first_name: float = 3.0
    common_first_name_one_extra_initial: float = 2.0
    uncommon_first_name: float = 6.0
    given_conflict_initial_overlap: float = -3.0
    given_conflict_initials_conflict: float = -15.0
    given_conflict_blocker_penalty: float = -25.0
    preferred_given_name_conflict: float = -15.0
    shared_initials_one_exact_surname: float = 1.0
    shared_initials_two: float = 5.0
    shared_initials_more_than_two: float = 10.0
    initials_conflict: float = -10.0
    current_affiliation_id_match: float = 4.0
    shared_coauthors_one: float = 4.0
    shared_coauthors_two: float = 7.0
    shared_coauthors_three_or_more: float = 10.0
    grant_number_match: float = 10.0
    publication_address_match: float = 2.0
    specific_asjc_overlap: float = 3.0
    parent_asjc_overlap: float = 1.5
    journal_match: float = 6.0
    self_citation: float = 10.0
    bibliographic_coupling: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 10.0)
    co_citation: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0, 6.0)
    exact_transposed_name_match: float = 0.0


DEFAULT_PAIR_SCORING_WEIGHTS = PairScoringWeights()


def parse_pair_scoring_weights(values: Mapping[str, object]) -> PairScoringWeights:
    """Load optional weight overrides without changing evidence polarity.

    :param values: Contents of the scoring profile's ``[weights]`` table.
    :return: Profile weights with defaults for omitted keys.
    :raises ValueError: If a name, weight, or citation bin is invalid.
    """
    defaults = DEFAULT_PAIR_SCORING_WEIGHTS
    unknown = values.keys() - {field.name for field in fields(defaults)}
    if unknown:
        raise ValueError(f"Unknown disambiguation scoring weights: {', '.join(sorted(unknown))}")

    overrides: dict[str, float | tuple[float, ...]] = {}
    for key, value in values.items():
        default = getattr(defaults, key)
        if isinstance(default, tuple):
            if not isinstance(value, list) or len(value) != len(default):
                raise ValueError(f"weights.{key} must have five positive score bins")
            overrides[key] = tuple(_parse_weight(key, item, negative=False) for item in value)
        else:
            overrides[key] = _parse_weight(
                key,
                value,
                negative=default < 0,
                allow_zero=default == 0 or key == "shared_initials_one_exact_surname",
            )
    # Field names and each field's runtime type were checked above.
    return replace(defaults, **overrides)  # type: ignore[arg-type]


def _parse_weight(key: str, value: object, *, negative: bool, allow_zero: bool = False) -> float:
    direction = "negative" if negative else "nonnegative" if allow_zero else "positive"
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or (value >= 0 if negative else value < 0 or (value == 0 and not allow_zero))
    ):
        raise ValueError(f"weights.{key} must be a finite {direction} number")
    return float(value)
