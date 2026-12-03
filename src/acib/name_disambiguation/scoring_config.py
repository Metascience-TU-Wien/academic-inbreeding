# Copyright © 2026 TU Wien

"""Configuration for pair-scoring weights and decision rules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from math import isfinite

DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR = True
INITIAL_ONLY_ANCHOR_RULE_KEY = "require_strong_anchor_for_initial_only_given_name_match"


def parse_initial_only_anchor_rule(values: Mapping[str, object]) -> bool:
    """Load the optional merge safeguard for a single given-name initial.

    :param values: Contents of the scoring profile's ``[rules]`` table.
    :return: Whether an initial-only given-name match requires a strong anchor.
    :raises ValueError: If a rule is unknown.
    :raises TypeError: If the setting is not a boolean.
    """
    key = INITIAL_ONLY_ANCHOR_RULE_KEY
    if unknown := values.keys() - {key}:
        raise ValueError(f"Unknown disambiguation scoring rules: {', '.join(sorted(unknown))}")
    value = values.get(key, DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR)
    if not isinstance(value, bool):
        raise TypeError(f"rules.{key} must be a TOML boolean")
    return value


@dataclass(frozen=True, slots=True)
class PairScoringWeights:
    """Keep the original scoring weights for callers without a scoring profile.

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
    :return: Profile weights with original defaults for omitted keys.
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
                key, value, negative=default < 0, allow_zero=default == 0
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
