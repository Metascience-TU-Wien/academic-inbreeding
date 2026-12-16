# Copyright © 2026 TU Wien

"""Score independent initials evidence."""

from __future__ import annotations

from acib.name_disambiguation.constants import (
    INITIALS_CONFLICT_LABEL,
    SHARED_INITIALS_ONE_LABEL,
    SHARED_INITIALS_TWO_LABEL,
)
from acib.name_disambiguation.models import ScoreComponent
from acib.name_disambiguation.scoring.common import (
    best_initials_pair,
    count_shared_initials,
    initials_conflict,
)
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    PairScoringWeights,
)

from .forms import (
    AuthorNames,
    _ordered_given_tokens,
)


def score_initial_evidence(
    left: AuthorNames,
    right: AuthorNames,
    *,
    transposed_pair: tuple[str, str] | None = None,
    weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS,
    preferred_surnames: tuple[str, str] | None = None,
) -> list[ScoreComponent]:
    """Score shared initials while respecting transposed-name evidence.

    :param left: Name forms for the first author.
    :param right: Name forms for the second author.
    :param transposed_pair: Detected swapped surname/given-name pair, if any.
    :param weights: Numeric weights for pair evidence.
    :param preferred_surnames: Canonical preferred surnames when both are available.
    :return: Initial-match or conflict components.
    """
    if not left.initials or not right.initials:
        return []

    best_pair = best_initials_pair(left.initials, right.initials)
    if best_pair is None:
        return []

    shared_count = count_shared_initials(best_pair[0], best_pair[1])
    if shared_count > 2:
        return [
            ScoreComponent(
                "shared_initials_gt2",
                weights.shared_initials_more_than_two,
                f"more than two shared initials: {best_pair[0]} ~ {best_pair[1]}",
            )
        ]
    if shared_count == 2:
        return [
            ScoreComponent(
                SHARED_INITIALS_TWO_LABEL,
                weights.shared_initials_two,
                f"two shared initials: {best_pair[0]} ~ {best_pair[1]}",
            )
        ]
    if initials_conflict(left.initials, right.initials):
        if transposed_pair is not None:
            return []
        return [
            ScoreComponent(
                INITIALS_CONFLICT_LABEL, weights.initials_conflict, "conflicting initials"
            )
        ]
    left_surname, right_surname = preferred_surnames or (
        left.primary_surname,
        right.primary_surname,
    )
    initial = best_pair[0]
    primary_given_tokens = [
        _ordered_given_tokens(name) for name in (left.primary_given_name, right.primary_given_name)
    ]
    if (
        weights.shared_initials_one_exact_surname > 0
        and transposed_pair is None
        and left_surname
        and left_surname == right_surname
        and len(initial) == 1
        and initial.isalpha()
        and left.initials == right.initials == (initial,)
        and [initial.casefold()] in primary_given_tokens
        and all(
            len(tokens) == 1 and tokens[0].isalpha() and tokens[0].startswith(initial.casefold())
            for tokens in primary_given_tokens
        )
    ):
        return [
            ScoreComponent(
                SHARED_INITIALS_ONE_LABEL,
                weights.shared_initials_one_exact_surname,
                f"matching single initial {initial} and exact normalized surname {left_surname}",
            )
        ]
    return []
