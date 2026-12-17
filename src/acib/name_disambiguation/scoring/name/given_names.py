# Copyright © 2026 TU Wien

"""Score given-name evidence and align preferred given-name fields."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from acib.common.names import (
    surname_tokens,
    unmatched_name_tokens,
)
from acib.name_disambiguation.constants import (
    GIVEN_CONFLICT_INITIAL_OVERLAP_LABEL,
    GIVEN_NAME_VARIANT_MATCH_LABEL,
    INITIALS_CONFLICT_LABEL,
    PREFERRED_GIVEN_NAME_CONFLICT_LABEL,
    PREFERRED_GIVEN_NAME_INITIAL_OVERLAP_LABEL,
)
from acib.name_disambiguation.models import ScoreComponent
from acib.name_disambiguation.scoring.common import (
    canonical_first_name,
    first_match,
    full_given_names_conflict,
    full_given_tokens,
    given_name_compatible,
    initials_conflict,
)
from acib.name_disambiguation.scoring.context import (
    ScoringContext,
    is_general_first_name,
    pair_scoring_weights,
)
from acib.name_disambiguation.scoring_config import PairScoringWeights

from .forms import (
    AuthorNames,
    _ordered_given_tokens,
    find_transposed_name_pair,
)

_ENABLE_GIVEN_NAME_CONFLICT_BLOCKER = False
_GIVEN_NAME_VARIANTS = frozenset({frozenset({"hans", "johann"}), frozenset({"bernd", "bernhard"})})


def _has_one_sided_additional_initial(
    structured_given_names: tuple[str, str] | None, shared_name: str
) -> bool:
    """Check whether exactly one structured form adds an initial to the shared name.

    :param structured_given_names: Original normalized given names for the pair, if available.
    :param shared_name: Token selected by the existing shared first-name rule.
    :return: Whether one form is the shared given name and the other adds one initial.
    """
    if structured_given_names is None:
        return False
    shorter, longer = sorted((name.split() for name in structured_given_names), key=len)
    return (
        len(shorter) == 1
        and len(longer) == 2
        and shorter[0] == longer[0]
        and len(shorter[0]) > 1
        and len(longer[1]) == 1
        and longer[1].isalpha()
        and canonical_first_name(shorter[0]) == canonical_first_name(shared_name)
    )


def _preferred_token_compatible(left: str, right: str) -> bool:
    if len(left) == 1 or len(right) == 1:
        return left == right or given_name_compatible(left, right)
    return left == right or frozenset({left, right}) in _GIVEN_NAME_VARIANTS


def _same_spelled_name_components(
    left: str,
    right: str,
    *,
    compatible: Callable[[str, str], bool] = _preferred_token_compatible,
) -> bool:
    """Require a complete alignment of two spelled-out name fields.

    :param left: First normalized name field.
    :param right: Second normalized name field.
    :param compatible: Token comparison used for this alignment.
    :return: Whether every token on both sides aligns.
    """
    left_tokens, right_tokens = map(_ordered_given_tokens, (left, right))
    if not left_tokens or not all(
        len(token) > 1 and token.isalpha() for token in left_tokens + right_tokens
    ):
        return False
    return not any(unmatched_name_tokens(left_tokens, right_tokens, compatible=compatible))


def _spelled_tokens_share_initial(left: str, right: str) -> bool:
    return len(left) > 1 and len(right) > 1 and left[0] == right[0]


def _crossed_preferred_given_names(
    given_names: tuple[str, str], surnames: tuple[str, str]
) -> tuple[str, str] | None:
    """Orient preferred given names using corroborated crossed fields.

    An exact crossed surname takes precedence. A shortened compound surname
    supports a swap only with a matching full given name and single initial.

    :param given_names: Preferred given-name fields from the two profiles.
    :param surnames: Preferred surname fields from the two profiles.
    :return: Given-name fields in profile order for the crossed orientation, if found.
    """
    left_given, right_given = given_names
    left_surname, right_surname = surnames
    if left_surname == right_surname:
        return None
    if left_surname == right_given:
        return left_given, right_surname
    if right_surname == left_given:
        return left_surname, right_given

    orientations = []
    for surname_a, surname_b, crossed in (
        (left_surname, right_given, (left_given, right_surname)),
        (right_surname, left_given, (left_surname, right_given)),
    ):
        short_surname, long_surname = sorted(
            (surname_tokens(surname_a), surname_tokens(surname_b)), key=len
        )
        initial, full_name = sorted(crossed, key=len)
        if (
            short_surname
            and short_surname < long_surname
            and all(len(token) > 1 and token.isalpha() for token in long_surname)
            and len(initial) == 1
            and full_name.isalpha()
            and len(full_name) > 1
            and full_name.startswith(initial)
        ):
            orientations.append(crossed)
    return orientations[0] if len(orientations) == 1 else None


def _preferred_swap_initial_overlap(crossed_given: tuple[str, str]) -> ScoreComponent | None:
    """Recognize matching initials across an already anchored crossed surname.

    :param crossed_given: Preferred given-name fields in the crossed orientation.
    :return: Neutral initials evidence for a complete crossed alignment, if found.
    """
    if not _same_spelled_name_components(
        *crossed_given,
        compatible=lambda a, b: _preferred_token_compatible(a, b)
        or _spelled_tokens_share_initial(a, b),
    ):
        return None
    return ScoreComponent(
        PREFERRED_GIVEN_NAME_INITIAL_OVERLAP_LABEL,
        0.0,
        "same initials in spelled-out preferred given names after field swap: "
        + " ~ ".join(crossed_given),
    )


def _score_preferred_given_name_conflict(
    left: AuthorNames,
    right: AuthorNames,
    given_names: tuple[str, str] | None,
    surnames: tuple[str, str] | None,
    weights: PairScoringWeights,
) -> ScoreComponent | None:
    """Compare initials of unmatched spelled-out preferred-name components.

    :param left: First profile's name forms.
    :param right: Second profile's name forms.
    :param given_names: Preferred given-name fields from the two profiles.
    :param surnames: Preferred surname fields for checking a supported swap.
    :param weights: Configured pair evidence weights.
    :return: One conflict or a neutral spelled-name initials diagnostic, if supported.
    """
    if given_names is None:
        return None
    if (
        surnames is not None
        and find_transposed_name_pair(
            replace(left, surnames=(surnames[0],), given_names=(given_names[0],)),
            replace(right, surnames=(surnames[1],), given_names=(given_names[1],)),
            compatible=_same_spelled_name_components,
        )
        is not None
    ):
        return None

    crossed_given = _crossed_preferred_given_names(given_names, surnames) if surnames else None
    if crossed_given is not None:
        crossed_left, crossed_right = (
            [token for token in _ordered_given_tokens(name) if token.isalpha()]
            for name in crossed_given
        )
        if any(
            (len(a) > 1 or len(b) > 1) and _preferred_token_compatible(a, b)
            for a in crossed_left
            for b in crossed_right
        ):
            # A corroborated crossed surname and given name support the swap.
            # Score any remaining disagreement in the crossed orientation.
            given_names = crossed_given
            crossed_given = None

    tokens_left, tokens_right = (
        [token for token in _ordered_given_tokens(name) if token.isalpha()] for name in given_names
    )
    if not tokens_left or not tokens_right:
        return None
    remaining = unmatched_name_tokens(
        tokens_left, tokens_right, compatible=_preferred_token_compatible
    )
    if not all(remaining):
        return None
    if all(any(len(token) > 1 for token in side) for side in remaining):
        # An alternative alignment may cover all spelled names on one side,
        # especially when several names share an initial.
        full_names_can_align = any(
            not unmatched_name_tokens(
                [token for token in source if len(token) > 1],
                target,
                compatible=_preferred_token_compatible,
            )[0]
            for source, target in ((tokens_left, tokens_right), (tokens_right, tokens_left))
        )
        if full_names_can_align:
            return None
        if crossed_given is not None:
            swap_overlap = _preferred_swap_initial_overlap(crossed_given)
            if swap_overlap is not None:
                return swap_overlap
        after_initial_alignment = unmatched_name_tokens(
            *remaining, compatible=_spelled_tokens_share_initial
        )
        if all(any(len(token) > 1 for token in side) for side in after_initial_alignment):
            return ScoreComponent(
                PREFERRED_GIVEN_NAME_CONFLICT_LABEL,
                weights.preferred_given_name_conflict,
                "different initials in spelled-out preferred given names after alignment: "
                + " ~ ".join(" ".join(side) for side in after_initial_alignment),
            )
        abbreviation_conflict = _score_residual_initials(after_initial_alignment, weights)
        if abbreviation_conflict is not None:
            return abbreviation_conflict
        return ScoreComponent(
            PREFERRED_GIVEN_NAME_INITIAL_OVERLAP_LABEL,
            0.0,
            "same initials in spelled-out preferred given names after alignment: "
            + " ~ ".join(" ".join(side) for side in remaining),
        )
    return _score_residual_initials(remaining, weights)


def _score_residual_initials(
    remaining: tuple[list[str], list[str]], weights: PairScoringWeights
) -> ScoreComponent | None:
    """Use the existing initial-conflict weight for unresolved abbreviations.

    :param remaining: Tokens not accounted for by the preferred-name alignment.
    :param weights: Configured scoring weights.
    :return: Initials conflict when the residual initials disagree.
    """
    if not all(remaining):
        return None
    residual_initials = tuple("".join(token[0] for token in side) for side in remaining)
    if initials_conflict(residual_initials[:1], residual_initials[1:]):
        return ScoreComponent(
            INITIALS_CONFLICT_LABEL,
            weights.initials_conflict,
            "conflicting initials after preferred given-name alignment: "
            + " ~ ".join(value.upper() for value in residual_initials),
        )
    return None


def score_given_name_evidence(
    left: AuthorNames,
    right: AuthorNames,
    *,
    context: ScoringContext | None = None,
    transposed_pair: tuple[str, str] | None = None,
    structured_given_names: tuple[str, str] | None = None,
    preferred_given_names: tuple[str, str] | None = None,
) -> list[ScoreComponent]:
    """Score shared, conflicting, or initial-only given-name evidence.

    :param left: Name forms for the first author.
    :param right: Name forms for the second author.
    :param context: Optional first-name frequency context.
    :param transposed_pair: Detected swapped surname/given-name pair, if any.
    :param structured_given_names: Original normalized given names for the pair, if available.
    :param preferred_given_names: Preferred full names from the matching artifact, if available.
    :return: Given-name score components.
    """
    left_given, right_given = left.given_names, right.given_names
    if preferred_given_names is not None:
        left_given, right_given = (preferred_given_names[0],), (preferred_given_names[1],)
    if not left_given or not right_given:
        return []

    components: list[ScoreComponent] = []
    weights = pair_scoring_weights(context)
    shared_first_names = sorted(full_given_tokens(left_given) & full_given_tokens(right_given))

    if shared_first_names:
        shared_name = shared_first_names[0]
        is_general = is_general_first_name(shared_name, context)
        weight = weights.common_first_name if is_general else weights.uncommon_first_name
        if is_general and _has_one_sided_additional_initial(structured_given_names, shared_name):
            weight = weights.common_first_name_one_extra_initial
        components.append(
            ScoreComponent(
                "shared_first_name_general" if is_general else "shared_first_name_nongeneral",
                weight,
                f"shared first-name evidence: {shared_name}",
            )
        )
        return components

    if full_given_names_conflict(left_given, right_given):
        if transposed_pair is not None:
            return []
        if (
            structured_given_names is not None
            and frozenset(structured_given_names) in _GIVEN_NAME_VARIANTS
        ):
            return [
                ScoreComponent(
                    GIVEN_NAME_VARIANT_MATCH_LABEL,
                    0.0,
                    "listed given-name variants: " + " ~ ".join(structured_given_names),
                )
            ]
        if preferred_given_names is not None:
            return []
        if initials_conflict(left.initials, right.initials):
            return [
                ScoreComponent(
                    "given_conflict_with_initials_conflict",
                    weights.given_conflict_initials_conflict,
                    "fully spelled given names are incompatible and initials do not overlap",
                )
            ]
        if not _ENABLE_GIVEN_NAME_CONFLICT_BLOCKER:
            return [
                ScoreComponent(
                    GIVEN_CONFLICT_INITIAL_OVERLAP_LABEL,
                    weights.given_conflict_initial_overlap,
                    "fully spelled given names are incompatible but initials overlap",
                )
            ]
        return [
            ScoreComponent(
                "given_conflict_with_initials_conflict",
                weights.given_conflict_blocker_penalty,
                "fully spelled given names are incompatible after normalization",
            )
        ]

    direct_match = first_match(
        left_given,
        right_given,
        predicate=lambda left_name, right_name: given_name_compatible(left_name, right_name),
    )
    if direct_match:
        risky_pair = initial_only_later_given_initial_pair(left_given, right_given)
        safe_match = first_match(
            left_given,
            right_given,
            predicate=lambda left_name, right_name: (
                given_name_compatible(left_name, right_name)
                and not initial_only_given_name_match(left_name, right_name)
                and not initial_only_later_given_initial_match(left_name, right_name)
            ),
        )
        if risky_pair is not None and safe_match is None:
            return [
                ScoreComponent(
                    "initial_only_later_given_initial",
                    0.0,
                    "initial-only given name matches only a later given-name initial: "
                    f"{risky_pair[0]} ~ {risky_pair[1]}",
                )
            ]
        initial_only_pair = initial_only_given_name_pair(left_given, right_given)
        if initial_only_pair is not None and safe_match is None:
            return [
                ScoreComponent(
                    "given_compatible",
                    0.0,
                    f"given names are compatible: {direct_match[0]} ~ {direct_match[1]}",
                ),
                ScoreComponent(
                    "initial_only_given_name_match",
                    0.0,
                    "initial-only given name matches a fully spelled given name: "
                    f"{initial_only_pair[0]} ~ {initial_only_pair[1]}",
                ),
            ]
        return [
            ScoreComponent(
                "given_compatible",
                0.0,
                f"given names are compatible: {direct_match[0]} ~ {direct_match[1]}",
            )
        ]
    return []


def initial_only_given_name_pair(
    left_values: tuple[str, ...],
    right_values: tuple[str, ...],
) -> tuple[str, str] | None:
    """Find a pair where an initial-only form matches a full given name.

    :param left_values: Given-name variants from the first author.
    :param right_values: Given-name variants from the second author.
    :return: First matching pair, or ``None``.
    """
    return first_match(
        left_values,
        right_values,
        predicate=initial_only_given_name_match,
    )


def initial_only_given_name_match(left_name: str, right_name: str) -> bool:
    """Check symmetric initial-only compatibility between two given names.

    :param left_name: First given-name form.
    :param right_name: Second given-name form.
    :return: Whether one name consists of initials matching the other's initials.
    """
    return _initial_only_given_name_match(
        initial_only_name=left_name,
        full_name=right_name,
    ) or _initial_only_given_name_match(
        initial_only_name=right_name,
        full_name=left_name,
    )


def _initial_only_given_name_match(*, initial_only_name: str, full_name: str) -> bool:
    """Match each initial token against the initials of full given-name tokens.

    :param initial_only_name: Name containing initial-only tokens.
    :param full_name: Name containing at least one fully spelled token.
    :return: Whether the initial set is covered by the full-name initials.
    """
    initial_tokens = _ordered_given_tokens(initial_only_name)
    full_tokens = _ordered_given_tokens(full_name)
    if not initial_tokens or not full_tokens:
        return False
    if not all(len(token) == 1 for token in initial_tokens):
        return False
    full_given_tokens = [token for token in full_tokens if len(token) > 1]
    if not full_given_tokens:
        return False
    return {token[0] for token in initial_tokens} <= {token[0] for token in full_given_tokens}


def initial_only_later_given_initial_pair(
    left_values: tuple[str, ...],
    right_values: tuple[str, ...],
) -> tuple[str, str] | None:
    """Find initial-only evidence matching a later, but not first, given name.

    :param left_values: Given-name variants from the first author.
    :param right_values: Given-name variants from the second author.
    :return: First risky pair, or ``None``.
    """
    return first_match(
        left_values,
        right_values,
        predicate=initial_only_later_given_initial_match,
    )


def initial_only_later_given_initial_match(left_name: str, right_name: str) -> bool:
    """Check symmetric initial-only-to-later-given-name compatibility.

    :param left_name: First given-name form.
    :param right_name: Second given-name form.
    :return: Whether an initial matches only a nonfirst full given name.
    """
    return _initial_only_later_given_initial_match(
        initial_only_name=left_name,
        full_name=right_name,
    ) or _initial_only_later_given_initial_match(
        initial_only_name=right_name,
        full_name=left_name,
    )


def _initial_only_later_given_initial_match(*, initial_only_name: str, full_name: str) -> bool:
    """Match an initial-only name to initials of later full-name tokens.

    :param initial_only_name: Name containing initial-only tokens.
    :param full_name: Name containing multiple fully spelled tokens.
    :return: Whether all initials match later tokens but not the first token.
    """
    initial_tokens = _ordered_given_tokens(initial_only_name)
    full_tokens = _ordered_given_tokens(full_name)
    if not initial_tokens or not full_tokens:
        return False
    if not all(len(token) == 1 for token in initial_tokens):
        return False

    full_given_tokens = [token for token in full_tokens if len(token) > 1]
    if len(full_given_tokens) < 2:
        return False

    initials = {token[0] for token in initial_tokens}
    first_initial = full_given_tokens[0][0]
    later_initials = {token[0] for token in full_given_tokens[1:]}
    return initials <= later_initials and first_initial not in initials
