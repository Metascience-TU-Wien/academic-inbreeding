# Copyright © 2026 TU Wien

"""Compose name evidence in its scoring order and resolve overlapping signals."""

from __future__ import annotations

from dataclasses import replace

from acib.name_disambiguation.constants import (
    EXACT_TRANSPOSED_NAME_MATCH_LABEL,
    GIVEN_NAME_VARIANT_MATCH_LABEL,
    INITIALS_CONFLICT_LABEL,
    PREFERRED_GIVEN_NAME_CONFLICT_LABEL,
    PREFERRED_GIVEN_NAME_INITIAL_OVERLAP_LABEL,
    SHARED_INITIALS_ONE_LABEL,
    SHARED_INITIALS_TWO_LABEL,
    TRANSPOSED_NAME_FIELDS_LABEL,
)
from acib.name_disambiguation.gender import (
    combine_gender_evidence,
    genders_conflict,
    infer_gender_from_given_name,
)
from acib.name_disambiguation.models import ScoreComponent
from acib.name_disambiguation.name_alignment import PreferredNameAlignment
from acib.name_disambiguation.parsing import initials_from_given_name
from acib.name_disambiguation.scoring.context import (
    ScoringContext,
    pair_scoring_weights,
)
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    PairScoringWeights,
)

from .forms import (
    AuthorNames,
    _is_exact_name_field_swap,
    _ordered_given_tokens,
    find_transposed_name_pair,
)
from .given_names import (
    _score_preferred_given_name_conflict,
    score_given_name_evidence,
)
from .initials import score_initial_evidence
from .surnames import score_surname_evidence

_PREFERRED_SURNAME_ALIGNMENT_LABEL = "preferred_surname_field_alignment"


def score_name_evidence(
    left: AuthorNames,
    right: AuthorNames,
    *,
    context: ScoringContext | None = None,
    structured_given_names: tuple[str, str] | None = None,
    preferred_surnames: tuple[str, str] | None = None,
    preferred_given_names: tuple[str, str] | None = None,
    preferred_alignment: PreferredNameAlignment | None = None,
) -> list[ScoreComponent]:
    """Score surname, first-name, and initials evidence for a pair.

    :param left: Name forms for the first author.
    :param right: Name forms for the second author.
    :param context: Optional first-name frequency context.
    :param structured_given_names: Original normalized given names for the pair, if available.
    :param preferred_surnames: Both preferred surnames, when available.
    :param preferred_given_names: Both preferred given names, when available.
    :param preferred_alignment: Corroborated field alignment and its applicable scoring scope.
    :return: Ordered name-based score components.
    """
    components: list[ScoreComponent] = []
    transposed_pair = find_transposed_name_pair(left, right)
    if transposed_pair is not None:
        components.append(
            ScoreComponent(
                TRANSPOSED_NAME_FIELDS_LABEL,
                0.0,
                "surname/given-name fields appear to be swapped: "
                f"{transposed_pair[0]}, {transposed_pair[1]}"
                f" <-> {transposed_pair[1]}, {transposed_pair[0]}",
            )
        )
    weights = pair_scoring_weights(context)
    components.extend(
        score_surname_evidence(left, right, weights=weights, preferred_surnames=preferred_surnames)
    )
    components.extend(
        score_gender_evidence(left, right, transposed_pair=transposed_pair, weights=weights)
    )
    original_given_names = preferred_given_names or structured_given_names
    aligned_conflict = None
    if preferred_alignment is not None:
        first_given, second_given = sorted(preferred_alignment.given_names)
        aligned_conflict = _score_preferred_given_name_conflict(
            left, right, (first_given, second_given), None, weights
        )
    # Keep the original result for the existing evidence precedence and bonus suppression.
    preferred_component = _score_preferred_given_name_conflict(
        left, right, preferred_given_names, preferred_surnames, weights
    )
    spelled_name_decision = preferred_component is not None and preferred_component.label in (
        PREFERRED_GIVEN_NAME_CONFLICT_LABEL,
        PREFERRED_GIVEN_NAME_INITIAL_OVERLAP_LABEL,
    )
    if preferred_component is not None and spelled_name_decision:
        given_components = [preferred_component]
    else:
        given_components = score_given_name_evidence(
            left,
            right,
            context=context,
            transposed_pair=transposed_pair,
            structured_given_names=original_given_names,
            preferred_given_names=preferred_given_names,
        )
    components.extend(given_components)
    if (
        weights.exact_transposed_name_match > 0
        and not any(component.weight > 0 for component in given_components)
        and _is_exact_name_field_swap(
            preferred_surnames or (left.primary_surname, right.primary_surname),
            preferred_given_names or (left.primary_given_name, right.primary_given_name),
        )
    ):
        components.append(
            ScoreComponent(
                EXACT_TRANSPOSED_NAME_MATCH_LABEL,
                weights.exact_transposed_name_match,
                "exact cross-field match of spelled-out surname and given name",
            )
        )
    initial_components = score_initial_evidence(
        left,
        right,
        transposed_pair=transposed_pair,
        weights=weights,
        preferred_surnames=preferred_surnames,
    )
    if (
        preferred_alignment is not None
        or any(c.weight != 0 for c in given_components)
        or any(c.label == EXACT_TRANSPOSED_NAME_MATCH_LABEL for c in components)
    ):
        initial_components = [c for c in initial_components if c.label != SHARED_INITIALS_ONE_LABEL]
    if spelled_name_decision and preferred_given_names is not None:
        # Do not reward or penalize the same initials again.
        initial_components = [
            c
            for c in initial_components
            if c.label == INITIALS_CONFLICT_LABEL
            and not _initials_explained_by_given_names(left, right, preferred_given_names)
        ]
    elif preferred_component is not None:
        initial_components = [preferred_component]
    elif (
        original_given_names is not None
        and any(c.label == GIVEN_NAME_VARIANT_MATCH_LABEL for c in given_components)
        and _initials_explained_by_given_names(left, right, original_given_names)
    ):
        initial_components = [c for c in initial_components if c.label != INITIALS_CONFLICT_LABEL]
    components.extend(initial_components)
    if (
        preferred_alignment is not None
        and preferred_component is not None
        and (
            preferred_component.label
            in (PREFERRED_GIVEN_NAME_CONFLICT_LABEL, INITIALS_CONFLICT_LABEL)
        )
    ):
        # Replace only the original preferred-name conflict.
        components = [component for component in components if component is not preferred_component]
        if aligned_conflict is not None and aligned_conflict.label != (
            PREFERRED_GIVEN_NAME_INITIAL_OVERLAP_LABEL
        ):
            components.append(aligned_conflict)
        components.append(
            ScoreComponent(
                _PREFERRED_SURNAME_ALIGNMENT_LABEL,
                0.0,
                f"shifted preferred surname token '{preferred_alignment.shifted_token}'; "
                f"source: {preferred_alignment.source}",
            )
        )
    if (
        preferred_alignment is not None
        and preferred_alignment.crossed_fields
        and aligned_conflict is None
        and not any(component.weight > 0 for component in given_components)
        and not any(component.weight > 0 for component in initial_components)
        and not any(c.label == EXACT_TRANSPOSED_NAME_MATCH_LABEL for c in components)
    ):
        left_given, right_given = preferred_alignment.given_names
        aligned_initials = score_initial_evidence(
            replace(left, initials=(initials_from_given_name(left_given),)),
            replace(right, initials=(initials_from_given_name(right_given),)),
            weights=weights,
        )
        components.extend(c for c in aligned_initials if c.label == SHARED_INITIALS_TWO_LABEL)
    return components


def _initials_explained_by_given_names(
    left: AuthorNames, right: AuthorNames, given_names: tuple[str, str]
) -> bool:
    """Check that the initials contain no evidence beyond the listed name forms.

    :param left: First profile's name forms.
    :param right: Second profile's name forms.
    :param given_names: Structured names accepted as a listed variant pair.
    :return: Whether every available initial is explained by its profile's given name.
    """
    return all(
        set(value.upper()) <= {token[0].upper() for token in _ordered_given_tokens(name)}
        for initials, name in ((left.initials, given_names[0]), (right.initials, given_names[1]))
        for value in initials
    )


def score_gender_evidence(
    left: AuthorNames,
    right: AuthorNames,
    *,
    transposed_pair: tuple[str, str] | None = None,
    weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS,
) -> list[ScoreComponent]:
    """Return a hard conflict when confidently inferred genders disagree.

    :param left: Name forms for the first author.
    :param right: Name forms for the second author.
    :param transposed_pair: Detected swapped surname/given-name pair, if any.
    :param weights: Numeric weights for pair evidence.
    :return: Gender conflict evidence, or an empty list.
    """
    if transposed_pair is not None:
        return []

    left_gender = combine_gender_evidence(
        infer_gender_from_given_name(given_name) for given_name in left.gender_given_names
    )
    right_gender = combine_gender_evidence(
        infer_gender_from_given_name(given_name) for given_name in right.gender_given_names
    )
    if not genders_conflict(left_gender, right_gender):
        return []

    return [
        ScoreComponent(
            "given_gender_conflict",
            weights.given_gender_conflict,
            "high-confidence given-name gender conflict: "
            f"{left_gender.source_name}={left_gender.gender} ~ "
            f"{right_gender.source_name}={right_gender.gender}",
        )
    ]
