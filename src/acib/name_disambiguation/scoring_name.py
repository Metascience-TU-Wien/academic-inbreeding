# Copyright © 2026 TU Wien

"""Name parsing and name-based evidence or conflict rules."""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from acib.common.names import surname_tokens, unmatched_name_tokens

from .constants import (
    EXACT_TRANSPOSED_NAME_MATCH_LABEL,
    GIVEN_CONFLICT_INITIAL_OVERLAP_LABEL,
    PREFERRED_GIVEN_NAME_CONFLICT_LABEL,
    SHORTENED_PRIMARY_SURNAME_LABEL,
    TRANSPOSED_NAME_FIELDS_LABEL,
)
from .gender import (
    combine_gender_evidence,
    genders_conflict,
    infer_gender_from_given_name,
)
from .models import AuthorRecord, NameVariant, ScoreComponent
from .name_alignment import PreferredNameAlignment
from .parsing import initials_from_given_name
from .scoring_common import (
    best_initials_pair,
    canonical_first_name,
    compose_full_name,
    core_surname_tokens_from_values,
    count_shared_initials,
    first_match,
    full_given_names_conflict,
    full_given_tokens,
    given_name_compatible,
    initials_conflict,
    preview_values,
    surname_compatible,
    unique_values,
)
from .scoring_config import DEFAULT_PAIR_SCORING_WEIGHTS, PairScoringWeights
from .scoring_context import ScoringContext, is_general_first_name, pair_scoring_weights
from .scoring_evidence import current_affiliations_for_scoring

_ENABLE_SURNAME_CONFLICT_BLOCKER = False
_ENABLE_GIVEN_NAME_CONFLICT_BLOCKER = False
_GIVEN_NAME_VARIANTS = frozenset({frozenset({"hans", "johann"}), frozenset({"bernd", "bernhard"})})
_GIVEN_NAME_VARIANT_MATCH_LABEL = "given_name_variant_match"
_INITIALS_CONFLICT_LABEL = "initials_conflict"
_SHARED_INITIALS_ONE_LABEL = "shared_initials_1_exact_surname"
_SHARED_INITIALS_TWO_LABEL = "shared_initials_2"
_PREFERRED_GIVEN_NAME_INITIAL_OVERLAP_LABEL = "preferred_given_name_initial_overlap"
_PREFERRED_SURNAME_ALIGNMENT_LABEL = "preferred_surname_field_alignment"


@dataclass(frozen=True, slots=True)
class AuthorNames:
    """Normalized primary and variant name forms used during pair scoring.

    :param primary_surname: First available canonical surname.
    :param primary_given_name: First available canonical given name.
    :param surnames: Unique surname variants.
    :param given_names: Unique given-name variants.
    :param gender_given_names: Names retained for gender inference.
    :param full_names: Composed surname-first names.
    :param initials: Unique normalized initials.
    :param indexed_names: Unique normalized indexed names.
    :param variant_indexed_names: Indexed names from variants only.
    """

    """Normalized primary and variant name forms used during pair scoring."""

    primary_surname: str
    primary_given_name: str
    surnames: tuple[str, ...]
    given_names: tuple[str, ...]
    gender_given_names: tuple[str, ...]
    full_names: tuple[str, ...]
    initials: tuple[str, ...]
    indexed_names: tuple[str, ...]
    variant_indexed_names: tuple[str, ...]


def build_author_names(author: AuthorRecord) -> AuthorNames:
    """Collect normalized primary and variant name forms for one author.

    :param author: Parsed author profile.
    :return: Distinct name forms used by each scoring rule.
    """
    name_pairs = unique_values(
        (surname, given_name)
        for surname, given_name in itertools.chain(
            [(author.canonical_surname, author.canonical_given_name)],
            (
                (variant.canonical_surname, variant.canonical_given_name)
                for variant in author.name_variants
            ),
        )
        if surname or given_name
    )

    primary_surname, primary_given_name = next(
        (name_pair for name_pair in name_pairs if name_pair[0] or name_pair[1]),
        ("", ""),
    )

    surnames = unique_values(surname for surname, _ in name_pairs if surname)
    given_names = unique_values(given_name for _, given_name in name_pairs if given_name)
    gender_given_names = unique_values(
        given_name
        for given_name in itertools.chain(
            [author.given_name, author.canonical_given_name],
            *(variant_names(variant) for variant in author.name_variants),
        )
        if given_name
    )
    full_names = unique_values(
        compose_full_name(surname, given_name) for surname, given_name in name_pairs
    )
    initials = unique_values(
        value
        for value in itertools.chain(
            [author.canonical_initials],
            (variant.canonical_initials for variant in author.name_variants),
        )
        if value
    )
    indexed_names = unique_values(
        value
        for value in [
            author.canonical_indexed_name,
            *(variant.canonical_indexed_name for variant in author.name_variants),
        ]
        if value
    )
    variant_indexed_names = unique_values(
        variant.canonical_indexed_name
        for variant in author.name_variants
        if variant.canonical_indexed_name
    )

    return AuthorNames(
        primary_surname=primary_surname,
        primary_given_name=primary_given_name,
        surnames=surnames,
        given_names=given_names,
        gender_given_names=gender_given_names,
        full_names=full_names,
        initials=initials,
        indexed_names=indexed_names,
        variant_indexed_names=variant_indexed_names,
    )


def variant_names(variant: NameVariant) -> tuple[str, str]:
    """Return the raw and normalized given name for one variant.

    :param variant: Parsed author-name variant.
    :return: Raw and canonical given-name values.
    """
    return variant.given_name, variant.canonical_given_name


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
        _PREFERRED_GIVEN_NAME_INITIAL_OVERLAP_LABEL,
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
        initial_components = [
            c for c in initial_components if c.label != _SHARED_INITIALS_ONE_LABEL
        ]
    if spelled_name_decision and preferred_given_names is not None:
        # Do not reward or penalize the same initials again.
        initial_components = [
            c
            for c in initial_components
            if c.label == _INITIALS_CONFLICT_LABEL
            and not _initials_explained_by_given_names(left, right, preferred_given_names)
        ]
    elif preferred_component is not None:
        initial_components = [preferred_component]
    elif (
        original_given_names is not None
        and any(c.label == _GIVEN_NAME_VARIANT_MATCH_LABEL for c in given_components)
        and _initials_explained_by_given_names(left, right, original_given_names)
    ):
        initial_components = [c for c in initial_components if c.label != _INITIALS_CONFLICT_LABEL]
    components.extend(initial_components)
    if (
        preferred_alignment is not None
        and preferred_component is not None
        and (
            preferred_component.label
            in (PREFERRED_GIVEN_NAME_CONFLICT_LABEL, _INITIALS_CONFLICT_LABEL)
        )
    ):
        # Replace only the original preferred-name conflict.
        components = [component for component in components if component is not preferred_component]
        if aligned_conflict is not None and aligned_conflict.label != (
            _PREFERRED_GIVEN_NAME_INITIAL_OVERLAP_LABEL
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
        components.extend(c for c in aligned_initials if c.label == _SHARED_INITIALS_TWO_LABEL)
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


def score_surname_evidence(
    left: AuthorNames,
    right: AuthorNames,
    *,
    weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS,
    preferred_surnames: tuple[str, str] | None = None,
) -> list[ScoreComponent]:
    """Compare preferred surnames and variants using legacy conflict settings.

    :param left: Name forms for the first author.
    :param right: Name forms for the second author.
    :param weights: Numeric weights for pair evidence.
    :param preferred_surnames: Both preferred surnames, when available.
    :return: Exact, compatible, overlapping, or conflicting surname evidence.
    """
    left_surnames, right_surnames = left.surnames, right.surnames
    if preferred_surnames is not None:
        left_preferred, right_preferred = preferred_surnames
        if left_preferred == right_preferred:
            return [ScoreComponent("surname_exact", 0.0, f"preferred surnames: {left_preferred}")]
        left_surnames = unique_values((left_preferred, *left_surnames))
        right_surnames = unique_values((right_preferred, *right_surnames))

    if not left_surnames or not right_surnames:
        return []

    shared_surnames = sorted(set(left_surnames) & set(right_surnames))
    if shared_surnames:
        if preferred_surnames is not None:
            return [
                ScoreComponent(
                    "surname_variant_exact",
                    0.0,
                    f"same surname variant: {preview_values(shared_surnames)}; "
                    f"different preferred surnames: {preferred_surnames[0]} "
                    f"<-> {preferred_surnames[1]}",
                )
            ]
        return [
            ScoreComponent(
                "surname_exact",
                0.0,
                f"exact normalized surname match: {preview_values(shared_surnames)}",
            )
        ]

    compatible_pair = first_match(left_surnames, right_surnames, predicate=surname_compatible)
    if compatible_pair:
        return [
            ScoreComponent(
                "surname_compatible",
                0.0,
                f"compatible surname structure: {compatible_pair[0]} ~ {compatible_pair[1]}",
            )
        ]

    shared_tokens = sorted(
        core_surname_tokens_from_values(left_surnames)
        & core_surname_tokens_from_values(right_surnames)
    )
    if shared_tokens:
        return [
            ScoreComponent(
                "surname_overlap",
                0.0,
                f"shared core surname token(s): {preview_values(shared_tokens)}",
            )
        ]

    if not _ENABLE_SURNAME_CONFLICT_BLOCKER:
        return [
            ScoreComponent(
                "surname_conflict",
                0.0,
                "surname conflict detected but blocker is disabled",
            )
        ]

    return [
        ScoreComponent(
            "surname_conflict",
            weights.surname_conflict,
            "no compatible surname evidence after normalization",
        )
    ]


def score_shortened_primary_surname(
    left: AuthorRecord, right: AuthorRecord, *, context: ScoringContext | None = None
) -> list[ScoreComponent]:
    """Penalize a strict subset of primary surname components once per pair.

    Prefer the producer's preferred surname only when both profiles have one.
    Otherwise keep the search-surname rule and its external-data exception.
    Ignore a single leading ``von`` when the rest of the surname is identical.
    Given names and other evidence are evaluated by their own scoring rules.
    A leading ``de`` alone is waived only for matching spelled-out given names
    and a shared current affiliation in the original Scopus profile links.

    :param left: First author profile.
    :param right: Second author profile.
    :param context: Optional structured profile names and publication evidence.
    :return: One penalty, a zero-weight explanation of a suppressed penalty, or no evidence.
    """
    use_preferred = bool(left.canonical_preferred_surname and right.canonical_preferred_surname)
    shortened = _shortened_surname_pair(
        left.canonical_preferred_surname if use_preferred else left.canonical_surname,
        right.canonical_preferred_surname if use_preferred else right.canonical_surname,
        left.canonical_given_name,
        right.canonical_given_name,
    )
    if shortened is None:
        return []

    left_name = context.structured_profile_names.get(left.author_id) if context else None
    right_name = context.structured_profile_names.get(right.author_id) if context else None
    if (
        not use_preferred
        and left_name
        and right_name
        and left_name.surname
        and left_name.surname == right_name.surname
    ):
        return [
            ScoreComponent(
                SHORTENED_PRIMARY_SURNAME_LABEL,
                0.0,
                f"no shortened surname penalty: identical original structured Scopus "
                f"surname '{left_name.surname}'",
            )
        ]

    shorter, longer = shortened
    if _differs_only_by_leading_particle(shorter, longer, "von"):
        return [
            ScoreComponent(
                SHORTENED_PRIMARY_SURNAME_LABEL,
                0.0,
                "no shortened surname penalty: only a leading 'von' differs",
            )
        ]
    if _differs_only_by_leading_particle(shorter, longer, "de") and _has_de_corroboration(
        left, right, context, use_preferred_surnames=use_preferred
    ):
        return [
            ScoreComponent(
                SHORTENED_PRIMARY_SURNAME_LABEL,
                0.0,
                "no shortened surname penalty: only a leading 'de' differs "
                "and spelled-out given names and original current Scopus affiliation IDs match",
            )
        ]
    source = "preferred Scopus surnames" if use_preferred else "matcher-derived names"
    return [
        ScoreComponent(
            SHORTENED_PRIMARY_SURNAME_LABEL,
            pair_scoring_weights(context).shortened_primary_surname,
            f"primary surname '{shorter}' contains only part of '{longer}' ({source})",
        )
    ]


def _differs_only_by_leading_particle(shorter: str, longer: str, particle: str) -> bool:
    return (
        longer == f"{particle} {shorter}"
        and not shorter.startswith(f"{particle} ")
        and bool(core_surname_tokens_from_values((shorter,)))
    )


def _same_spelled_given_names(left_tokens: list[str], right_tokens: list[str]) -> bool:
    return (
        bool(left_tokens)
        and left_tokens == right_tokens
        and all(len(token) > 1 and token.isalpha() for token in left_tokens)
    )


def _has_de_corroboration(
    left: AuthorRecord,
    right: AuthorRecord,
    context: ScoringContext | None,
    *,
    use_preferred_surnames: bool,
) -> bool:
    """Require full-name evidence and original direct affiliation links for ``de``.

    :param left: First author profile.
    :param right: Second author profile.
    :param context: Optional original current Scopus affiliation index.
    :param use_preferred_surnames: Whether both preferred surnames supplied the comparison.
    :return: Whether the direct affiliation and name evidence corroborate the difference.
    """
    if context is None or context.current_affiliations is None:
        return False
    if not use_preferred_surnames and any(
        profile.canonical_preferred_surname
        and profile.canonical_preferred_surname != profile.canonical_surname
        for profile in (left, right)
    ):
        return False
    return _same_spelled_given_names(
        _ordered_given_tokens(left.canonical_preferred_given_name or left.canonical_given_name),
        _ordered_given_tokens(right.canonical_preferred_given_name or right.canonical_given_name),
    ) and _shares_direct_current_affiliation(left, right, context)


def _shares_direct_current_affiliation(
    left: AuthorRecord, right: AuthorRecord, context: ScoringContext | None
) -> bool:
    return bool(
        current_affiliations_for_scoring(left, context).direct
        & current_affiliations_for_scoring(right, context).direct
    )


def _shortened_surname_pair(
    left_surname: str, right_surname: str, left_given: str, right_given: str
) -> tuple[str, str] | None:
    """Order a strict surname subset after excluding fused names and exact swaps.

    :param left_surname: First canonical surname.
    :param right_surname: Second canonical surname.
    :param left_given: First canonical given name from the same source.
    :param right_given: Second canonical given name from the same source.
    :return: Shorter and longer surname, or no qualifying subset.
    """
    left_surname = " ".join(left_surname.split())
    right_surname = " ".join(right_surname.split())
    if not left_surname or not right_surname:
        return None
    if left_surname.replace(" ", "") == right_surname.replace(" ", ""):
        return None
    left_tokens, right_tokens = surname_tokens(left_surname), surname_tokens(right_surname)
    if not (left_tokens < right_tokens or right_tokens < left_tokens):
        return None

    if (
        left_surname == " ".join(right_given.split())
        and right_surname == " ".join(left_given.split())
        and all(len(token) > 1 for token in left_tokens | right_tokens)
    ):
        return None

    return (
        (left_surname, right_surname)
        if left_tokens < right_tokens
        else (right_surname, left_surname)
    )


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
        _PREFERRED_GIVEN_NAME_INITIAL_OVERLAP_LABEL,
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
            _PREFERRED_GIVEN_NAME_INITIAL_OVERLAP_LABEL,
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
            _INITIALS_CONFLICT_LABEL,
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
                    _GIVEN_NAME_VARIANT_MATCH_LABEL,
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


def _ordered_given_tokens(value: str) -> list[str]:
    return [token.rstrip(".") for token in re.split(r"[-\s]+", value) if token.rstrip(".")]


def _is_exact_name_field_swap(surnames: tuple[str, str], given_names: tuple[str, str]) -> bool:
    """Check for two distinct, spelled-out name fields in exactly reversed order.

    :param surnames: Normalized preferred or primary surnames in profile order.
    :param given_names: Normalized preferred or primary given names in profile order.
    :return: Whether both crossed fields match without initials or partial names.
    """
    left_surname, right_surname = surnames
    left_given, right_given = given_names
    if left_surname == right_surname or left_surname != right_given or right_surname != left_given:
        return False
    tokens = [_ordered_given_tokens(name) for name in given_names]
    return all(tokens) and all(
        len(token) > 1 and token.isalpha() for name_tokens in tokens for token in name_tokens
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
                _SHARED_INITIALS_TWO_LABEL,
                weights.shared_initials_two,
                f"two shared initials: {best_pair[0]} ~ {best_pair[1]}",
            )
        ]
    if initials_conflict(left.initials, right.initials):
        if transposed_pair is not None:
            return []
        return [
            ScoreComponent(
                _INITIALS_CONFLICT_LABEL, weights.initials_conflict, "conflicting initials"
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
                _SHARED_INITIALS_ONE_LABEL,
                weights.shared_initials_one_exact_surname,
                f"matching single initial {initial} and exact normalized surname {left_surname}",
            )
        ]
    return []


def find_transposed_name_pair(
    left: AuthorNames,
    right: AuthorNames,
    *,
    compatible: Callable[[str, str], bool] | None = None,
) -> tuple[str, str] | None:
    """Find names compatible only after swapping surname and given-name fields.

    :param left: Name forms for the first author.
    :param right: Name forms for the second author.
    :param compatible: Optional stricter compatibility rule for the supplied fields.
    :return: Matched given/surname pair, or ``None``.
    """
    predicate = compatible or name_value_compatible
    for left_surname in left.surnames:
        for left_given_name in left.given_names:
            if not left_surname or not left_given_name:
                continue
            right_given_match = first_match(
                [left_surname],
                right.given_names,
                predicate=predicate,
            )
            if right_given_match is None:
                continue

            right_surname_match = first_match(
                [left_given_name],
                right.surnames,
                predicate=predicate,
            )
            if right_surname_match is None:
                continue

            return right_given_match[0], right_surname_match[0]
    return None


def name_value_compatible(left_value: str, right_value: str) -> bool:
    """Check whether two name values are compatible under either name rule.

    :param left_value: First normalized name value.
    :param right_value: Second normalized name value.
    :return: Whether surname or given-name compatibility holds.
    """
    if left_value == right_value:
        return True
    if surname_compatible(left_value, right_value):
        return True
    return given_name_compatible(left_value, right_value)
