# Copyright © 2026 TU Wien

"""Score surname matches, variants, and shortened primary surnames."""

from __future__ import annotations

from acib.common.names import surname_tokens
from acib.name_disambiguation.constants import SHORTENED_PRIMARY_SURNAME_LABEL
from acib.name_disambiguation.models import (
    AuthorRecord,
    ScoreComponent,
)
from acib.name_disambiguation.scoring.common import (
    core_surname_tokens_from_values,
    first_match,
    preview_values,
    surname_compatible,
    unique_values,
)
from acib.name_disambiguation.scoring.context import (
    ScoringContext,
    pair_scoring_weights,
)
from acib.name_disambiguation.scoring.evidence.affiliations import (
    current_affiliations_for_scoring,
)
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    PairScoringWeights,
)

from .forms import (
    AuthorNames,
    _ordered_given_tokens,
)

_ENABLE_SURNAME_CONFLICT_BLOCKER = False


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
