# Copyright © 2026 TU Wien

"""Score email addresses, grant identifiers, and journals."""

from __future__ import annotations

from acib.name_disambiguation.constants import (
    ARTICLE_GRANT_NUMBER,
    ARTICLE_GRANT_NUMBERS,
    ARTICLE_JOURNAL,
    ARTICLE_JOURNALS,
    ARTICLE_SOURCE_TITLE,
    ARTICLE_SOURCE_TITLES,
)
from acib.name_disambiguation.models import (
    AuthorRecord,
    ScoreComponent,
)
from acib.name_disambiguation.scoring.common import (
    normalize_identifier,
    normalize_text,
    preview_values,
)
from acib.name_disambiguation.scoring.context import (
    ScoringContext,
    pair_scoring_weights,
)
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    PairScoringWeights,
)

from ._raw import matching_raw_values


def score_email_evidence(
    left: AuthorRecord,
    right: AuthorRecord,
    *,
    weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS,
) -> list[ScoreComponent]:
    """Score an exact email match if one is available for both profiles.

    :param left: First author profile.
    :param right: Second author profile.
    :param weights: Numeric weights for pair evidence.
    :return: Email-match evidence, or an empty list.
    """
    shared_emails = sorted(extract_emails(left) & extract_emails(right))
    if not shared_emails:
        return []
    return [
        ScoreComponent(
            "email_exact",
            weights.email_exact,
            f"matching email address: {preview_values(shared_emails)}",
        )
    ]


def score_grant_numbers(
    left: AuthorRecord,
    right: AuthorRecord,
    *,
    context: ScoringContext | None = None,
) -> list[ScoreComponent]:
    """Score grant identifiers shared between two profiles.

    :param left: First author profile.
    :param right: Second author profile.
    :param context: Optional publication evidence context.
    :return: Grant-match component, if any.
    """
    shared_grants = sorted(
        combined_grant_numbers(left, context) & combined_grant_numbers(right, context)
    )
    if not shared_grants:
        return []
    return [
        ScoreComponent(
            "grant_number_match",
            pair_scoring_weights(context).grant_number_match,
            f"shared grant number(s): {preview_values(shared_grants)}",
        )
    ]


def score_journal_overlap(
    left: AuthorRecord,
    right: AuthorRecord,
    *,
    context: ScoringContext | None = None,
) -> list[ScoreComponent]:
    """Score overlap in normalized journal and source-title values.

    :param left: First author profile.
    :param right: Second author profile.
    :param context: Optional publication evidence context.
    :return: Journal-match component, if any.
    """
    shared_journals = sorted(combined_journals(left, context) & combined_journals(right, context))
    if not shared_journals:
        return []
    return [
        ScoreComponent(
            "journal_match",
            pair_scoring_weights(context).journal_match,
            f"shared journal(s): {preview_values(shared_journals)}",
        )
    ]


def extract_emails(author: AuthorRecord) -> set[str]:
    """Extract normalized email values from raw profile fields.

    :param author: Parsed author profile.
    :return: Normalized email values.
    """
    return matching_raw_values(author, contains=("email",), normalizer=normalize_text)


def extract_grant_numbers(author: AuthorRecord) -> set[str]:
    """Extract normalized grant identifiers from profile metadata.

    :param author: Parsed author profile.
    :return: Unique grant identifiers.
    """
    return matching_raw_values(
        author,
        exact_keys=(ARTICLE_GRANT_NUMBER, ARTICLE_GRANT_NUMBERS, "grants"),
        contains=("grant",),
        normalizer=normalize_identifier,
    )


def extract_journals(author: AuthorRecord) -> set[str]:
    """Extract normalized journal and source-title values from a profile.

    :param author: Parsed author profile.
    :return: Unique journal names.
    """
    return matching_raw_values(
        author,
        exact_keys=(
            ARTICLE_JOURNAL,
            ARTICLE_JOURNALS,
            ARTICLE_SOURCE_TITLE,
            ARTICLE_SOURCE_TITLES,
        ),
        contains=("journal", "source_title"),
        normalizer=normalize_text,
    )


def combined_grant_numbers(author: AuthorRecord, context: ScoringContext | None) -> set[str]:
    """Combine profile and publication-index grant identifiers.

    :param author: Parsed author profile.
    :param context: Optional publication evidence index.
    :return: Unique grant identifiers.
    """
    values = extract_grant_numbers(author)
    if context and context.publication_index is not None:
        values |= context.publication_index.author_grant_numbers.get(author.author_id, set())
    return values


def combined_journals(author: AuthorRecord, context: ScoringContext | None) -> set[str]:
    """Combine profile and publication-index journal values.

    :param author: Parsed author profile.
    :param context: Optional publication evidence index.
    :return: Unique normalized journal names.
    """
    values = extract_journals(author)
    if context and context.publication_index is not None:
        values |= context.publication_index.author_journals.get(author.author_id, set())
    return values
