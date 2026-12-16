# Copyright © 2026 TU Wien

"""Score current affiliations and linked address evidence."""

from __future__ import annotations

import ast
import math
import re
from typing import Any

from acib.common.geography import CityCountry
from acib.constants import (
    AFFILIATION_ID_CURRENT,
    AFFILIATION_IDS_CURRENT,
    AFFILIATION_IDS_CURRENT_PARENT,
)
from acib.name_disambiguation.affiliations.addresses import coauthor_address_pairs
from acib.name_disambiguation.affiliations.current import (
    CurrentAffiliations,
    lookup_current_affiliations,
)
from acib.name_disambiguation.models import (
    AuthorRecord,
    ScoreComponent,
)
from acib.name_disambiguation.scoring.common import (
    normalize_identifier,
    parse_collection_field,
    preview_values,
)
from acib.name_disambiguation.scoring.context import ScoringContext
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    PairScoringWeights,
)


def score_author_linked_address(
    left: AuthorRecord, right: AuthorRecord, *, context: ScoringContext | None = None
) -> list[ScoreComponent]:
    """Report shared normalized direct affiliation addresses without scoring them.

    :param left: First author profile.
    :param right: Second author profile.
    :param context: Optional direct affiliation address index and other evidence.
    :return: Zero-weight address evidence, or an empty list.
    """
    shared_addresses = _shared_direct_addresses(left, right, context)
    if not shared_addresses:
        return []
    address_labels = [f"{city} / {country}" for city, country in sorted(shared_addresses)]
    return [
        ScoreComponent(
            "author_address_match",
            0.0,
            f"matching linked author address city/country pairs: {preview_values(address_labels)}",
        )
    ]


def _shared_direct_addresses(
    left: AuthorRecord, right: AuthorRecord, context: ScoringContext | None
) -> frozenset[CityCountry]:
    if context is not None:
        left_addresses = context.author_addresses.get(left.author_id)
        right_addresses = context.author_addresses.get(right.author_id)
        if left_addresses and right_addresses:
            return left_addresses & right_addresses
    return frozenset()


def score_current_affiliation_id(
    left: AuthorRecord,
    right: AuthorRecord,
    *,
    weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS,
    context: ScoringContext | None = None,
) -> list[ScoreComponent]:
    """Score one shared current affiliation, comparing original and parent IDs separately.

    :param left: First author profile.
    :param right: Second author profile.
    :param weights: Numeric weights for pair evidence.
    :param context: Original current-affiliation evidence when available.
    :return: Current-affiliation evidence, or an empty list.
    """
    left_affiliations = current_affiliations_for_scoring(left, context)
    right_affiliations = current_affiliations_for_scoring(right, context)
    shared_affiliation_ids = left_affiliations.direct & right_affiliations.direct
    evidence = "current affiliation ID"
    if not shared_affiliation_ids:
        shared_affiliation_ids = left_affiliations.parents & right_affiliations.parents
        evidence = "current parent affiliation ID"
    if not shared_affiliation_ids:
        return []
    return [
        ScoreComponent(
            "current_affiliation_id_match",
            weights.current_affiliation_id_match,
            f"matching {evidence}: {preview_values(sorted(shared_affiliation_ids))}",
        )
    ]


def score_publication_address(
    left: AuthorRecord,
    right: AuthorRecord,
    *,
    context: ScoringContext | None = None,
) -> list[ScoreComponent]:
    """Score a shared coauthor address absent from the shared direct addresses.

    :param left: First author profile.
    :param right: Second author profile.
    :param context: Optional publication evidence context.
    :return: Publication-address component, if any.
    """
    if context is None or context.publication_index is None or not context.affiliation_addresses:
        return []
    index = context.publication_index
    left_articles = index.author_articles.get(left.author_id)
    right_articles = index.author_articles.get(right.author_id)
    if not left_articles or not right_articles:
        return []
    left_addresses = coauthor_address_pairs(
        left.author_id,
        right.author_id,
        left_articles,
        index.article_address_rows,
        context.affiliation_addresses,
        author_aliases=index.author_aliases,
    )
    if not left_addresses:
        return []
    right_addresses = coauthor_address_pairs(
        right.author_id,
        left.author_id,
        right_articles,
        index.article_address_rows,
        context.affiliation_addresses,
        author_aliases=index.author_aliases,
    )
    shared_addresses = (left_addresses & right_addresses) - _shared_direct_addresses(
        left, right, context
    )
    if not shared_addresses:
        return []
    address_labels = [f"{city} / {country}" for city, country in sorted(shared_addresses)]
    return [
        ScoreComponent(
            "publication_address_match",
            context.scoring_weights.publication_address_match,
            f"matching coauthor address city/country pairs: {preview_values(address_labels)}",
        )
    ]


def extract_current_affiliation_ids(author: AuthorRecord) -> set[str]:
    """Extract normalized current affiliation IDs from a profile.

    :param author: Parsed author profile.
    :return: Valid current affiliation ID strings.
    """
    values = parse_current_affiliation_id_values(author.raw.get(AFFILIATION_IDS_CURRENT))
    if not values:
        values = parse_current_affiliation_id_values(author.raw.get(AFFILIATION_ID_CURRENT))
    return _normalized_affiliation_ids(values)


def current_affiliations_for_scoring(
    author: AuthorRecord, context: ScoringContext | None
) -> CurrentAffiliations:
    """Use authoritative profile links or the legacy view when source links are unavailable.

    :param author: Candidate being scored.
    :param context: Optional index built from raw Scopus profile links.
    :return: Separate current and parent evidence used only for scoring.
    """
    if context is not None:
        evidence = lookup_current_affiliations(context.current_affiliations, author.author_id)
        if evidence is not None:
            return evidence
    return CurrentAffiliations(
        direct=frozenset(extract_current_affiliation_ids(author)),
        parents=frozenset(
            _normalized_affiliation_ids(
                parse_current_affiliation_id_values(author.raw.get(AFFILIATION_IDS_CURRENT_PARENT))
            )
        ),
    )


def _normalized_affiliation_ids(values: list[Any]) -> set[str]:
    return {
        normalized for value in values if (normalized := normalize_current_affiliation_id(value))
    }


def parse_current_affiliation_id_values(value: Any) -> list[Any]:
    """Parse one or many current-affiliation IDs from CSV-safe representations.

    :param value: Scalar, collection, or serialized collection.
    :return: Flattened affiliation identifier values.
    """
    if value is None:
        return []
    try:
        if bool(value != value):  # noqa: PLR0124 - legacy scalar missing-value test
            return []
    except (TypeError, ValueError):
        return []

    if isinstance(value, (list, tuple, set)):
        values: list[Any] = []
        for item in value:
            values.extend(parse_current_affiliation_id_values(item))
        return values

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>", "[]"}:
        return []

    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        parsed = None
    if isinstance(parsed, (list, tuple, set)):
        return parse_current_affiliation_id_values(parsed)
    if parsed is not None and not isinstance(parsed, (str, bytes)):
        return [parsed]

    stripped = text.strip("[]{}()")
    if any(separator in stripped for separator in [",", ";", "|", "\n"]):
        values = []
        for part in re.split(r"[,;|\n]", stripped):
            values.extend(parse_current_affiliation_id_values(part))
        return values
    return parse_collection_field(stripped)


def normalize_current_affiliation_id(value: Any) -> str:
    """Normalize one affiliation ID and discard missing sentinel values.

    :param value: Source affiliation identifier.
    :return: Normalized identifier, or empty text for missing values.
    """
    try:
        if value is None or bool(value is not None and value != value):  # noqa: PLR0124
            return ""
    except TypeError:
        return ""

    normalized = normalize_identifier(value)
    if not normalized:
        return ""
    if normalized.lower() in {"<na>", "-9999"}:
        return ""

    try:
        numeric = float(normalized)
    except ValueError:
        pass
    else:
        if not math.isfinite(numeric) or numeric == -9999:
            return ""
        if numeric.is_integer():
            return str(int(numeric))

    return normalized
