# Copyright © 2026 TU Wien

"""Score coauthor and citation evidence between profiles."""

from __future__ import annotations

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
    PublicationEvidenceIndex,
    ScoringContext,
    pair_scoring_weights,
)
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    PairScoringWeights,
)

from ._raw import matching_raw_values


def score_shared_coauthors(
    left: AuthorRecord,
    right: AuthorRecord,
    *,
    context: ScoringContext | None = None,
) -> list[ScoreComponent]:
    """Score the number of shared coauthors between two profiles.

    :param left: First author profile.
    :param right: Second author profile.
    :param context: Optional publication index for shared coauthors.
    :return: Shared-coauthor score component, if any.
    """
    shared_coauthors = shared_coauthor_values(left, right, context)
    shared_count = len(shared_coauthors)
    if shared_count == 0:
        return []

    weights = pair_scoring_weights(context)
    if shared_count == 1:
        weight = weights.shared_coauthors_one
    elif shared_count == 2:
        weight = weights.shared_coauthors_two
    else:
        weight = weights.shared_coauthors_three_or_more

    return [
        ScoreComponent(
            "shared_coauthors",
            weight,
            f"shared coauthors ({shared_count}): {preview_values(sorted(shared_coauthors))}",
        )
    ]


def score_citation_relationships(
    left: AuthorRecord,
    right: AuthorRecord,
    publication_index: PublicationEvidenceIndex,
    *,
    weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS,
) -> list[ScoreComponent]:
    """Score self-citation, bibliographic coupling, and co-citation evidence.

    :param left: First author profile.
    :param right: Second author profile.
    :param publication_index: Precomputed author-publication evidence.
    :param weights: Numeric weights for pair evidence.
    :return: Citation-related score components.
    """
    components: list[ScoreComponent] = []

    left_articles = publication_index.author_articles.get(left.author_id, set())
    right_articles = publication_index.author_articles.get(right.author_id, set())
    left_references = publication_index.author_cited_references.get(left.author_id, set())
    right_references = publication_index.author_cited_references.get(right.author_id, set())

    if (left_references & right_articles) or (right_references & left_articles):
        components.append(
            ScoreComponent(
                "self_citation",
                weights.self_citation,
                "at least one publication of one profile cites a publication of the other",
            )
        )

    shared_references = left_references & right_references
    if shared_references:
        bins = weights.bibliographic_coupling
        coupling_score = bins[min(len(shared_references), len(bins)) - 1]
        components.append(
            ScoreComponent(
                "bibliographic_coupling",
                coupling_score,
                f"shared cited references: {len(shared_references)}",
            )
        )

    left_citers = citing_papers_for_articles(
        left_articles, publication_index.citing_papers_by_cited_article
    )
    right_citers = citing_papers_for_articles(
        right_articles, publication_index.citing_papers_by_cited_article
    )
    shared_citers = third_party_shared_citers(
        left_articles=left_articles,
        right_articles=right_articles,
        left_citers=left_citers,
        right_citers=right_citers,
    )
    if shared_citers:
        bins = weights.co_citation
        cocitation_score = bins[min(len(shared_citers), len(bins)) - 1]
        components.append(
            ScoreComponent(
                "co_citation",
                cocitation_score,
                f"shared citing papers: {len(shared_citers)}",
            )
        )

    return components


def third_party_shared_citers(
    *,
    left_articles: set[str],
    right_articles: set[str],
    left_citers: set[str],
    right_citers: set[str],
) -> set[str]:
    """Return papers that cite both profiles, excluding their own papers.

    Co-citation is third-party evidence: paper X counts only if X cites at
    least one paper from the left profile and at least one paper from the right
    profile. Papers authored by either compared profile are handled separately
    as self-citation evidence and must not inflate co-citation.

    :param left_articles: Article IDs for the first profile.
    :param right_articles: Article IDs for the second profile.
    :param left_citers: Papers citing the first profile's articles.
    :param right_citers: Papers citing the second profile's articles.
    :return: Shared third-party citing paper IDs.
    """
    return (left_citers & right_citers) - left_articles - right_articles


def citing_papers_for_articles(
    article_ids: set[str],
    citing_papers_by_cited_article: dict[str, set[str]],
) -> set[str]:
    """Collect citing papers for a set of article IDs.

    :param article_ids: Article IDs whose citations are being queried.
    :param citing_papers_by_cited_article: Reverse citation index.
    :return: Unique citing paper IDs.
    """
    citing_papers: set[str] = set()
    for article_id in article_ids:
        citing_papers.update(citing_papers_by_cited_article.get(article_id, set()))
    return citing_papers


def extract_coauthor_names(author: AuthorRecord) -> set[str]:
    """Extract normalized coauthor-name values from profile metadata.

    :param author: Parsed author profile.
    :return: Unique coauthor names.
    """
    return matching_raw_values(
        author,
        exact_keys=("coauthors", "coauthor_names", "coauthor_list"),
        contains=("coauthor",),
        exclude_contains=("count", "link", "id"),
        normalizer=normalize_text,
    )


def extract_coauthor_ids(author: AuthorRecord) -> set[str]:
    """Extract normalized coauthor IDs from profile metadata.

    :param author: Parsed author profile.
    :return: Unique coauthor identifiers.
    """
    return matching_raw_values(
        author,
        exact_keys=("coauthor_ids",),
        contains=("coauthor_id",),
        exclude_contains=("count", "link"),
        normalizer=normalize_identifier,
    )


def combined_coauthors(author: AuthorRecord, context: ScoringContext | None) -> set[str]:
    """Combine profile-derived coauthor IDs and names.

    :param author: Parsed author profile.
    :param context: Optional corpus evidence index.
    :return: Combined coauthor values.
    """
    return combined_coauthor_ids(author, context) | combined_coauthor_names(author, context)


def shared_coauthor_values(
    left: AuthorRecord,
    right: AuthorRecord,
    context: ScoringContext | None,
) -> set[str]:
    """Return shared coauthor IDs, falling back to shared names.

    :param left: First author profile.
    :param right: Second author profile.
    :param context: Optional publication evidence index.
    :return: Shared coauthor identifiers or names.
    """
    shared_ids = combined_coauthor_ids(left, context) & combined_coauthor_ids(right, context)
    if shared_ids:
        return shared_ids
    return combined_coauthor_names(left, context) & combined_coauthor_names(right, context)


def combined_coauthor_ids(author: AuthorRecord, context: ScoringContext | None) -> set[str]:
    """Combine profile and publication-index coauthor identifiers.

    :param author: Parsed author profile.
    :param context: Optional publication evidence index.
    :return: Coauthor IDs excluding the author themself.
    """
    values = extract_coauthor_ids(author)
    if context and context.publication_index is not None:
        values |= context.publication_index.author_coauthor_ids.get(author.author_id, set())
    values.discard(normalize_identifier(author.author_id))
    return values


def combined_coauthor_names(author: AuthorRecord, context: ScoringContext | None) -> set[str]:
    """Combine profile and publication-index coauthor names.

    :param author: Parsed author profile.
    :param context: Optional publication evidence index.
    :return: Coauthor names excluding the profile's own identity tokens.
    """
    values = extract_coauthor_names(author)
    if context and context.publication_index is not None:
        values |= context.publication_index.author_coauthor_names.get(author.author_id, set())
    values -= self_identity_tokens(author)
    own_name_signatures = _self_identity_name_signatures(author)
    return {
        value for value in values if _normalized_name_signature(value) not in own_name_signatures
    }


def self_identity_tokens(author: AuthorRecord) -> set[str]:
    """Build normalized names and IDs used to exclude self-coauthor matches.

    :param author: Parsed author profile.
    :return: Nonempty identity tokens for the author and variants.
    """
    tokens = {
        normalize_text(author.author_id),
        normalize_text(author.name),
        normalize_text(author.canonical_name),
        normalize_text(author.indexed_name),
    }
    for variant in author.name_variants:
        tokens.update(
            {
                normalize_text(f"{variant.surname}, {variant.given_name}"),
                normalize_text(variant.canonical_full_name),
                normalize_text(variant.indexed_name),
            }
        )
    return {token for token in tokens if token}


def _self_identity_name_signatures(author: AuthorRecord) -> set[frozenset[str]]:
    """Build order-independent signatures for the author's name forms.

    Publication author names may use given-name-first order while profile names
    use surname-first order. Comparing normalized token sets excludes the same
    person in either order without treating a partial name overlap as identity.

    :param author: Parsed author profile.
    :return: Nonempty name-token signatures for the author and variants.
    """
    names = {author.name, author.canonical_name, author.indexed_name}
    for variant in author.name_variants:
        names.update(
            {
                f"{variant.surname}, {variant.given_name}",
                variant.canonical_full_name,
                variant.indexed_name,
            }
        )
    return {signature for name in names if (signature := _normalized_name_signature(name))}


def _normalized_name_signature(value: str) -> frozenset[str]:
    """Return normalized name tokens without depending on their order.

    :param value: Name in any supported word order.
    :return: Normalized tokens with word order ignored.
    """
    return frozenset(normalize_text(value).split())
