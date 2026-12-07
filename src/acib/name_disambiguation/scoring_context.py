# Copyright © 2026 TU Wien

"""Context builders for publication evidence and first-name frequencies."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import pandas as pd

from acib.common.geography import CityCountry
from acib.constants import (
    ARTICLE_COVER_DATE,
    AUTHOR_ID as AUTHOR_SCOPUS_ID_COLUMN,
    EID as EID_COLUMN,
    GIVEN_NAME,
    SUBJECT_AREAS as SUBJECT_AREA_COLUMN,
)
from acib.name_disambiguation.author_addresses import (
    PublicationAddressRows,
    index_publication_address_rows,
)
from acib.name_disambiguation.constants import (
    ARTICLE_AUTHOR_NAMES,
    ARTICLE_FUND_NUMBER as ARTICLE_FUND_NO_COLUMN,
    ARTICLE_GRANT_ID,
    ARTICLE_GRANT_NUMBER,
    ARTICLE_GRANT_NUMBERS,
    ARTICLE_JOURNAL,
    ARTICLE_PUBLICATION_NAME,
    ARTICLE_SOURCE_TITLE,
    ARTICLE_SOURCE_TITLE_SHORT,
    AUTHOR_IDS as ARTICLE_AUTHOR_ID_COLUMN,
    CANONICAL_GIVEN_NAME,
    CITED_EID,
    CITING_EID,
    DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD,
    DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS,
    TEMPORAL_HARD_GAP_YEARS,
)

from .asjc import asjc_entry, is_level_two_asjc_code, level_two_asjc_code
from .current_affiliations import CurrentAffiliationIndex
from .models import AuthorRecord, StructuredProfileName
from .parsing import (
    author_from_row,
    parse_subject_area_triplet_codes,
    parse_subject_areas,
)
from .scoring_common import (
    canonical_first_name,
    extract_publication_field_values,
    normalize_identifier,
    normalize_text,
    parse_identifier_collection,
)
from .scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR,
    PairScoringWeights,
)


@dataclass(slots=True)
class PublicationEvidenceIndex:
    """Per-author and citation-edge sets used by publication scoring rules.

    :param author_articles: Article IDs keyed by author ID.
    :param author_cited_references: Cited article IDs keyed by author ID.
    :param citing_papers_by_cited_article: Reverse citation-edge index.
    :param author_journals: Journal names keyed by author ID.
    :param author_coauthor_ids: Coauthor IDs keyed by author ID.
    :param author_coauthor_names: Coauthor names keyed by author ID.
    :param article_address_rows: Position-aligned author and affiliation sources keyed by EID.
    :param author_grant_numbers: Grant identifiers keyed by author ID.
    :param author_article_subject_codes: Subject parent codes keyed by author ID.
    :param author_article_subject_labels: Parent descriptions keyed by author ID.
    :param author_article_raw_subject_codes: Original subject codes keyed by author ID.
    :param author_specific_asjc_shares: Fractional specific publication shares by author and code.
    :param author_publication_asjc_codes: Subject codes keyed by active author and publication.
    :param author_aliases: Historical IDs used to interpret position-aligned owners.
    :param author_publication_years: Observed cover-date years keyed by active author ID.
    :param author_publication_triplet_codes: Alternate-format codes keyed by active
        author and publication, available only to final selection.
    """

    author_articles: dict[str, set[str]]
    author_cited_references: dict[str, set[str]]
    citing_papers_by_cited_article: dict[str, set[str]]
    author_journals: dict[str, set[str]]
    author_coauthor_ids: dict[str, set[str]]
    author_coauthor_names: dict[str, set[str]]
    article_address_rows: PublicationAddressRows
    author_grant_numbers: dict[str, set[str]]
    author_article_subject_codes: dict[str, set[int]]
    author_article_subject_labels: dict[str, dict[int, str]]
    author_article_raw_subject_codes: dict[str, set[int]]
    author_specific_asjc_shares: dict[str, dict[int, float]] = field(default_factory=dict)
    author_publication_asjc_codes: dict[str, dict[str, set[int]]] = field(default_factory=dict)
    author_aliases: dict[str, str] = field(default_factory=dict)
    author_publication_years: dict[str, frozenset[int]] = field(default_factory=dict)
    author_publication_triplet_codes: dict[str, dict[str, set[int]]] = field(default_factory=dict)

    @property
    def author_specific_asjc_eids(self) -> dict[str, set[str]]:
        """Return publication IDs with valid specific codes for each author.

        :return: Classified publication IDs keyed by active author.
        """
        return {
            author_id: {eid for eid, codes in works.items() if _specific_codes(codes)}
            for author_id, works in self.author_publication_asjc_codes.items()
            if author_id in self.author_specific_asjc_shares
        }


@dataclass(slots=True)
class FirstNameFrequencyIndex:
    """Corpus-derived frequency cutoff and common given-name set.

    :param counts: Frequency counts by normalized first name.
    :param general_names: Names considered common for scoring.
    :param threshold_count: Count cutoff used to create ``general_names``.
    """

    counts: dict[str, int]
    general_names: set[str]
    threshold_count: int


@dataclass(slots=True)
class ScoringContext:
    """Reusable evidence indices for one scoring run.

    :param publication_index: Optional publication evidence lookup.
    :param first_name_index: Optional corpus frequency lookup.
    :param author_addresses: Direct affiliation address pairs keyed by Scopus ID.
    :param affiliation_addresses: Normalized location pairs keyed by affiliation ID.
    :param structured_profile_names: Original normalized profile names keyed by Scopus ID.
    :param weighted_asjc_min_publications: Minimum distinct publications per eligible profile.
    :param weighted_asjc_merge_threshold: Minimum score for merging an eligible pair.
    :param scoring_weights: Numeric weights for pair evidence.
    :param require_initial_only_anchor: Require strong evidence for an initial-only name match.
    :param max_publication_gap_years: Maximum newly introduced publication gap during clustering.
    :param picker_profile_asjc: Supplemental profile codes used only by regular final selection.
    :param current_affiliations: Original current-affiliation evidence for scoring and selection.
    """

    publication_index: PublicationEvidenceIndex | None = None
    first_name_index: FirstNameFrequencyIndex | None = None
    author_addresses: dict[str, frozenset[CityCountry]] = field(default_factory=dict)
    affiliation_addresses: dict[str, CityCountry] = field(default_factory=dict)
    structured_profile_names: dict[str, StructuredProfileName] = field(default_factory=dict)
    weighted_asjc_min_publications: int = DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS
    weighted_asjc_merge_threshold: float = DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD
    scoring_weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS
    require_initial_only_anchor: bool = DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR
    max_publication_gap_years: int = TEMPORAL_HARD_GAP_YEARS
    picker_profile_asjc: dict[str, frozenset[int]] = field(default_factory=dict)
    current_affiliations: CurrentAffiliationIndex | None = None

    def uses_weighted_asjc(self, left_id: str, right_id: str) -> bool:
        """Check whether both profiles meet the distinct publication minimum.

        :param left_id: First Scopus author ID.
        :param right_id: Second Scopus author ID.
        :return: Whether to apply weighted specific ASJC and its merge threshold.
        """
        if self.publication_index is None:
            return False
        articles = self.publication_index.author_articles
        return all(
            author_id in articles
            and len(articles[author_id]) >= self.weighted_asjc_min_publications
            for author_id in (left_id, right_id)
        )


def pair_scoring_weights(context: ScoringContext | None) -> PairScoringWeights:
    """Get the configured pair weights or the original context-free defaults.

    :param context: Optional scoring context.
    :return: Pair evidence weights.
    """
    return context.scoring_weights if context is not None else DEFAULT_PAIR_SCORING_WEIGHTS


def build_scoring_context(
    authors: list[AuthorRecord] | None = None,
    article_author_df: pd.DataFrame | None = None,
    name_frequency_df: pd.DataFrame | None = None,
    *,
    article_reference_df: pd.DataFrame | None = None,
    author_addresses: dict[str, frozenset[CityCountry]] | None = None,
    affiliation_addresses: dict[str, CityCountry] | None = None,
    structured_profile_names: dict[str, StructuredProfileName] | None = None,
    current_affiliations: CurrentAffiliationIndex | None = None,
    author_aliases: dict[str, str] | None = None,
    weighted_asjc_min_publications: int = DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS,
    weighted_asjc_merge_threshold: float = DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD,
    scoring_weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS,
    require_initial_only_anchor: bool = DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR,
    max_publication_gap_years: int = TEMPORAL_HARD_GAP_YEARS,
) -> ScoringContext:
    """Assemble reusable scoring indices from author and article corpora.

    :param authors: Candidate author records or a prepared author frame.
    :param article_author_df: Optional article-author evidence table.
    :param name_frequency_df: Optional broad author corpus for name frequency.
    :param article_reference_df: Optional citation-edge table.
    :param author_addresses: Optional normalized direct affiliation address index.
    :param affiliation_addresses: Optional normalized affiliation location lookup.
    :param structured_profile_names: Optional original normalized profile names by Scopus ID.
    :param current_affiliations: Original current-affiliation evidence for scoring and selection.
    :param author_aliases: Resolved historical publication-owner IDs.
    :param weighted_asjc_min_publications: Minimum distinct publications per eligible profile.
    :param weighted_asjc_merge_threshold: Minimum score for merging an eligible pair.
    :param scoring_weights: Numeric weights for pair evidence.
    :param require_initial_only_anchor: Require strong evidence for an initial-only name match.
    :param max_publication_gap_years: Maximum newly introduced publication gap during clustering.
    :return: Context shared by pair and cluster scoring.
    """
    if isinstance(authors, pd.DataFrame) and article_author_df is None:
        article_author_df = authors
        authors = None

    candidate_author_ids = candidate_author_ids_from_authors(authors)

    return ScoringContext(
        publication_index=build_publication_evidence_index(
            article_author_df,
            article_reference_df=article_reference_df,
            candidate_author_ids=candidate_author_ids,
            index_addresses=True,
            author_aliases=author_aliases,
        ),
        first_name_index=build_first_name_frequency_index(authors, name_frequency_df),
        author_addresses=author_addresses if author_addresses is not None else {},
        affiliation_addresses=affiliation_addresses if affiliation_addresses is not None else {},
        structured_profile_names=structured_profile_names or {},
        current_affiliations=current_affiliations,
        weighted_asjc_min_publications=weighted_asjc_min_publications,
        weighted_asjc_merge_threshold=weighted_asjc_merge_threshold,
        scoring_weights=scoring_weights,
        require_initial_only_anchor=require_initial_only_anchor,
        max_publication_gap_years=max_publication_gap_years,
    )


def candidate_author_ids_from_authors(
    authors: pd.DataFrame | list[AuthorRecord] | None,
) -> set[str] | None:
    """Collect normalized Scopus IDs to restrict publication indexing.

    :param authors: Candidate author rows, parsed records, or ``None``.
    :return: Candidate ID set, or ``None`` when IDs are unavailable.
    """
    if authors is None:
        return None
    if isinstance(authors, pd.DataFrame):
        if AUTHOR_SCOPUS_ID_COLUMN not in authors.columns:
            return None
        return {
            normalize_identifier(value)
            for value in authors[AUTHOR_SCOPUS_ID_COLUMN].dropna().astype(str)
            if normalize_identifier(value)
        }
    return {author.author_id for author in authors if author.author_id}


def build_first_name_frequency_index(
    authors: pd.DataFrame | list[AuthorRecord] | None,
    name_frequency_df: pd.DataFrame | None,
) -> FirstNameFrequencyIndex | None:
    """Estimate which first names are general/common from a large corpus.

    :param authors: Candidate frame or parsed author records.
    :param name_frequency_df: Optional corpus with a given-name column.
    :return: Frequency index, or ``None`` when no names are available.
    """
    if name_frequency_df is not None and GIVEN_NAME in name_frequency_df.columns:
        first_names = name_frequency_df[GIVEN_NAME].dropna().map(canonical_first_name)
        first_names = first_names[first_names != ""]
        counts = first_names.value_counts().to_dict()
    elif isinstance(authors, pd.DataFrame):
        first_names = authors.get(CANONICAL_GIVEN_NAME, pd.Series(dtype=str)).map(
            canonical_first_name
        )
        first_names = first_names[first_names != ""]
        counts = first_names.value_counts().to_dict()
    else:
        counts = Counter[str]()

    if not counts and authors is not None and not isinstance(authors, pd.DataFrame):
        for author in authors:
            if not isinstance(author, AuthorRecord):
                author = author_from_row(author)
            given_names = [
                author.canonical_given_name,
                *(variant.canonical_given_name for variant in author.name_variants),
            ]
            for given_name in given_names:
                first_name = canonical_first_name(given_name)
                if first_name:
                    counts[first_name] += 1

    if not counts:
        return None

    ranked_counts = sorted(counts.values(), reverse=True)
    percentile_index = max(0, math.ceil(len(ranked_counts) * 0.05) - 1)
    threshold_count = max(10, ranked_counts[percentile_index]) if ranked_counts else 10
    general_names = {name for name, count in counts.items() if count >= threshold_count}

    return FirstNameFrequencyIndex(
        counts=dict(counts),
        general_names=general_names,
        threshold_count=threshold_count,
    )


def build_publication_evidence_index(
    article_author_df: pd.DataFrame | None,
    *,
    article_reference_df: pd.DataFrame | None = None,
    candidate_author_ids: set[str] | None = None,
    index_addresses: bool = False,
    author_aliases: dict[str, str] | None = None,
) -> PublicationEvidenceIndex | None:
    """Index article-level evidence used by Table 2 publication rules.

    :param article_author_df: Publication rows linking articles and authors.
    :param article_reference_df: Optional citing-to-cited article edges.
    :param candidate_author_ids: Optional IDs used to filter source rows.
    :param index_addresses: Retain positional affiliation fields for evidence checks.
    :param author_aliases: Resolved historical-to-active publication-owner IDs.
    :return: Publication evidence index, or ``None`` when input evidence is absent.
    """
    if (
        article_author_df is None
        or article_author_df.empty
        or EID_COLUMN not in article_author_df.columns
    ):
        return None

    author_articles: dict[str, set[str]] = defaultdict(set)
    author_cited_references: dict[str, set[str]] = defaultdict(set)
    citing_papers_by_cited_article: dict[str, set[str]] = defaultdict(set)
    author_journals: dict[str, set[str]] = defaultdict(set)
    author_coauthor_ids: dict[str, set[str]] = defaultdict(set)
    author_coauthor_names: dict[str, set[str]] = defaultdict(set)
    author_grant_numbers: dict[str, set[str]] = defaultdict(set)
    author_article_subject_codes: dict[str, set[int]] = defaultdict(set)
    author_article_subject_labels: dict[str, dict[int, str]] = defaultdict(dict)
    author_article_raw_subject_codes: dict[str, set[int]] = defaultdict(set)
    publication_codes: dict[str, dict[str, set[int]]] = defaultdict(dict)
    triplet_codes: dict[str, dict[str, set[int]]] = defaultdict(dict)

    author_id_column = next(
        (
            column
            for column in (ARTICLE_AUTHOR_ID_COLUMN, AUTHOR_SCOPUS_ID_COLUMN)
            if column in article_author_df.columns
        ),
        None,
    )
    if author_id_column is None:
        return None

    aliases = author_aliases or {}
    if candidate_author_ids:
        source_ids = candidate_author_ids | {
            old_id for old_id, current_id in aliases.items() if current_id in candidate_author_ids
        }
        article_author_df = filter_article_rows_to_candidate_authors(
            article_author_df=article_author_df,
            author_id_column=author_id_column,
            candidate_author_ids=source_ids,
        )
        if article_author_df.empty:
            return None

    # Address slots remain linked to their original author tokens and affiliations.
    address_rows = index_publication_address_rows(article_author_df) if index_addresses else {}
    article_author_df = attach_article_references(
        article_author_df=article_author_df,
        article_reference_df=article_reference_df,
        author_id_column=author_id_column,
    )
    publication_years = _index_publication_years(
        article_author_df, author_id_column, aliases, candidate_author_ids
    )

    grouped_articles = article_author_df.groupby(EID_COLUMN, dropna=True, sort=False)
    for _, article_rows in grouped_articles:
        row_dict = article_rows.iloc[0].to_dict()
        source_eid = normalize_identifier(row_dict.get(EID_COLUMN))
        cited_eids: set[str] = set()
        if CITED_EID in article_rows.columns:
            for value in article_rows[CITED_EID].tolist():
                cited_eids.update(parse_identifier_collection(value))
        author_ids: set[str] = set()
        for value in article_rows[author_id_column].tolist():
            author_ids.update(_publication_owner_ids(value, aliases))
        target_author_ids = author_ids
        if candidate_author_ids:
            target_author_ids = author_ids & candidate_author_ids
        journals = extract_publication_field_values(
            row_dict,
            exact_keys=(
                ARTICLE_JOURNAL,
                ARTICLE_SOURCE_TITLE,
                ARTICLE_SOURCE_TITLE_SHORT,
                ARTICLE_PUBLICATION_NAME,
            ),
            contains=(ARTICLE_JOURNAL, ARTICLE_SOURCE_TITLE, ARTICLE_SOURCE_TITLE_SHORT),
            normalizer=normalize_text,
        )
        grant_numbers = extract_publication_field_values(
            row_dict,
            exact_keys=(
                ARTICLE_GRANT_NUMBER,
                ARTICLE_GRANT_NUMBERS,
                ARTICLE_GRANT_ID,
                ARTICLE_FUND_NO_COLUMN,
            ),
            contains=("grant", "fund"),
            normalizer=normalize_identifier,
        )
        coauthor_names = extract_publication_field_values(
            row_dict,
            exact_keys=(ARTICLE_AUTHOR_NAMES,),
            contains=(ARTICLE_AUTHOR_NAMES,),
            normalizer=normalize_text,
        )
        raw_subject_codes = article_subject_area_codes(row_dict.get(SUBJECT_AREA_COLUMN))
        article_subject_labels = general_article_subject_areas(raw_subject_codes)
        article_subject_codes = set(article_subject_labels)

        for cited_eid in cited_eids:
            if source_eid and cited_eid:
                citing_papers_by_cited_article[cited_eid].add(source_eid)

        if not target_author_ids:
            continue

        if source_eid:
            if len(article_rows) == 1:
                _index_publication_codes(
                    publication_codes, target_author_ids, source_eid, raw_subject_codes
                )
            elif SUBJECT_AREA_COLUMN in article_rows:
                # A duplicate row may list a different author subset or different codes.
                for row_author_ids, subjects in zip(
                    article_rows[author_id_column], article_rows[SUBJECT_AREA_COLUMN], strict=True
                ):
                    _index_publication_codes(
                        publication_codes,
                        _publication_owner_ids(row_author_ids, aliases) & target_author_ids,
                        source_eid,
                        article_subject_area_codes(subjects),
                    )
            if SUBJECT_AREA_COLUMN in article_rows:
                # Keep picker-format normalization separate from the legacy pair inputs.
                for row_author_ids, subjects in zip(
                    article_rows[author_id_column], article_rows[SUBJECT_AREA_COLUMN], strict=True
                ):
                    if supplemental := parse_subject_area_triplet_codes(subjects):
                        owners = _publication_owner_ids(row_author_ids, aliases) & target_author_ids
                        _index_publication_codes(triplet_codes, owners, source_eid, supplemental)

        for author_id in target_author_ids:
            if source_eid:
                author_articles[author_id].add(source_eid)
            author_cited_references[author_id].update(cited_eids)
            author_journals[author_id].update(journals)
            author_coauthor_ids[author_id].update(author_ids - {author_id})
            author_coauthor_names[author_id].update(coauthor_names)
            author_grant_numbers[author_id].update(grant_numbers)
            author_article_subject_codes[author_id].update(article_subject_codes)
            author_article_subject_labels[author_id].update(article_subject_labels)
            author_article_raw_subject_codes[author_id].update(raw_subject_codes)

    add_cited_side_reference_edges(
        article_reference_df=article_reference_df,
        cited_article_ids=set().union(*author_articles.values()) if author_articles else set(),
        citing_papers_by_cited_article=citing_papers_by_cited_article,
    )

    if not any(
        [
            author_articles,
            author_cited_references,
            citing_papers_by_cited_article,
            author_journals,
            author_coauthor_ids,
            author_coauthor_names,
            author_grant_numbers,
            author_article_subject_codes,
        ]
    ):
        return None

    specific_shares = {}
    for author_id, works in publication_codes.items():
        specific = {eid: codes for eid, raw in works.items() if (codes := _specific_codes(raw))}
        if specific:
            specific_shares[author_id] = _fractional_specific_shares(
                specific, len(author_articles[author_id])
            )
    return PublicationEvidenceIndex(
        author_articles=dict(author_articles),
        author_cited_references=dict(author_cited_references),
        citing_papers_by_cited_article=dict(citing_papers_by_cited_article),
        author_journals=dict(author_journals),
        author_coauthor_ids=dict(author_coauthor_ids),
        author_coauthor_names=dict(author_coauthor_names),
        article_address_rows=address_rows,
        author_grant_numbers=dict(author_grant_numbers),
        author_article_subject_codes=dict(author_article_subject_codes),
        author_article_subject_labels=dict(author_article_subject_labels),
        author_article_raw_subject_codes=dict(author_article_raw_subject_codes),
        author_specific_asjc_shares=specific_shares,
        author_publication_asjc_codes=dict(publication_codes),
        author_aliases=aliases,
        author_publication_years=publication_years,
        author_publication_triplet_codes=dict(triplet_codes),
    )


def _index_publication_years(
    articles: pd.DataFrame,
    author_id_column: str,
    aliases: dict[str, str],
    candidate_author_ids: set[str] | None,
) -> dict[str, frozenset[int]]:
    """Index dated article rows without inferring years from profile bounds.

    :param articles: Source publication-author rows, with optional cover dates.
    :param author_id_column: Source column containing the publication owners.
    :param aliases: Resolved historical author IDs.
    :param candidate_author_ids: Optional restriction to current candidate IDs.
    :return: Deduplicated publication years by canonical author ID.
    """
    if ARTICLE_COVER_DATE not in articles:
        return {}
    years = pd.to_datetime(
        articles[ARTICLE_COVER_DATE].astype("string"), format="ISO8601", errors="coerce", utc=True
    ).dt.year
    by_author: dict[str, set[int]] = defaultdict(set)
    for eid, owners, year in zip(
        articles[EID_COLUMN], articles[author_id_column], years, strict=True
    ):
        if pd.isna(year) or not normalize_identifier(eid):
            continue
        author_ids = _publication_owner_ids(owners, aliases)
        if candidate_author_ids:
            author_ids &= candidate_author_ids
        for author_id in author_ids:
            by_author[author_id].add(int(year))
    return {author_id: frozenset(values) for author_id, values in by_author.items()}


def _publication_owner_ids(value: object, aliases: dict[str, str]) -> set[str]:
    """Return unique canonical owners without changing the source author list."""
    owners = parse_identifier_collection(value)
    return {aliases.get(owner, owner) for owner in owners} if aliases else owners


def _index_publication_codes(
    index: dict[str, dict[str, set[int]]],
    author_ids: set[str],
    eid: str,
    codes: set[int],
) -> None:
    if codes:
        for author_id in author_ids:
            index[author_id].setdefault(eid, set()).update(codes)


def _specific_codes(codes: set[int]) -> set[int]:
    return {code for code in codes if asjc_entry(code) and not is_level_two_asjc_code(code)}


def _fractional_specific_shares(
    codes_by_eid: dict[str, set[int]], publication_count: int
) -> dict[int, float]:
    """Weight each classified EID once, keeping unclassified EIDs in the denominator.

    :param codes_by_eid: Deduplicated, nonempty specific code sets by EID.
    :param publication_count: Distinct EID count, including unclassified EIDs.
    :return: Specific-code shares of the entire publication portfolio.
    """
    counts: dict[int, float] = defaultdict(float)
    for codes in codes_by_eid.values():
        fraction = 1 / len(codes)
        for code in codes:
            counts[code] += fraction
    return {code: weight / publication_count for code, weight in counts.items()}


def filter_article_rows_to_candidate_authors(
    *,
    article_author_df: pd.DataFrame,
    author_id_column: str,
    candidate_author_ids: set[str],
) -> pd.DataFrame:
    """Keep publication rows containing at least one candidate author.

    :param article_author_df: Article-author table to filter.
    :param author_id_column: Column containing one or more author IDs.
    :param candidate_author_ids: IDs retained in the evidence index.
    :return: Filtered rows in their original order.
    """
    if not candidate_author_ids:
        return article_author_df
    mask = article_author_df[author_id_column].map(
        lambda value: bool(parse_identifier_collection(value) & candidate_author_ids)
    )
    return article_author_df.loc[mask].reset_index(drop=True)


def add_cited_side_reference_edges(
    *,
    article_reference_df: pd.DataFrame | None,
    cited_article_ids: set[str],
    citing_papers_by_cited_article: dict[str, set[str]],
) -> None:
    """Index external papers citing candidate articles for co-citation evidence.

    :param article_reference_df: Citation-edge table.
    :param cited_article_ids: Candidate-owned articles to search for.
    :param citing_papers_by_cited_article: Mutable citation index to update.
    """
    if (
        article_reference_df is None
        or article_reference_df.empty
        or not cited_article_ids
        or not {CITING_EID, CITED_EID}.issubset(article_reference_df.columns)
    ):
        return
    references = article_reference_df.loc[:, [CITING_EID, CITED_EID]].copy()
    references[CITING_EID] = normalized_identifier_series(references[CITING_EID])
    references[CITED_EID] = normalized_identifier_series(references[CITED_EID])
    references = references[
        references[CITING_EID].ne("") & references[CITED_EID].isin(cited_article_ids)
    ]
    for cited_eid, citing_eids in references.groupby(CITED_EID)[CITING_EID]:
        citing_papers_by_cited_article[cited_eid].update(citing_eids)


def article_subject_area_codes(value: object) -> set[int]:
    """Parse article subject codes without losing their original specificity.

    :param value: Serialized or structured subject-area value.
    :return: Unique reported codes, without derived parents.
    """
    if isinstance(value, dict):
        value = [value]
    if isinstance(value, list):
        return {
            code
            for entry in value
            if isinstance(entry, dict)
            and (code := parse_subject_area_code(entry.get("code"))) is not None
        }
    return {area.code for area in parse_subject_areas(str(value)) if area.code is not None}


def general_article_subject_areas(codes: set[int]) -> dict[int, str]:
    """Preserve the parent-category view of article evidence for selection.

    :param codes: Original article subject codes.
    :return: Parent-code to description mapping.
    """
    result: dict[int, str] = {}
    for code in codes:
        parent_code = level_two_asjc_code(code)
        if parent_code is None:
            continue
        taxonomy_entry = asjc_entry(parent_code)
        if taxonomy_entry is not None:
            result[parent_code] = taxonomy_entry.description
    return dict(sorted(result.items()))


def parse_subject_area_code(value: object) -> int | None:
    """Parse a finite integral ASJC code while excluding zero.

    :param value: Candidate code value.
    :return: Integral nonzero code, or ``None`` for invalid values.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        numeric_code = float(str(value).strip())
    except ValueError:
        return None
    if not numeric_code.is_integer():
        return None
    code = int(numeric_code)
    return code if code != 0 else None


def attach_article_references(
    *,
    article_author_df: pd.DataFrame,
    article_reference_df: pd.DataFrame | None,
    author_id_column: str,
) -> pd.DataFrame:
    """Attach cited references to author-article rows via `eid -> citing_eid`.

    The article-author table remains the source of author/article ownership. The
    reference table is only an edge list from citing article to cited article.

    :param article_author_df: Article ownership rows.
    :param article_reference_df: Optional citation edges.
    :param author_id_column: Author identifier column in the ownership table.
    :return: Ownership rows with cited-reference values attached.
    """
    article_author_df = article_author_df.copy()
    article_author_df[EID_COLUMN] = normalized_identifier_series(
        series=article_author_df[EID_COLUMN]
    )

    if article_reference_df is None or article_reference_df.empty:
        return article_author_df
    if not {CITING_EID, CITED_EID}.issubset(article_reference_df.columns):
        return article_author_df

    article_keys = article_author_df.loc[:, [EID_COLUMN, author_id_column]].dropna(
        subset=[EID_COLUMN]
    )
    if article_keys.empty:
        return article_author_df

    references = article_reference_df.loc[:, [CITING_EID, CITED_EID]].copy()
    references[CITING_EID] = normalized_identifier_series(references[CITING_EID])
    references[CITED_EID] = normalized_identifier_series(references[CITED_EID])
    references = references[(references[CITING_EID] != "") & (references[CITED_EID] != "")]
    references = references.drop_duplicates()
    if references.empty:
        return article_author_df

    reference_rows = article_keys.merge(
        references,
        left_on=EID_COLUMN,
        right_on=CITING_EID,
        how="inner",
        copy=False,
    )
    if reference_rows.empty:
        return article_author_df

    reference_rows = reference_rows.loc[:, [EID_COLUMN, author_id_column, CITED_EID]]
    reference_rows = reference_rows.drop_duplicates()

    return pd.concat([article_author_df, reference_rows], ignore_index=True, sort=False)


def normalized_identifier_series(series: pd.Series) -> pd.Series:
    """Normalize identifier values in a Series while preserving its index.

    :param series: Source identifier values.
    :return: Normalized string identifiers with empty missing values.
    """
    return series.map(normalize_identifier).fillna("")


def is_general_first_name(name: str, context: ScoringContext | None) -> bool:
    """Return whether a shared first name should receive the lower common-name score.

    :param name: Given-name token to check.
    :param context: Optional corpus frequency index.
    :return: Whether the token is classified as general/common.
    """
    canonical = canonical_first_name(name)
    if not canonical or context is None or context.first_name_index is None:
        return True
    return canonical in context.first_name_index.general_names
