# Copyright © 2026 TU Wien

"""Index article ownership and publication evidence by author."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import (
    dataclass,
    field,
)

import pandas as pd

from acib.constants import (
    ARTICLE_COVER_DATE,
    AUTHOR_ID as AUTHOR_SCOPUS_ID_COLUMN,
    EID as EID_COLUMN,
    SUBJECT_AREAS as SUBJECT_AREA_COLUMN,
)
from acib.name_disambiguation.affiliations.addresses import (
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
    CITED_EID,
)
from acib.name_disambiguation.parsing import parse_subject_area_triplet_codes
from acib.name_disambiguation.scoring.common import (
    extract_publication_field_values,
    normalize_identifier,
    normalize_text,
    parse_identifier_collection,
)

from .references import (
    add_cited_side_reference_edges,
    attach_article_references,
)
from .subjects import (
    _fractional_specific_shares,
    _index_publication_codes,
    _specific_codes,
    article_subject_area_codes,
    general_article_subject_areas,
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
