# Copyright © 2026 TU Wien

"""Join researcher identities to publications and retain authorship roles."""

from __future__ import annotations

from typing import Any

import pandas as pd

from acib.constants import (
    EID,
    PP_TOP_10,
    PRIMARY_FIELD,
    RESEARCHER_ID,
)
from acib.mobility.constants import (
    IS_INBREEDING_PROXY,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREA_PUBLICATION_COUNTS as ARTICLE_GENERAL_ASJC_COUNTS,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS as ARTICLE_ASJC_FIELD_COLUMN,
)
from acib.mobility.inbreeding import (
    article_general_asjc_subject_area_publication_counts,
)
from acib.name_disambiguation.constants import (
    AUTHOR_IDS,
    SELECTED_AUTHOR_IDS,
    SELECTED_DISAMBIGUATED_CLUSTER_ID as SELECTED_CLUSTER_ID,
)
from acib.regression.authorship.positions import (
    AuthorshipPosition,
    publication_authorship_positions,
)
from acib.regression.constants import (
    AUTHOR_ARTICLE_COLUMNS,
    AUTHORSHIP_POSITIONS,
    PRIMARY_FIELD_SHARE,
    PROFESSOR_ARTICLE_OUTPUT_COLUMNS,
)

from .aggregation import (
    broad_subject_publication_counts,
    primary_asjc_field,
)
from .publications import (
    _ORDERED_PUBLICATION_AUTHOR_SLOTS,
    _PUBLICATION_AUTHOR_IDS,
    author_identifier_values,
    normalize_author_identifier,
)

_SELECTED_AUTHOR_ID_SET = "_selected_author_id_set"


def merge_author_article_regression_data(
    *, author_articles: pd.DataFrame, authors: pd.DataFrame
) -> pd.DataFrame:
    """Merge researcher and article data, then apply the impact-data filter.

    :param author_articles: Prepared publication-author records.
    :param authors: Filtered researcher records.
    :return: Publication records retained for regression aggregation.
    """
    merged = merge_professor_article_data(author_articles=author_articles, authors=authors)
    return filter_regression_article_impacts(merged)


def filter_regression_article_impacts(data: pd.DataFrame) -> pd.DataFrame:
    """Retain records with an available top-10 impact indicator when present.

    :param data: Merged publication-level records.
    :return: Filtered records with a fresh integer index.
    """
    result = data.copy()
    if PP_TOP_10 in result.columns:
        result = result[result[PP_TOP_10].notna()]
    return result.reset_index(drop=True)


def merge_professor_article_data(
    *, author_articles: pd.DataFrame, authors: pd.DataFrame
) -> pd.DataFrame:
    """Join article rows to author identities and remove duplicate professor-publication pairs.

    :param author_articles: Prepared publication-author records.
    :param authors: Prepared researcher summaries.
    :return: Joined, deduplicated professor-publication rows.
    """
    available = [column for column in AUTHOR_ARTICLE_COLUMNS if column in author_articles]
    if _PUBLICATION_AUTHOR_IDS in author_articles:
        available.append(_PUBLICATION_AUTHOR_IDS)
    has_author_slots = _ORDERED_PUBLICATION_AUTHOR_SLOTS in author_articles
    if has_author_slots:
        available.append(_ORDERED_PUBLICATION_AUTHOR_SLOTS)
        selected_ids = (
            authors[SELECTED_AUTHOR_IDS].map(_normalized_selected_author_ids)
            if SELECTED_AUTHOR_IDS in authors
            else None
        )
        authors = authors.assign(**{_SELECTED_AUTHOR_ID_SET: selected_ids})
    lookup = author_merge_frame(authors)
    candidates = author_articles[AUTHOR_IDS].isin(lookup[AUTHOR_IDS]).to_numpy(copy=True)
    if not candidates.all():
        # A single unmatched row preserves the old left join's nulls and dtype
        # promotion. It is discarded by the same status filter as before.
        candidates[candidates.argmin()] = True
    merged = author_articles.loc[candidates, available].merge(lookup, on=AUTHOR_IDS, how="left")
    merged = restore_article_asjc_field_column(merged)
    merged = merged[merged[IS_INBREEDING_PROXY].notna()].copy()
    publication_keys = [
        column
        for column in professor_publication_key_columns(merged)
        if column not in {_ORDERED_PUBLICATION_AUTHOR_SLOTS, _SELECTED_AUTHOR_ID_SET}
    ]
    merged = merged.drop_duplicates(publication_keys)
    if has_author_slots:
        merged[AUTHORSHIP_POSITIONS] = [
            _professor_authorship_positions(slots, selected, matched)
            for slots, selected, matched in merged[
                [_ORDERED_PUBLICATION_AUTHOR_SLOTS, _SELECTED_AUTHOR_ID_SET, AUTHOR_IDS]
            ].itertuples(index=False, name=None)
        ]
        merged = merged.drop(columns=[_ORDERED_PUBLICATION_AUTHOR_SLOTS, _SELECTED_AUTHOR_ID_SET])
    merged["is_inbred"] = merged[IS_INBREEDING_PROXY]
    merged = add_author_subject_summary_from_articles(merged)
    return merged.reset_index(drop=True)


def _normalized_selected_author_ids(value: Any) -> frozenset[str]:
    return frozenset(
        identifier
        for raw in author_identifier_values(value)
        if (identifier := normalize_author_identifier(raw)) is not None
    )


def _professor_authorship_positions(
    slots: list[str] | None, selected: frozenset[str] | None, matched: str
) -> list[AuthorshipPosition]:
    """Annotate selected or legacy matched IDs in the retained publication row.

    :param slots: Harmonized slots in source order, or no known order.
    :param selected: Explicit cluster members, absent only on legacy inputs.
    :param matched: Author ID already joined to the researcher on the retained row.
    :return: All matching roles; an empty list when there is no position evidence.
    """
    if slots is None:
        return []
    return publication_authorship_positions(
        [normalize_author_identifier(slot) for slot in slots],
        selected if selected is not None else {matched},
    )


def restore_article_asjc_field_column(data: pd.DataFrame) -> pd.DataFrame:
    """Restore the article-side ASJC field following a merge suffix collision.

    :param data: Merged article-author data.
    :return: Data with the article field under its canonical column name.
    """
    article_column = f"{ARTICLE_ASJC_FIELD_COLUMN}_x"
    author_column = f"{ARTICLE_ASJC_FIELD_COLUMN}_y"
    if ARTICLE_ASJC_FIELD_COLUMN in data.columns or article_column not in data.columns:
        return data
    result = data.rename(columns={article_column: ARTICLE_ASJC_FIELD_COLUMN})
    return result.drop(columns=[author_column]) if author_column in result.columns else result


def author_merge_frame(authors: pd.DataFrame) -> pd.DataFrame:
    """Build identifier aliases used to match article rows to author summaries.

    :param authors: Prepared researcher summary records.
    :return: Deduplicated lookup rows keyed by normalized author ID.
    :raises KeyError: If no supported author identifier column is available.
    """
    frames = [author_id_lookup_frame(authors=authors, column=AUTHOR_IDS)]
    frames.append(author_id_lookup_frame(authors=authors, column=SELECTED_CLUSTER_ID))
    frames.append(selected_author_ids_lookup_frame(authors=authors))
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        raise KeyError("Author data must contain an author identifier column for merging.")
    return (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=[AUTHOR_IDS])
        .drop_duplicates(subset=[AUTHOR_IDS, *author_identity_columns(authors)])
        .reset_index(drop=True)
    )


def author_id_lookup_frame(*, authors: pd.DataFrame, column: str) -> pd.DataFrame:
    """Create normalized author-ID lookup rows from one identifier column.

    :param authors: Researcher records.
    :param column: Identifier column to normalize.
    :return: Copy with canonical ``author_ids``, or an empty frame if unavailable.
    """
    if column not in authors.columns:
        return pd.DataFrame()
    result = authors.copy()
    result[AUTHOR_IDS] = result[column].map(normalize_author_identifier)
    return result


def selected_author_ids_lookup_frame(*, authors: pd.DataFrame) -> pd.DataFrame:
    """Expand and normalize the selected author-ID collection for lookup.

    :param authors: Researcher records.
    :return: One row per normalized selected author ID.
    """
    if SELECTED_AUTHOR_IDS not in authors.columns:
        return pd.DataFrame()
    result = authors.copy()
    result[AUTHOR_IDS] = result[SELECTED_AUTHOR_IDS].map(author_identifier_values)
    result = result.explode(AUTHOR_IDS, ignore_index=True)
    result[AUTHOR_IDS] = result[AUTHOR_IDS].map(normalize_author_identifier)
    return result


def author_identity_columns(authors: pd.DataFrame) -> list[str]:
    """Return available stable researcher identity columns.

    :param authors: Researcher records.
    :return: Identity columns used to preserve distinct author matches.
    """
    return [column for column in (SELECTED_CLUSTER_ID, RESEARCHER_ID) if column in authors.columns]


def professor_publication_key_columns(data: pd.DataFrame) -> list[str]:
    """Choose the researcher-publication de-duplication key used by the source.

    :param data: Joined professor-publication rows.
    :return: Researcher and EID columns, or all columns if a key is unavailable.
    """
    professor_column = next(
        (column for column in (RESEARCHER_ID, SELECTED_CLUSTER_ID, AUTHOR_IDS) if column in data),
        None,
    )
    if professor_column is None or EID not in data.columns:
        return list(data.columns)
    return [professor_column, EID]


def add_author_subject_summary_from_articles(data: pd.DataFrame) -> pd.DataFrame:
    """Derive primary and broad subject summaries from each professor's articles.

    :param data: Joined professor-publication records.
    :return: Records with article-derived subject summaries when absent.
    """
    if PRIMARY_FIELD in data.columns or ARTICLE_ASJC_FIELD_COLUMN not in data.columns:
        return data
    key_columns = professor_publication_key_columns(data)
    if not key_columns:
        return data
    professor_column = key_columns[0]
    rows = []
    for professor_id, group in data.groupby(professor_column, sort=False, dropna=False):
        counts = article_general_asjc_subject_area_publication_counts(group)
        primary_field, primary_field_share = primary_asjc_field(counts)
        rows.append(
            {
                professor_column: professor_id,
                ARTICLE_GENERAL_ASJC_COUNTS: counts,
                PRIMARY_FIELD: primary_field,
                PRIMARY_FIELD_SHARE: primary_field_share,
                **broad_subject_publication_counts(counts),
            }
        )
    return data.merge(pd.DataFrame(rows), on=professor_column, how="left")


def select_professor_article_output_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Select the stable professor-publication output schema.

    :param data: Joined professor-publication rows.
    :return: Copy restricted to available output schema columns in canonical order.
    """
    columns = [column for column in PROFESSOR_ARTICLE_OUTPUT_COLUMNS if column in data]
    return data.loc[:, columns].copy()
