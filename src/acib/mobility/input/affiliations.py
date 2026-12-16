# Copyright © 2026 TU Wien

"""Pair publication and affiliation slots and resolve parent affiliations."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed,
)
from math import ceil
from typing import Any

import numpy as np
import pandas as pd

from acib.common.affiliations import select_affiliation_parent_ids
from acib.constants import (
    AFFILIATION_ID,
    AFFILIATION_ID_PARENT,
    AFFILIATION_ID_PARENT_CHATGPT,
    AFFILIATION_ID_PARENT_SPLINK_CHATGPT,
    AFFILIATION_PARENT_COLUMNS,
    AFFILIATION_PARENT_SOURCE,
    AFFILIATION_UMBRELLA_ID,
)
from acib.mobility.constants import (
    AFFILIATION_PREFERRED_NAME,
    ARTICLE_AFFILIATION_ID,
    ARTICLE_AFFILIATION_INDEX,
    UNMAPPED_AFFILIATION_ID,
)
from acib.name_disambiguation.constants import AUTHOR_IDS as ARTICLE_AUTHOR_ID
from acib.name_matching.constants import NAME

from ._parsing import (
    coerce_int_column,
    ensure_column,
)

_PARALLEL_INDEX = "_parallel_gdf_index"
_ARTICLE_ROW_ID = "article_id"
_AUTHOR_SEPARATOR = r"[;,]"
_MULTIPLE_AFFILIATION_SEPARATOR = "-"


def clean_affiliations(affiliations: pd.DataFrame) -> pd.DataFrame:
    """Normalize parent precedence and preferred affiliation names."""
    result = affiliations.copy()
    for column in (
        AFFILIATION_ID_PARENT,
        AFFILIATION_PARENT_SOURCE,
        AFFILIATION_ID_PARENT_CHATGPT,
        AFFILIATION_ID_PARENT_SPLINK_CHATGPT,
        AFFILIATION_UMBRELLA_ID,
    ):
        ensure_column(result, column, np.nan)
    for column in AFFILIATION_PARENT_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result[AFFILIATION_ID_PARENT] = select_affiliation_parent_ids(result)
    if AFFILIATION_PREFERRED_NAME not in result:
        result[AFFILIATION_PREFERRED_NAME] = result.get(NAME)
    else:
        fallback = result.get(NAME, pd.Series(pd.NA, index=result.index))
        result[AFFILIATION_PREFERRED_NAME] = result[AFFILIATION_PREFERRED_NAME].combine_first(
            fallback
        )
    return result


def explode_articles_to_author_affiliations(
    articles: pd.DataFrame, affiliations: pd.DataFrame, *, max_workers: int = 3
) -> pd.DataFrame:
    """Explode publication authors and resolve affiliation parents and positions."""
    affiliation_map = get_affiliation_id_map(affiliations)
    article_authors = get_articles_per_author(articles)
    return parallelize_dataframe(
        apply_parent_affiliation_id_and_idx,
        article_authors,
        affiliation_map=affiliation_map,
        chunk_size=5000,
        max_workers=max_workers,
    )


def get_articles_per_author(article_df: pd.DataFrame) -> pd.DataFrame:
    """Explode parallel author and affiliation lists using source delimiters."""
    frame = article_df.copy()
    if AFFILIATION_ID in frame:
        frame = frame.rename(columns={AFFILIATION_ID: ARTICLE_AFFILIATION_ID})
    frame[_ARTICLE_ROW_ID] = np.arange(len(frame))
    columns = [ARTICLE_AFFILIATION_ID]
    if ARTICLE_AUTHOR_ID in frame:
        columns.append(ARTICLE_AUTHOR_ID)
    for column in columns:
        frame.loc[:, column] = frame[column].str.split(_AUTHOR_SEPARATOR)
    frame = frame.explode(column=columns, ignore_index=True)
    frame = frame[frame[ARTICLE_AFFILIATION_ID] != ""]
    return frame[frame[ARTICLE_AFFILIATION_ID].notnull()].reset_index(drop=True)


def get_affiliation_id_map(affiliations: pd.DataFrame) -> dict[Any, Any]:
    """Build a child-to-parent mapping for nonmissing parent relationships."""
    if AFFILIATION_ID_PARENT not in affiliations:
        return {}
    parents = affiliations.loc[
        affiliations[AFFILIATION_ID_PARENT].notna(), [AFFILIATION_ID, AFFILIATION_ID_PARENT]
    ]
    if parents.empty:
        return {}
    parents = parents.copy()
    parents[AFFILIATION_ID_PARENT] = parents[AFFILIATION_ID_PARENT].astype("int64")
    return parents.set_index(AFFILIATION_ID)[AFFILIATION_ID_PARENT].to_dict()


def apply_parent_affiliation_id_and_idx(
    article_author_df: pd.DataFrame, affiliation_map: dict[Any, Any]
) -> pd.DataFrame:
    """Resolve affiliation IDs to parent IDs while preserving original IDs."""
    frame = article_author_df.copy()
    frame[UNMAPPED_AFFILIATION_ID] = frame[ARTICLE_AFFILIATION_ID]
    frame[ARTICLE_AFFILIATION_INDEX] = frame[ARTICLE_AFFILIATION_ID].apply(
        lambda value: _get_parent_affiliation_idx(value, affiliation_map)
    )
    frame[ARTICLE_AFFILIATION_ID] = frame[ARTICLE_AFFILIATION_ID].apply(
        lambda value: _get_parent_affiliation_id(value, affiliation_map)
    )
    return frame


def _parent_ids(value: str, affiliation_map: dict[Any, Any]) -> np.ndarray:
    """Resolve delimited affiliation IDs to their mapped parent IDs.

    :param value: Delimited affiliation identifiers.
    :param affiliation_map: Child-to-parent affiliation mapping.
    :return: Array of unique resolved identifiers.
    """
    ids = np.asarray(value.split(_MULTIPLE_AFFILIATION_SEPARATOR)).astype(np.int64)
    return np.asarray(list({affiliation_map.get(identifier, identifier) for identifier in ids}))


def _get_parent_affiliation_idx(value: str, affiliation_map: dict[Any, Any]) -> dict[Any, Any]:
    """Map sorted parent IDs to their positions in source order.

    :param value: Delimited affiliation identifiers.
    :param affiliation_map: Child-to-parent affiliation mapping.
    :return: Parent identifier-to-position mapping.
    """
    ids = _parent_ids(value, affiliation_map)
    sorted_ids = sorted(ids)
    return dict(zip(sorted_ids, list(np.argsort(ids))))


def _get_parent_affiliation_id(value: str, affiliation_map: dict[Any, Any]) -> list[np.int64]:
    """Return sorted resolved parent affiliation IDs.

    :param value: Delimited affiliation identifiers.
    :param affiliation_map: Child-to-parent affiliation mapping.
    :return: Sorted parent identifiers.
    """
    return list(np.array(sorted(_parent_ids(value, affiliation_map))).astype(np.int64))


def explode_affiliations(article_authors: pd.DataFrame) -> pd.DataFrame:
    """Return one row per affiliation and coerce affiliation IDs to int64."""
    frame = article_authors.explode(ARTICLE_AFFILIATION_ID).reset_index(drop=True)
    frame = coerce_int_column(frame, ARTICLE_AFFILIATION_ID)
    frame = frame.dropna(subset=[ARTICLE_AFFILIATION_ID]).copy()
    frame[ARTICLE_AFFILIATION_ID] = frame[ARTICLE_AFFILIATION_ID].astype("int64")
    return frame


def parallelize_dataframe(
    function: Callable[..., pd.DataFrame],
    frame: pd.DataFrame,
    *,
    chunk_size: int,
    max_workers: int,
    **kwargs: Any,
) -> pd.DataFrame:
    """Apply a DataFrame transform sequentially or over ordered process chunks.

    :param function: Row-preserving transform applied to each DataFrame chunk.
    :param frame: Input rows to transform.
    :param chunk_size: Target number of rows in each process chunk.
    :param max_workers: Maximum number of worker processes.
    :param kwargs: Additional keyword arguments forwarded to the transform.
    :return: Transformed rows in their original index order when chunk indices
        are present in the transformed frames.
    """
    if frame.empty:
        return frame
    number_of_chunks = ceil(len(frame) / chunk_size)
    if max_workers <= 1 or number_of_chunks <= 2:
        return function(frame, **kwargs)
    chunks = max(int(len(frame) / chunk_size), 1)
    size = len(frame) // chunks + (len(frame) % chunks > 0)
    pieces = [frame.iloc[start : start + size].copy() for start in range(0, len(frame), size)]
    for piece in pieces:
        piece[_PARALLEL_INDEX] = piece.index
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(function, piece, **kwargs) for piece in pieces]
        output = pd.concat(
            [future.result() for future in as_completed(futures)],
            ignore_index=True,
        )
    if _PARALLEL_INDEX in output.columns:
        return (
            output.set_index(output[_PARALLEL_INDEX])
            .sort_index()
            .drop(columns=[_PARALLEL_INDEX], errors="ignore")
            .copy()
        )
    return output.reset_index(drop=True)
