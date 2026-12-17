# Copyright © 2026 TU Wien

"""Match surnames with contained given names (P2)."""

from __future__ import annotations

import pandas as pd

from acib.common.names import split_name
from acib.name_matching.constants import (
    _SPLIT_GIVEN_NAME_COLUMN,
    _SPLIT_SURNAME_COLUMN,
    AUTHOR_NAME,
    RESEARCHER_NAME,
)


def _split_name_column(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    if frame.empty:
        frame[[_SPLIT_SURNAME_COLUMN, _SPLIT_GIVEN_NAME_COLUMN]] = None
    else:
        frame[[_SPLIT_SURNAME_COLUMN, _SPLIT_GIVEN_NAME_COLUMN]] = frame[column].apply(
            lambda value: pd.Series(split_name(value))
        )
    return frame


def containment_name_merge(researcher_df: pd.DataFrame, author_df: pd.DataFrame) -> pd.DataFrame:
    """Match equal surnames when one given-name token set contains the other.

    :param researcher_df: Researcher records.
    :param author_df: Author candidate records.
    :return: Rows satisfying the containment rule.
    """
    researcher = _split_name_column(researcher_df.copy(), RESEARCHER_NAME)
    author = _split_name_column(author_df.copy(), AUTHOR_NAME)
    candidates = researcher.merge(author, on=_SPLIT_SURNAME_COLUMN, how="inner")
    if candidates.empty:
        return candidates
    contained = candidates.apply(
        lambda row: _given_name_contained(
            row[f"{_SPLIT_GIVEN_NAME_COLUMN}_x"], row[f"{_SPLIT_GIVEN_NAME_COLUMN}_y"]
        ),
        axis=1,
    )
    return candidates.loc[contained]


def _given_name_contained(left: str, right: str) -> bool:
    left_tokens, right_tokens = set(left.split()), set(right.split())
    return bool(
        left_tokens
        and right_tokens
        and (left_tokens.issubset(right_tokens) or right_tokens.issubset(left_tokens))
    )
