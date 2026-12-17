# Copyright © 2026 TU Wien

"""Match researcher and author names exactly after normalization (P1)."""

from __future__ import annotations

import pandas as pd

from acib.name_matching.constants import (
    AUTHOR_NAME,
    RESEARCHER_NAME,
)

_EXACT_NAME_COLUMN = "_exact"


def exact_name_merge(researcher_df: pd.DataFrame, author_df: pd.DataFrame) -> pd.DataFrame:
    """Merge names equal after lowercase and surrounding-whitespace normalization.

    :param researcher_df: Researcher records.
    :param author_df: Author candidate records.
    :return: Inner-joined exact matches.
    """
    researcher, author = researcher_df.copy(), author_df.copy()
    researcher[_EXACT_NAME_COLUMN] = (
        researcher[RESEARCHER_NAME].astype("string").str.lower().str.strip()
    )
    author[_EXACT_NAME_COLUMN] = author[AUTHOR_NAME].astype("string").str.lower().str.strip()
    return researcher.merge(author, on=_EXACT_NAME_COLUMN, how="inner")
