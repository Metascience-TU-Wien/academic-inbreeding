# Copyright © 2026 TU Wien

"""DataFrame preparation helpers for disambiguation inputs."""

from __future__ import annotations

import pandas as pd

from acib.constants import EID, GIVEN_NAME, RESEARCHER_ID, SURNAME
from acib.name_disambiguation.constants import (
    CANONICAL_GIVEN_NAME,
    CANONICAL_INITIALS,
    CANONICAL_NAME,
    CANONICAL_SURNAME,
    SUBJECT_AREAS_PARSED,
)
from acib.name_disambiguation.parsing import canonical_name_parts, prepare_author_frame
from acib.name_matching.constants import NAME

_PREPARED_AUTHOR_COLUMNS = {
    CANONICAL_NAME,
    CANONICAL_SURNAME,
    CANONICAL_GIVEN_NAME,
    CANONICAL_INITIALS,
    SUBJECT_AREAS_PARSED,
}


def prepare_author_candidates(author_df: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize candidates and retain only ambiguous researcher batches.

    :param author_df: Matched researcher-author candidate rows.
    :return: Prepared rows belonging to researcher IDs with multiple candidates.
    """
    prepared = prepare_disambiguation_author_frame(author_df)
    if RESEARCHER_ID not in prepared.columns:
        return prepared.reset_index(drop=True)
    ambiguous = prepared.groupby(RESEARCHER_ID)[EID].transform("size").gt(1)
    return prepared.loc[ambiguous].reset_index(drop=True)


def prepare_disambiguation_author_frame(author_df: pd.DataFrame) -> pd.DataFrame:
    """Return a canonical author frame, preserving already-prepared inputs.

    :param author_df: Matched author rows, possibly containing nullable numeric columns.
    :return: Canonical author rows with missing source values represented as empty strings.
    """
    if _PREPARED_AUTHOR_COLUMNS.issubset(author_df.columns):
        return author_df.copy().reset_index(drop=True)
    # Stringify before filling so nullable integers accept the empty-string sentinel.
    string_frame = author_df.astype("string").fillna("").astype(str)
    return prepare_author_frame(string_frame)


def original_given_name_corpus(author_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare just the names needed to preserve the original common-name cutoff.

    :param author_df: Candidate rows before resolving historical IDs.
    :return: Original canonical given names under the frequency input column.
    """
    if _PREPARED_AUTHOR_COLUMNS.issubset(author_df.columns):
        return author_df[CANONICAL_GIVEN_NAME].to_frame(name=GIVEN_NAME)
    source = author_df.reindex(columns=[NAME, SURNAME, GIVEN_NAME]).astype("string").fillna("")
    names = [
        canonical_name_parts(name, surname, given)[1]
        for name, surname, given in source.itertuples(index=False, name=None)
    ]
    return pd.DataFrame({GIVEN_NAME: names})
