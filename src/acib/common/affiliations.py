# Copyright © 2026 TU Wien

"""Shared affiliation parent precedence and university lookup."""

from collections.abc import Mapping

import pandas as pd

from acib.constants import AFFILIATION_PARENT_COLUMNS


def lookup_university_affiliation_ids(name: str, mapping: Mapping[str, list[int]]) -> list[int]:
    """Look up a prepared university name, preferring an exact key.

    :param name: University name after any caller-specific preparation.
    :param mapping: University names and their raw Scopus affiliation IDs.
    :return: IDs from the exact or first casefold match, or an empty list.
    """
    exact = mapping.get(name)
    if exact is not None:
        return exact
    folded = name.casefold()
    return next((ids for key, ids in mapping.items() if key.casefold() == folded), [])


def current_affiliation_mask(flags: pd.Series) -> pd.Series:
    """Recognize the established affirmative Scopus current-affiliation flag spellings.

    :param flags: Values in the source current-affiliation column.
    :return: Boolean mask selecting explicitly current links.
    """
    return flags.astype("string").str.strip().str.lower().isin({"true", "1", "yes", "y"})


def select_affiliation_parent_ids(affiliations: pd.DataFrame) -> pd.Series:
    """Choose one explicit parent per row using the established source precedence.

    :param affiliations: Rows whose parent columns have been normalized by the caller.
    :return: Preferred parent identifiers, without a direct-ID fallback or traversal.
    """
    columns = affiliations.reindex(columns=list(AFFILIATION_PARENT_COLUMNS))
    populated = [column for column in AFFILIATION_PARENT_COLUMNS if columns[column].notna().any()]
    first, *remaining = populated or [AFFILIATION_PARENT_COLUMNS[0]]
    parents = columns[first]
    for column in remaining:
        parents = parents.combine_first(columns[column])
    return parents
