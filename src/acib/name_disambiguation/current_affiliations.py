# Copyright © 2026 TU Wien

"""Resolve current profile affiliations for pair scoring and final selection."""

from dataclasses import dataclass

import pandas as pd

from acib.common.affiliations import (
    current_affiliation_mask,
    select_affiliation_parent_ids,
)
from acib.constants import AFFILIATION_ID, AFFILIATION_PARENT_COLUMNS, AUTHOR_ID
from acib.name_matching.constants import CURRENT_AFFILIATION
from acib.schemas.affiliations import parse_nullable_affiliation_ids


@dataclass(frozen=True, slots=True)
class CurrentAffiliations:
    """Current Scopus affiliations and their separately resolved parents.

    :param direct: Original Scopus IDs from rows flagged current.
    :param parents: Canonical parent IDs resolved only from the direct IDs.
    """

    direct: frozenset[str]
    parents: frozenset[str]


type CurrentAffiliationIndex = dict[str, CurrentAffiliations]
_NO_CURRENT_AFFILIATIONS = CurrentAffiliations(frozenset(), frozenset())


def lookup_current_affiliations(
    index: CurrentAffiliationIndex | None, author_id: str
) -> CurrentAffiliations | None:
    """Distinguish unavailable source links from an author without current links.

    :param index: Current affiliations from the original profile export, if available.
    :param author_id: Exact active Scopus author ID.
    :return: Source evidence, or ``None`` only when the entire index is unavailable.
    """
    return None if index is None else index.get(author_id, _NO_CURRENT_AFFILIATIONS)


def index_current_affiliations(
    profiles: pd.DataFrame, hierarchy: pd.DataFrame | None
) -> CurrentAffiliationIndex | None:
    """Index original profile links without inheriting historical or article affiliations.

    :param profiles: Matched rows from the configured original Scopus candidate CSV.
    :param hierarchy: Validated GeoPackage layer, when configured.
    :return: Author-indexed evidence, or ``None`` for legacy inputs without direct links.
    """
    if not {AUTHOR_ID, AFFILIATION_ID, CURRENT_AFFILIATION} <= set(profiles.columns):
        return None
    current = current_affiliation_mask(profiles[CURRENT_AFFILIATION])
    links = profiles.loc[current, [AUTHOR_ID, AFFILIATION_ID]].copy()
    links[AFFILIATION_ID] = parse_nullable_affiliation_ids(links[AFFILIATION_ID])
    links = links.dropna(subset=[AFFILIATION_ID]).loc[lambda rows: rows[AFFILIATION_ID].gt(0)]
    parents_by_id = _resolved_parents(set(links[AFFILIATION_ID]), hierarchy)
    return {
        str(author_id): CurrentAffiliations(
            direct=frozenset(map(str, direct)),
            parents=frozenset(str(parents_by_id[id_]) for id_ in direct if id_ in parents_by_id),
        )
        for author_id, group in links.groupby(AUTHOR_ID, sort=False)
        if (direct := set(group[AFFILIATION_ID]))
    }


def _resolved_parents(affiliation_ids: set[int], hierarchy: pd.DataFrame | None) -> dict[int, int]:
    """Resolve unambiguous chains to known terminal records; never infer a cross-field match.

    :param affiliation_ids: Original current IDs that need parent evidence.
    :param hierarchy: GeoPackage parent sources normalized below.
    :return: Successfully resolved terminal parents keyed by original ID.
    """
    if hierarchy is None or not affiliation_ids:
        return {}
    parent_sources = hierarchy.reindex(columns=list(AFFILIATION_PARENT_COLUMNS))
    for column in AFFILIATION_PARENT_COLUMNS:
        text = parent_sources[column].astype("string").str.strip()
        valid = text.str.fullmatch(r"[+]?\d+(?:\.0+)?", na=False)
        values = parse_nullable_affiliation_ids(text.where(valid))
        parent_sources[column] = values.where(values.gt(0))
    selected = select_affiliation_parent_ids(parent_sources)
    known_ids = set(hierarchy[AFFILIATION_ID])
    edges = {
        child: parent
        for child, parent in zip(hierarchy[AFFILIATION_ID], selected, strict=True)
        if pd.notna(parent)
    }
    return {
        child: terminal
        for child in affiliation_ids
        if (terminal := _terminal_parent(child, edges, known_ids)) is not None
    }


def _terminal_parent(child: int, edges: dict[int, int], known_ids: set[int]) -> int | None:
    """Follow explicit edges until a known terminal or self-parent, rejecting broken chains.

    :param child: Original Scopus affiliation ID.
    :param edges: Preferred explicit parent by child.
    :param known_ids: IDs present in the authoritative GeoPackage layer.
    :return: Terminal parent, or no parent for an unmapped, broken, or cyclic chain.
    """
    if child not in edges:
        return None
    visited: set[int] = set()
    while child in known_ids and child not in visited:
        visited.add(child)
        parent = edges.get(child)
        if parent is None or parent == child:
            return child
        child = parent
    return None
