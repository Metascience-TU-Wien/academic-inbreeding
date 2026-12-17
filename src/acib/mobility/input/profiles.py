# Copyright © 2026 TU Wien

"""Prepare canonical Mobility profiles, metadata, and historical author IDs."""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np
import pandas as pd
import structlog

from acib.common.scopus_history import (
    normalize_scopus_author_id,
    parse_scopus_history,
    resolve_scopus_aliases,
    selected_scopus_history_claims,
)
from acib.constants import (
    AUTHOR_ID,
    HISTORICAL_IDENTIFIER,
    PERSON_TITLE,
    RESEARCHER_ID,
    UNIVERSITY_NAME,
)
from acib.mobility.constants import (
    AUTHOR_PROFILE_AMBIGUITY_REASON,
    AUTHOR_PROFILE_AMBIGUOUS,
    AUTHOR_PROFILE_ID_SET_KEY,
    MOBILITY_AUTHOR_PROFILE_ID,
)
from acib.name_disambiguation.constants import (
    AUTHOR_IDS as ARTICLE_AUTHOR_ID,
    SELECTED_AUTHOR_IDS,
    SELECTED_DISAMBIGUATED_CLUSTER_ID,
    SELECTED_HISTORY,
)

from ._parsing import (
    coerce_int_column,
    normalize_identifier,
    parse_sequence,
    parse_single_identifier,
)

_logger = structlog.get_logger("acib.mobility.input")
_HISTORICAL_AUTHOR_ID = "historical_author_id"
_CURRENT_AUTHOR_ID = "current_author_id"
_SELECTED_AUTHOR_ID = "selected_author_id"
_DISAMBIGUATED_AUTHOR_ID = "disambiguated_author_id"
_RESEARCHER_JOIN_KEY = "_mobility_researcher_join_key"


def enrich_authors_with_researcher_metadata(
    *,
    authors: pd.DataFrame,
    researcher_metadata: pd.DataFrame,
) -> pd.DataFrame:
    """Enrich selected profiles with title and university fields by researcher ID.

    :param authors: Mobility's selected author-profile rows.
    :param researcher_metadata: Matching output with researcher metadata.
    :return: Author rows enriched without changing disambiguation identifiers.
    """
    if RESEARCHER_ID not in authors.columns or RESEARCHER_ID not in researcher_metadata.columns:
        return authors
    metadata_columns = [
        column
        for column in (PERSON_TITLE, UNIVERSITY_NAME)
        if column in researcher_metadata.columns
    ]
    if not metadata_columns:
        return authors

    metadata = researcher_metadata[[RESEARCHER_ID, *metadata_columns]].copy()
    metadata[_RESEARCHER_JOIN_KEY] = metadata[RESEARCHER_ID].map(normalize_identifier)
    metadata = metadata.drop_duplicates(subset=[_RESEARCHER_JOIN_KEY])
    author_rows = authors.copy()
    author_rows[_RESEARCHER_JOIN_KEY] = author_rows[RESEARCHER_ID].map(normalize_identifier)
    result = author_rows.merge(
        metadata,
        on=_RESEARCHER_JOIN_KEY,
        how="left",
        suffixes=("", "_metadata"),
    ).drop(columns=[_RESEARCHER_JOIN_KEY])
    for column in metadata_columns:
        metadata_column = f"{column}_metadata"
        if metadata_column not in result.columns:
            continue
        if column in authors.columns:
            result[column] = result[column].combine_first(result[metadata_column])
            result = result.drop(columns=[metadata_column])
        else:
            result = result.rename(columns={metadata_column: column})
    return result


def add_mobility_author_profile_ids(resolved_authors: pd.DataFrame) -> pd.DataFrame:
    """Attach deterministic mobility IDs and flag overlapping nonidentical profiles.

    :param resolved_authors: Disambiguation selections.
    :return: Copy enriched with profile ID and ambiguity fields.
    """
    result = resolved_authors.copy()
    profile_sets = result.apply(selected_author_profile_tuple, axis=1)
    result[AUTHOR_PROFILE_ID_SET_KEY] = profile_sets.map(author_profile_set_key)
    result[MOBILITY_AUTHOR_PROFILE_ID] = profile_sets.map(mobility_profile_id)
    profiles_by_id: dict[int, set[tuple[int, ...]]] = {}
    for profile in profile_sets:
        for identifier in profile:
            profiles_by_id.setdefault(identifier, set()).add(profile)
    ambiguous = {
        profile for profiles in profiles_by_id.values() if len(profiles) > 1 for profile in profiles
    }
    result[AUTHOR_PROFILE_AMBIGUOUS] = profile_sets.map(lambda profile: profile in ambiguous)
    result[AUTHOR_PROFILE_AMBIGUITY_REASON] = result[AUTHOR_PROFILE_AMBIGUOUS].map(
        lambda value: "overlapping_nonidentical_selected_author_ids" if value else ""
    )
    return result


def selected_author_profile_tuple(row: pd.Series) -> tuple[int, ...]:
    """Return selected profile IDs, using legacy scalar fields when needed.

    :param row: One resolved-author record.
    :return: Sorted selected IDs, or an empty tuple when none are available.
    """
    if SELECTED_AUTHOR_IDS in row.index:
        identifiers = parse_sequence(row.get(SELECTED_AUTHOR_IDS))
        if identifiers:
            return tuple(sorted(identifiers))
    for column in (SELECTED_DISAMBIGUATED_CLUSTER_ID, AUTHOR_ID):
        if column in row.index:
            identifier = parse_single_identifier(row.get(column))
            if identifier is not None:
                return (identifier,)
    return ()


def author_profile_set_key(profile_set: tuple[int, ...]) -> str:
    """Serialize profile IDs in stable comma-separated form.

    :param profile_set: Selected IDs for one profile.
    :return: Comma-separated identifier string.
    """
    return ",".join(str(identifier) for identifier in profile_set)


def mobility_profile_id(profile_set: tuple[int, ...]) -> int | None:
    """Return a stable identifier for a selected profile.

    :param profile_set: Selected IDs for one profile.
    :return: The singleton ID, a deterministic negative ID, or ``None``.
    """
    if not profile_set:
        return None
    if len(profile_set) == 1:
        return profile_set[0]
    digest = hashlib.sha1(author_profile_set_key(profile_set).encode("ascii")).hexdigest()
    return -(int(digest[:15], 16) % 9_000_000_000_000_000 + 1)


def apply_historical_author_ids(
    article_authors: pd.DataFrame, resolved_authors: pd.DataFrame
) -> pd.DataFrame:
    """Replace only the owner ID of each exploded author-affiliation row.

    :param article_authors: Article rows with author and affiliation slots already paired.
    :param resolved_authors: Selected profiles and their historical author IDs.
    :return: Rows in their original order, with safe historical IDs mapped to active IDs.
    """
    history = selected_history_long(resolved_authors)
    frame = coerce_int_column(article_authors, ARTICLE_AUTHOR_ID)
    if history.empty:
        return frame
    active_ids = history.set_index(_HISTORICAL_AUTHOR_ID)[_CURRENT_AUTHOR_ID].astype("Int64")
    targets = frame[ARTICLE_AUTHOR_ID].map(active_ids)
    matched = targets.notna()
    frame.loc[matched, ARTICLE_AUTHOR_ID] = targets.loc[matched].to_numpy(dtype="int64")
    return frame


def apply_disambiguated_author_ids(
    article_authors: pd.DataFrame, resolved_authors: pd.DataFrame
) -> pd.DataFrame:
    """Map each selected profile ID to its mobility profile ID."""
    clusters = selected_author_cluster_long(resolved_authors)
    if clusters.empty:
        return article_authors
    frame = coerce_int_column(article_authors, ARTICLE_AUTHOR_ID).merge(
        clusters, left_on=ARTICLE_AUTHOR_ID, right_on=_SELECTED_AUTHOR_ID, how="left"
    )
    frame[ARTICLE_AUTHOR_ID] = np.where(
        frame[_DISAMBIGUATED_AUTHOR_ID].notna(),
        frame[_DISAMBIGUATED_AUTHOR_ID],
        frame[ARTICLE_AUTHOR_ID],
    )
    return frame.drop(columns=[_SELECTED_AUTHOR_ID, _DISAMBIGUATED_AUTHOR_ID])


def keep_resolved_authors(
    article_authors: pd.DataFrame, resolved_authors: pd.DataFrame
) -> pd.DataFrame:
    """Keep rows whose remapped author ID is present among resolved selections."""
    identifiers = resolved_author_ids(resolved_authors)
    if identifiers.empty:
        return article_authors
    return article_authors[article_authors[ARTICLE_AUTHOR_ID].isin(identifiers)].copy()


def selected_history_long(resolved_authors: pd.DataFrame) -> pd.DataFrame:
    """Resolve the authoritative history to one active Scopus ID per historical ID.

    :param resolved_authors: Selected profiles with selection or legacy history.
    :return: Integer active and historical ID pairs, excluding unresolved claims.
    """
    if SELECTED_HISTORY in resolved_authors:
        claims = [
            claim
            for value in resolved_authors[SELECTED_HISTORY]
            for claim in selected_scopus_history_claims(value)
        ]
    elif HISTORICAL_IDENTIFIER in resolved_authors:
        claims = [
            (previous, _legacy_history_owner(row))
            for _, row in resolved_authors.iterrows()
            for previous in sorted(parse_scopus_history(row[HISTORICAL_IDENTIFIER]), key=int)
        ]
    else:
        return empty_history_frame()
    if not claims:
        return empty_history_frame()
    available_ids = {
        identifier
        for _, row in resolved_authors.iterrows()
        for identifier in _selected_scopus_ids(row)
    }
    resolution = resolve_scopus_aliases(claims, available_ids=available_ids)
    for previous, reason in sorted(resolution.unresolved.items()):
        _logger.warning(
            "Unresolved Mobility Scopus author history",
            historical_author_id=previous,
            reason=reason,
        )
    rows = [
        (int(resolution.aliases[previous]), int(previous))
        for previous in dict.fromkeys(source for source, _ in claims)
        if previous in resolution.aliases
    ]
    return pd.DataFrame(rows, columns=[_CURRENT_AUTHOR_ID, _HISTORICAL_AUTHOR_ID], dtype="int64")


def with_resolved_scopus_history(resolved_authors: pd.DataFrame) -> pd.DataFrame:
    """Export usable aliases only, linked to their active selected profiles.

    :param resolved_authors: Selections before any professor filtering or merging.
    :return: Selections with normalized history for Mobility and downstream consumers.
    """
    if not {SELECTED_HISTORY, HISTORICAL_IDENTIFIER}.intersection(resolved_authors.columns):
        return resolved_authors
    history = selected_history_long(resolved_authors)
    by_owner: dict[str, list[int]] = defaultdict(list)
    for current, previous in history.itertuples(index=False, name=None):
        by_owner[str(current)].append(previous)
    result = resolved_authors.copy()
    result[SELECTED_HISTORY] = [
        (
            {
                active: sorted(by_owner[active])
                for active in sorted(_selected_scopus_ids(row) & by_owner.keys())
            }
            if by_owner
            else {}
        )
        for _, row in resolved_authors.iterrows()
    ]
    return result


def _selected_scopus_ids(row: pd.Series) -> set[str]:
    """Use selected source IDs, or a scalar identifier for legacy selections."""
    identifiers = parse_scopus_history(row.get(SELECTED_AUTHOR_IDS))
    if identifiers:
        return identifiers
    for column in (SELECTED_DISAMBIGUATED_CLUSTER_ID, AUTHOR_ID, MOBILITY_AUTHOR_PROFILE_ID):
        if identifier := normalize_scopus_author_id(row.get(column)):
            return {identifier}
    return set()


def _legacy_history_owner(row: pd.Series) -> str | None:
    """Find the Scopus ID to which a legacy history cell belongs."""
    selected = _selected_scopus_ids(row)
    for column in (AUTHOR_ID, SELECTED_DISAMBIGUATED_CLUSTER_ID):
        if (identifier := normalize_scopus_author_id(row.get(column))) and identifier in selected:
            return identifier
    return next(iter(selected)) if len(selected) == 1 else None


def selected_author_cluster_long(resolved_authors: pd.DataFrame) -> pd.DataFrame:
    """Build source-author-ID aliases to canonical mobility-profile IDs.

    :param resolved_authors: Selected researcher-author profiles.
    :return: Deduplicated source-ID to mobility-profile mappings.
    """
    prepared = add_mobility_author_profile_ids(resolved_authors)
    target = (
        MOBILITY_AUTHOR_PROFILE_ID
        if MOBILITY_AUTHOR_PROFILE_ID in prepared
        else (SELECTED_DISAMBIGUATED_CLUSTER_ID)
    )
    if target not in prepared:
        return empty_cluster_frame()
    mappings: list[pd.DataFrame] = []
    if SELECTED_AUTHOR_IDS in prepared:
        selected_ids = prepared[[target, SELECTED_AUTHOR_IDS]].dropna(subset=[target]).copy()
        selected_ids[_SELECTED_AUTHOR_ID] = selected_ids[SELECTED_AUTHOR_IDS].map(parse_sequence)
        mappings.append(selected_ids[[target, _SELECTED_AUTHOR_ID]].explode(_SELECTED_AUTHOR_ID))
    if SELECTED_DISAMBIGUATED_CLUSTER_ID in prepared:
        cluster_ids = prepared[[target, SELECTED_DISAMBIGUATED_CLUSTER_ID]].dropna(
            subset=[target, SELECTED_DISAMBIGUATED_CLUSTER_ID]
        )
        mappings.append(
            cluster_ids.rename(columns={SELECTED_DISAMBIGUATED_CLUSTER_ID: _SELECTED_AUTHOR_ID})
        )
    if not mappings:
        return empty_cluster_frame()
    clusters = pd.concat(mappings, ignore_index=True).dropna(subset=[_SELECTED_AUTHOR_ID])
    if clusters.empty:
        return empty_cluster_frame()
    return (
        clusters.rename(columns={target: _DISAMBIGUATED_AUTHOR_ID})[
            [_DISAMBIGUATED_AUTHOR_ID, _SELECTED_AUTHOR_ID]
        ]
        .astype("int64")
        .drop_duplicates()
        .reset_index(drop=True)
    )


def resolved_author_ids(resolved_authors: pd.DataFrame) -> pd.Series:
    """Return distinct numeric resolved IDs in source order."""
    column = resolved_author_id_column(resolved_authors)
    if column is None:
        return pd.Series(dtype="int64")
    return (
        pd.to_numeric(resolved_authors[column], errors="coerce")
        .dropna()
        .astype("int64")
        .drop_duplicates()
    )


def resolved_author_id_column(resolved_authors: pd.DataFrame) -> str | None:
    """Select the mobility profile, selected cluster, or raw author ID field."""
    for column in (MOBILITY_AUTHOR_PROFILE_ID, SELECTED_DISAMBIGUATED_CLUSTER_ID, AUTHOR_ID):
        if column in resolved_authors:
            return column
    return None


def empty_history_frame() -> pd.DataFrame:
    """Return an empty history mapping frame with the expected columns."""
    return pd.DataFrame(columns=[_CURRENT_AUTHOR_ID, _HISTORICAL_AUTHOR_ID])


def empty_cluster_frame() -> pd.DataFrame:
    """Return an empty selected-profile mapping frame."""
    return pd.DataFrame(columns=[_DISAMBIGUATED_AUTHOR_ID, _SELECTED_AUTHOR_ID])
