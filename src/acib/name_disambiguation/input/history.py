# Copyright © 2026 TU Wien

"""Prepare canonical candidate rows while preserving researcher metadata."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping

import pandas as pd
import structlog

from acib.common.scopus_history import (
    normalize_scopus_author_id,
    parse_scopus_history,
    resolve_scopus_aliases,
)
from acib.constants import (
    AFFILIATION_ID_CURRENT,
    AFFILIATION_IDS_CURRENT,
    AUTHOR_ID,
    GIVEN_NAME_PREFERRED,
    HISTORICAL_IDENTIFIER,
    RESEARCHER_ID,
    SURNAME_PREFERRED,
)
from acib.name_disambiguation.scoring.evidence.affiliations import (
    normalize_current_affiliation_id,
    parse_current_affiliation_id_values,
)
from acib.name_matching.constants import (
    IS_ALTERNATIVE,
    MATCH_PRIORITY,
    MATCHING_OUTPUT_COLUMNS,
    RESEARCHER_NAME,
)

_logger = structlog.get_logger("acib.name_disambiguation.history")
_PROFILE_COLUMNS = (
    *(
        column
        for column in MATCHING_OUTPUT_COLUMNS
        if column not in {AUTHOR_ID, RESEARCHER_ID, RESEARCHER_NAME, MATCH_PRIORITY, IS_ALTERNATIVE}
    ),
    AFFILIATION_ID_CURRENT,
)
_ACTIVE_ID_COLUMN = "_active_scopus_author_id"
_IS_ALIAS_COLUMN = "_is_historical_scopus_author_id"
_CANONICAL_CANDIDATE_KEY = (RESEARCHER_ID, _ACTIVE_ID_COLUMN)


def scopus_aliases_from_profiles(profiles: pd.DataFrame) -> dict[str, str]:
    """Resolve and log historical ID claims made by Scopus candidate profiles.

    :param profiles: Candidate rows with author IDs and optional history.
    :return: Only unambiguous aliases whose terminal profile is present.
    """
    if HISTORICAL_IDENTIFIER not in profiles:
        return {}
    identifiers = profiles[AUTHOR_ID].map(normalize_scopus_author_id)
    history = profiles.loc[profiles[HISTORICAL_IDENTIFIER].notna(), HISTORICAL_IDENTIFIER]
    claims = (
        (previous, current)
        for current, raw_history in zip(identifiers.loc[history.index], history, strict=True)
        for previous in parse_scopus_history(raw_history)
    )
    resolution = resolve_scopus_aliases(claims, available_ids=set(identifiers.dropna()))
    for previous, reason in sorted(resolution.unresolved.items()):
        _logger.warning(
            "Unresolved Scopus author history", historical_author_id=previous, reason=reason
        )
    _logger.info(
        "Resolved Scopus author history",
        aliases=len(resolution.aliases),
        unresolved=len(resolution.unresolved),
    )
    return resolution.aliases


def canonicalize_candidates(
    matching: pd.DataFrame, *, aliases: Mapping[str, str], profiles: pd.DataFrame
) -> pd.DataFrame:
    """Replace historical candidates and emit only resolved, flattened history.

    Prefer an active candidate's own match row within the researcher block.
    Otherwise use the active profile's metadata and the original researcher's
    metadata and match priority. Retain the current affiliations of all rows in
    a collapsed candidate group. Leave unrelated duplicate rows alone.

    :param matching: Validated rows from name matching.
    :param aliases: Resolved historical-to-active redirects.
    :param profiles: Source of active profile metadata for replaced candidates.
    :return: A scoring copy with historical candidates collapsed per researcher.
    """
    candidates = matching.reset_index(drop=True)
    if not aliases and HISTORICAL_IDENTIFIER not in candidates:
        return candidates
    identifiers = candidates[AUTHOR_ID].map(normalize_scopus_author_id)
    targets = identifiers.map(aliases)
    if targets.notna().any():
        candidates[_ACTIVE_ID_COLUMN] = targets.fillna(identifiers)
        candidates[_IS_ALIAS_COLUMN] = targets.notna()
        keys = list(_CANONICAL_CANDIDATE_KEY)
        changed_keys = candidates.loc[candidates[_IS_ALIAS_COLUMN], keys].drop_duplicates()
        related = pd.MultiIndex.from_frame(candidates[keys]).isin(
            pd.MultiIndex.from_frame(changed_keys)
        )
        preferred = (
            candidates.loc[related]
            .sort_values([_IS_ALIAS_COLUMN, MATCH_PRIORITY], kind="stable")
            .drop_duplicates(keys)
        )
        replaced = preferred.index[preferred[_IS_ALIAS_COLUMN]]
        current_affiliations = _current_affiliations_by_candidate(candidates.loc[related])
        if len(replaced):
            _replace_profile_values(candidates, replaced, profiles)
            for key, active_ids in _current_affiliations_by_candidate(
                candidates.loc[replaced]
            ).items():
                current_affiliations.setdefault(key, set()).update(active_ids)
        if current_affiliations:
            retained = pd.Series(
                {
                    index: sorted(ids)
                    for index, researcher_id, author_id in preferred[keys].itertuples(name=None)
                    if (ids := current_affiliations.get((researcher_id, author_id)))
                },
                dtype=object,
            )
            candidates[AFFILIATION_IDS_CURRENT] = candidates.get(
                AFFILIATION_IDS_CURRENT, pd.Series(None, index=candidates.index, dtype=object)
            ).astype(object)
            candidates.loc[retained.index, AFFILIATION_IDS_CURRENT] = retained
        candidates = candidates.loc[~related | candidates.index.isin(preferred.index)].drop(
            columns=[_ACTIVE_ID_COLUMN, _IS_ALIAS_COLUMN]
        )
        _logger.info(
            "Canonicalized historical Scopus candidates",
            historical_candidate_rows=int(targets.notna().sum()),
            affected_researchers=int(changed_keys[RESEARCHER_ID].nunique()),
            replaced_without_active_match=len(replaced),
        )

    history: dict[str, list[int]] = defaultdict(list)
    for previous, active in sorted(aliases.items(), key=lambda item: int(item[0])):
        history[active].append(int(previous))
    candidates[HISTORICAL_IDENTIFIER] = candidates[AUTHOR_ID].map(
        lambda identifier: history.get(str(identifier))
    )
    return candidates


def _current_affiliations_by_candidate(
    rows: pd.DataFrame,
) -> dict[tuple[int, str], set[str]]:
    """Collect marked current affiliations per researcher and canonical author ID.

    :param rows: Candidate rows with canonical keys and optional affiliation fields.
    :return: Deduplicated affiliation IDs keyed by researcher and canonical author.
    """
    columns = [
        column for column in (AFFILIATION_IDS_CURRENT, AFFILIATION_ID_CURRENT) if column in rows
    ]
    result: dict[tuple[int, str], set[str]] = defaultdict(set)
    if not columns:
        return result
    for researcher_id, author_id, *values in rows[[*_CANONICAL_CANDIDATE_KEY, *columns]].itertuples(
        index=False, name=None
    ):
        ids = {
            normalized
            for value in values
            for parsed in parse_current_affiliation_id_values(value)
            if (normalized := normalize_current_affiliation_id(parsed))
        }
        if ids:
            result[researcher_id, author_id].update(ids)
    return result


def _replace_profile_values(
    candidates: pd.DataFrame, rows: pd.Index, profiles: pd.DataFrame
) -> None:
    """Replace author metadata with the active profile's values in place.

    :param candidates: Scoring rows with active IDs already identified.
    :param rows: Historical rows for which no active match row exists.
    :param profiles: Original active profile metadata, before name scoring.
    """
    targets = candidates.loc[rows, _ACTIVE_ID_COLUMN]
    profile_rows = profiles.drop_duplicates(AUTHOR_ID).copy()
    profile_rows.index = profile_rows[AUTHOR_ID].map(normalize_scopus_author_id)
    candidates.loc[rows, AUTHOR_ID] = targets.astype("int64").to_numpy()
    for column in _PROFILE_COLUMNS:
        if column not in candidates and column not in profile_rows:
            continue
        # The matcher and source CSV can use different nullable dtypes.
        candidates[column] = candidates.get(
            column, pd.Series(pd.NA, index=candidates.index)
        ).astype("object")
        candidates.loc[rows, column] = (
            targets.map(profile_rows[column]).to_numpy() if column in profile_rows else pd.NA
        )
    for column in (SURNAME_PREFERRED, GIVEN_NAME_PREFERRED):
        if column not in candidates:
            continue
        # A redirect must not attribute the historical profile's preferred name to its target.
        candidates[column] = candidates[column].astype("object")
        candidates.loc[rows, column] = (
            targets.map(profile_rows[column]).to_numpy() if column in profile_rows else pd.NA
        )
