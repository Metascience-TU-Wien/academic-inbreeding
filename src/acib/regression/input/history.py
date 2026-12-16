# Copyright © 2026 TU Wien

"""Interpret historical Scopus IDs from the existing Mobility proxy."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
import structlog

from acib.common.scopus_history import (
    normalize_scopus_author_id,
    parse_scopus_history,
    resolve_scopus_aliases,
    selected_scopus_history_claims,
)
from acib.name_disambiguation.constants import (
    AUTHOR_IDS,
    SELECTED_AUTHOR_IDS,
    SELECTED_DISAMBIGUATED_CLUSTER_ID,
    SELECTED_HISTORY,
)

_logger = structlog.get_logger("acib.regression.history")


def resolve_mobility_proxy_history(authors: pd.DataFrame) -> dict[str, str]:
    """Resolve aliases across the full proxy before researcher sample filtering.

    The proxy's Mobility ID may be synthetic; actual selected Scopus IDs are
    authoritative. Older proxy rows can use their positive representative or
    scalar author ID when no selected ID list is populated.

    :param authors: Mobility proxy rows with optional ``selected_history``.
    :return: Unambiguous historical-to-active Scopus IDs; no history means no remap.
    """
    if SELECTED_HISTORY not in authors:
        return {}
    claims = [
        claim
        for value in authors[SELECTED_HISTORY]
        for claim in selected_scopus_history_claims(value)
    ]
    if not claims:
        return {}

    identifier_fields = [SELECTED_AUTHOR_IDS, SELECTED_DISAMBIGUATED_CLUSTER_ID, AUTHOR_IDS]
    available_ids: set[str] = set()
    for selected, representative, profile_id in authors.reindex(
        columns=identifier_fields
    ).itertuples(index=False, name=None):
        identifiers = parse_scopus_history(selected)
        if identifiers:
            available_ids.update(identifiers)
        elif identifier := (
            normalize_scopus_author_id(representative) or normalize_scopus_author_id(profile_id)
        ):
            available_ids.add(identifier)

    resolution = resolve_scopus_aliases(claims, available_ids=available_ids)
    for previous, reason in sorted(resolution.unresolved.items()):
        _logger.warning(
            "Unresolved Regression Scopus author history",
            historical_author_id=previous,
            reason=reason,
        )
    return resolution.aliases


def remap_publication_author_slots(identifiers: list[str], aliases: Mapping[str, str]) -> list[str]:
    """Resolve known aliases without reordering or removing any author slots.

    :param identifiers: Author IDs parsed in publication source order.
    :param aliases: Unambiguous historical-to-active Scopus IDs.
    :return: A positional copy with only historical IDs replaced.
    """
    result: list[str] = []
    for identifier in identifiers:
        key = (
            identifier
            if identifier.isascii() and identifier.isdecimal() and not identifier.startswith("0")
            else normalize_scopus_author_id(identifier)
        )
        result.append(aliases.get(key, identifier) if key is not None else identifier)
    return result
