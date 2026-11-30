# Copyright © 2026 TU Wien

"""Resolve explicit Scopus author-ID history without inferring identity."""

from __future__ import annotations

import re
from ast import literal_eval
from collections.abc import Collection, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass

_SCOPUS_ID = re.compile(r"(?:author_id:)?([0-9]+)(?:\.0+)?", flags=re.IGNORECASE)
_HISTORY_SEPARATOR = re.compile(r"[,;|\s]+")


@dataclass(frozen=True, slots=True)
class ScopusAliasResolution:
    """Separate usable history from redirects that must not be applied.

    :param aliases: Historical IDs mapped directly to their terminal active IDs.
    :param unresolved: Historical IDs whose redirects are unsafe, with reasons.
    """

    aliases: dict[str, str]
    unresolved: dict[str, str]


def normalize_scopus_author_id(value: object) -> str | None:
    """Normalize an exact, positive Scopus author ID without extracting substrings.

    :param value: Bare ID, exact integral spelling, or Scopus ``author_id:`` token.
    :return: Canonical decimal text, or ``None`` for an invalid ID.
    """
    match = _SCOPUS_ID.fullmatch(str(value).strip())
    if not match:
        return None
    return match[1].lstrip("0") or None


def parse_scopus_history(value: object) -> set[str]:
    """Parse a candidate profile's history field into valid historical IDs.

    :param value: A collection (possibly nested) or a delimited CSV cell containing Scopus IDs.
    :return: Unique valid IDs; missing values and malformed tokens are ignored.
    """
    if isinstance(value, str):
        text = value.strip()
        if text.startswith(("[", "(", "{")):
            with suppress(SyntaxError, ValueError):
                value = literal_eval(text)
        else:
            value = _HISTORY_SEPARATOR.split(text)
    pending = [value]
    identifiers: set[str] = set()
    while pending:
        token = pending.pop()
        if isinstance(token, (list, tuple, set, frozenset)):
            pending.extend(token)
        elif identifier := normalize_scopus_author_id(str(token).strip("'\"")):
            identifiers.add(identifier)
    return identifiers


def selected_scopus_history_claims(value: object) -> list[tuple[str, str | None]]:
    """Read historical-to-current claims from a serialized or in-memory selection map.

    :param value: A ``selected_history`` cell keyed by current Scopus ID.
    :return: Parsed claims; an invalid current ID is recorded as a missing target.
    """
    if isinstance(value, str):
        with suppress(SyntaxError, ValueError):
            value = literal_eval(value.strip())
    if not isinstance(value, Mapping):
        return []
    return [
        (previous, normalize_scopus_author_id(current))
        for current, history in value.items()
        for previous in sorted(parse_scopus_history(history), key=int)
    ]


def resolve_scopus_aliases(
    redirects: Iterable[tuple[str, str | None]], *, available_ids: Collection[str]
) -> ScopusAliasResolution:
    """Follow explicit redirects to a known active ID, without guessing at conflicts.

    Repeated identical claims are harmless. Self-references are cycles; multiple
    distinct immediate targets are conflicts even if their paths later converge.
    An unresolved redirect also blocks all paths that depend on it.

    :param redirects: Historical-to-current ID claims, with ``None`` for a missing target.
    :param available_ids: IDs allowed to serve as terminal active profiles.
    :return: Flattened aliases and a diagnostic for each blocked historical ID.
    """
    targets: dict[str, set[str]] = {}
    missing: set[str] = set()
    for previous, current in redirects:
        next_ids = targets.setdefault(previous, set())
        if current is None:
            missing.add(previous)
        else:
            next_ids.add(current)

    aliases: dict[str, str] = {}
    unresolved: dict[str, str] = {}
    for previous in sorted(targets):
        if previous in aliases or previous in unresolved:
            continue
        seen: set[str] = set()
        current = previous
        reason = ""
        while current in targets:
            if current in aliases:
                current = aliases[current]
                break
            if current in unresolved:
                reason = unresolved[current]
                break
            if current in seen:
                reason = f"cycle through {current}"
                break
            seen.add(current)
            if current in missing:
                reason = f"missing target ID for {current}"
                break
            next_ids = targets[current]
            if len(next_ids) != 1:
                reason = f"conflicting targets for {current}: {', '.join(sorted(next_ids))}"
                break
            current = next(iter(next_ids))
        if not reason and current not in available_ids:
            reason = f"missing active target {current}"
        if reason:
            unresolved.update(dict.fromkeys(seen, reason))
        else:
            aliases.update(dict.fromkeys(seen, current))
    return ScopusAliasResolution(aliases, unresolved)
