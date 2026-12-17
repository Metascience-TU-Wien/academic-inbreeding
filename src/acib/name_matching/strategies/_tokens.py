# Copyright © 2026 TU Wien

"""Name token normalization shared by approximate and compound matching."""

from __future__ import annotations

from acib.common.names import normalize_person_name

_FUZZY_NAME_STOPWORDS = frozenset(
    {
        "prof",
        "dr",
        "ing",
        "dipl",
        "von",
        "der",
        "van",
        "de",
        "la",
        "und",
        "für",
        "applied",
        "mathematics",
        "rezensiert",
    }
)


def _name_tokens(value: str, *, allow_initials: bool = False) -> tuple[str, ...]:
    """Normalize name-part tokens without dropping meaningful initials.

    :param value: Surname or given-name text.
    :param allow_initials: Whether single-letter given-name initials are kept.
    :return: Unique tokens in source order.
    """
    tokens = normalize_person_name(value).split()
    return tuple(
        dict.fromkeys(
            token
            for token in tokens
            if token not in _FUZZY_NAME_STOPWORDS and (len(token) > 1 or allow_initials)
        )
    )
