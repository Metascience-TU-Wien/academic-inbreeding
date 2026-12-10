# Copyright © 2026 TU Wien

"""Identify a researcher's roles in a publication's ordered author slots."""

import json
from collections.abc import Collection, Sequence
from typing import Literal, cast, get_args

AuthorshipPosition = Literal["single", "first", "middle", "last"]
AUTHORSHIP_POSITION_VALUES = frozenset(get_args(AuthorshipPosition))
SINGLE_FIRST_LAST_POSITIONS = frozenset({"single", "first", "last"})


def decode_authorship_positions(value: object) -> list[AuthorshipPosition]:
    """Read validated roles from an in-memory list or a persisted JSON array.

    :param value: Publication authorship positions.
    :return: Roles in original slot order.
    :raises ValueError: If the value is not a list of supported roles.
    """
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list) or not all(
        isinstance(role, str) and role in AUTHORSHIP_POSITION_VALUES for role in value
    ):
        raise ValueError("Expected a list of supported authorship positions.")
    return cast(list[AuthorshipPosition], value)


def publication_authorship_positions(
    author_slots: Sequence[str | None], selected_author_ids: Collection[str]
) -> list[AuthorshipPosition]:
    """Return one role per selected author slot, in publication order.

    :param author_slots: Full list of harmonized author slots, including unknown slots.
    :param selected_author_ids: Active author IDs assigned to the researcher.
    :return: Roles for all matching slots, without collapsing repeated matches.
    """
    slot_count = len(author_slots)
    positions: list[AuthorshipPosition] = []
    for index, author_id in enumerate(author_slots):
        if author_id is None or author_id not in selected_author_ids:
            continue
        if slot_count == 1:
            positions.append("single")
        elif index == 0:
            positions.append("first")
        elif index == slot_count - 1:
            positions.append("last")
        else:
            positions.append("middle")
    return positions
