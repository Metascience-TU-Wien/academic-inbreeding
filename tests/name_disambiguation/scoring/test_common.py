# Copyright © 2026 TU Wien

"""Characterize the shared scoring helpers through their public imports."""

import pandas as pd
import pytest

from acib.name_disambiguation.scoring.common import (
    best_initials_pair,
    parse_collection_field,
    parse_identifier_collection,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, []),
        (pd.NA, ["<NA>"]),
        (float("nan"), []),
        ("[1, 1, null]", ["1", "1"]),
        (
            {"primary": "west;west\nnorth|south", "secondary": "east,central"},
            ["west", "west", "north", "south", "east,central"],
        ),
        ("(1+2j)", ["1+2j"]),
    ],
)
def test_collection_fields_preserve_order_and_duplicates(
    value: object, expected: list[str]
) -> None:
    """Keep ordered values and flatten supported nested structures."""
    assert parse_collection_field(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, set()),
        (pd.NA, {"<NA>"}),
        (float("nan"), set()),
        ("paper-a,paper-b;paper-a|paper-c", {"paper-a", "paper-b", "paper-c"}),
        ("paper-a\npaper-b", {"paper-apaper-b"}),
        (
            ["009007199254740993", 2**53 + 1, 17.0],
            {"009007199254740993", "9007199254740993", "17"},
        ),
        ("(1+2j)", {"1+2j"}),
    ],
)
def test_identifier_collections_keep_their_own_normalization(
    value: object, expected: set[str]
) -> None:
    """Keep unique IDs, preserving large integers and the current separator rules."""
    assert parse_identifier_collection(value) == expected


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (("AB", "CD"), ("C", "A"), ("AB", "A")),
        (("CD", "AB"), ("C", "A"), ("CD", "C")),
        (("A",), ("B", "C"), ("A", "B")),
        (("A",), (), None),
        ((), ("A",), None),
    ],
)
def test_equal_initial_scores_keep_the_first_pair(
    left: tuple[str, ...], right: tuple[str, ...], expected: tuple[str, str] | None
) -> None:
    """Resolve equal scores in encounter order and return no pair for empty inputs."""
    assert best_initials_pair(left, right) == expected
