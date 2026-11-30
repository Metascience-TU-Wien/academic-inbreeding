# Copyright © 2026 TU Wien

"""Tests for the shared Scopus history resolver."""

import pytest

from acib.common.scopus_history import parse_scopus_history, resolve_scopus_aliases


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("[[4101], [4102], [4101]]", {"4101", "4102"}),
        (["author_id:4101", [4102, None]], {"4101", "4102"}),
        ("4101;4102.0 | author_id:4103", {"4101", "4102", "4103"}),
        ("record-4101, -4102, 4103.5, 0", set()),
        ("[[4101], broken]", set()),
        (None, set()),
    ],
)
def test_parse_history_uses_complete_identifier_tokens(value: object, expected: set[str]) -> None:
    """Accept nested source arrays without extracting digits from invalid tokens."""
    assert parse_scopus_history(value) == expected


def test_resolve_follows_each_hop_and_ignores_repeated_identical_claims() -> None:
    """Flatten converging chains directly to their available active profiles."""
    claims = [
        ("4101", "4102"),
        ("4103", "4102"),
        ("4102", "4104"),
        ("4104", "4105"),
        ("4101", "4102"),
    ]
    expected = dict.fromkeys(("4101", "4102", "4103", "4104"), "4105")

    for order in (claims, list(reversed(claims))):
        result = resolve_scopus_aliases(order, available_ids={"4102", "4105"})
        assert result.aliases == expected
        assert result.unresolved == {}


@pytest.mark.parametrize(
    ("claims", "blocked", "reason"),
    [
        (
            [("4101", "4102"), ("4102", "4103"), ("4102", "4104")],
            {"4101", "4102"},
            "conflicting targets",
        ),
        (
            [("4101", "4102"), ("4102", "4103"), ("4103", "4102")],
            {"4101", "4102", "4103"},
            "cycle",
        ),
        ([("4101", "4101")], {"4101"}, "cycle"),
        ([("4101", "4102"), ("4102", "4199")], {"4101", "4102"}, "missing active target"),
        ([("4101", "4102"), ("4102", None)], {"4101", "4102"}, "missing target ID"),
    ],
)
def test_invalid_paths_do_not_block_an_independent_redirect(
    claims: list[tuple[str, str | None]], blocked: set[str], reason: str
) -> None:
    """Reject the whole unsafe path, but resolve independent claims."""
    result = resolve_scopus_aliases(
        [*claims, ("4110", "4111")], available_ids={"4102", "4103", "4104", "4111"}
    )

    assert result.aliases == {"4110": "4111"}
    assert result.unresolved.keys() == blocked
    assert all(reason in diagnostic for diagnostic in result.unresolved.values())
