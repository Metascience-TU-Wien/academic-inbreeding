# Copyright © 2026 TU Wien

"""Characterize the shared name primitives across their public imports."""

from importlib import import_module

import pytest

from acib.common.names import (
    given_tokens,
    normalize_person_name,
    surname_match_keys,
    unmatched_name_tokens,
)


@pytest.mark.parametrize("with_regex", [True, False])
def test_normalization_keeps_transliteration_and_edge_spaces(
    monkeypatch: pytest.MonkeyPatch, with_regex: bool
) -> None:
    """Keep the same normalization on both optional-regex paths."""
    module = import_module(normalize_person_name.__module__)
    if not with_regex:
        monkeypatch.setattr(module, "regex", None)
    elif module.regex is None:
        pytest.skip("Optional regex dependency is not installed")
    assert normalize_person_name("  Vaérn—Quøll  ") == " varn quoll "
    assert normalize_person_name(" ") == ""


def test_blocking_includes_fused_surnames_but_keeps_token_contracts() -> None:
    """Keep both blocking forms and distinct, unordered given-name tokens."""
    assert surname_match_keys("Vaern-Quoll") == {"varn", "quoll", "varnquoll"}
    tokens = given_tokens("Zi. Zella-Zella")
    assert isinstance(tokens, set)
    assert tokens == {"Zi", "Zella"}


def test_alignment_can_reassign_a_token_to_find_a_complete_match() -> None:
    """Use one-to-one alignment rather than accepting the first match greedily."""
    supported = {("flex", "first"), ("flex", "second"), ("fixed", "first")}

    def compatible(left: str, right: str) -> bool:
        """Check whether the fictional alignment permits this token pair."""
        return (left, right) in supported

    assert unmatched_name_tokens(["flex", "fixed"], ["first", "second"], compatible=compatible) == (
        [],
        [],
    )


def test_alignment_preserves_duplicate_and_unmatched_token_order() -> None:
    """Leave unused duplicates in encounter order and prefer exact matches."""
    supported = {("same", "other")}

    def compatible(left: str, right: str) -> bool:
        """Permit exact equality and one additional fictional variant."""
        return left == right or (left, right) in supported

    assert unmatched_name_tokens(
        ["first", "same", "last", "same"], ["other", "same", "tail"], compatible=compatible
    ) == (["first", "last"], ["tail"])
    assert unmatched_name_tokens(["same"], ["other", "same"], compatible=compatible) == (
        [],
        ["other"],
    )
    assert unmatched_name_tokens(
        ["same", "before", "same", "after"], ["same"], compatible=compatible
    ) == (["before", "same", "after"], [])
