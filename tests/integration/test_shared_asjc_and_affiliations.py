# Copyright © 2026 TU Wien

"""Characterize scalar ASJC parsing and university lookups across stages."""

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from acib.mobility import input as mobility_input
from acib.mobility.analysis import classification
from acib.name_disambiguation import parsing, service
from acib.name_disambiguation.scoring import context as scoring_context
from acib.name_disambiguation.selection.evidence import (
    affiliations as selection_affiliations,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (pd.NA, None),
        (pd.NaT, None),
        (np.nan, None),
        (float("inf"), None),
        (" -inf ", None),
        ("NaN", None),
        (" ", None),
        ("invalid", None),
        (b"1107", None),
        (True, None),
        (np.bool_(True), None),
        (0, None),
        ("-0.0", None),
        (1107, 1107),
        (1107.0, 1107),
        (np.int64(1107), 1107),
        (np.float32(1107.0), 1107),
        (Decimal("1107.0"), 1107),
        (" +1107.0 ", 1107),
        ("1.107e3", 1107),
        ("-1107", -1107),
        (1107.5, None),
        ([1107], None),
        (np.array([1107, 1108]), None),
        (pd.Series([1107, 1108]), None),
        ({"code": 1107}, None),
        (2**53 + 1, 2**53),
    ],
)
def test_scalar_asjc_parsers_preserve_values_and_types(value: object, expected: int | None) -> None:
    """Keep the text-to-float contract for both stage entry points."""
    for parser in (mobility_input.parse_subject_area_code, scoring_context.parse_subject_area_code):
        result = parser(value)
        assert result == expected
        assert type(result) is type(expected)


def test_disambiguation_profile_parser_has_a_different_scalar_contract() -> None:
    """Do not apply the article-evidence conversion to profile subject codes."""
    assert parsing.parse_subject_area_code(2**53 + 1) == 2**53 + 1
    assert parsing.parse_subject_area_code(Decimal(1107)) is None


@pytest.mark.parametrize(
    ("name", "mobility_ids", "disambiguation_ids"),
    [
        ("MÉRROW", [103], ["103"]),
        ("mérrow", [202], ["202"]),
        ("Mérrow", [202], ["202"]),
        ("Empty", [], []),
        ("  MÉRROW  ", [103], []),
        ("Farnvick", [-9999, 20, 100], ["100", "20"]),
        ("missing", [], []),
        ("", [], []),
        ("null", [], ["701"]),
    ],
)
def test_university_lookup_preserves_match_precedence_and_stage_contracts(
    name: str,
    mobility_ids: list[int],
    disambiguation_ids: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep exact keys, first casefold matches, and the distinct ID normalization."""
    mapping = {
        "mérrow": [202],
        "MÉRROW": [103],
        "empty": [303],
        "Empty": [],
        "Farnvick": [100, 20, 20, -9999],
        "null": [701],
    }
    monkeypatch.setattr(classification, "SCOPUS_ID_MAPPING", mapping)
    monkeypatch.setattr(selection_affiliations, "SCOPUS_ID_MAPPING", mapping)
    assert classification.scopus_affiliation_ids_for_university(name) == mobility_ids
    assert service.scopus_affiliation_ids_for_university(name) == disambiguation_ids


def test_mobility_lookup_preserves_override_and_missing_value_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit map, even an empty one, takes precedence over the default."""
    monkeypatch.setattr(classification, "SCOPUS_ID_MAPPING", {"Farnvick": [100]})
    lookup = classification.scopus_affiliation_ids_for_university
    assert lookup(None) == lookup(pd.NA) == lookup(np.nan) == []
    assert lookup("Farnvick", mapping={}) == []
    assert lookup("farnvick", mapping={"Farnvick": [20]}) == [20]
