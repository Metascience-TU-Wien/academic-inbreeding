# Copyright © 2026 TU Wien

"""Boundary tests for the shared p-value reporting policy."""

import math

import pytest

from acib.common.significance import format_p_value, significance_code


@pytest.mark.parametrize(
    ("p_value", "display", "stars"),
    [
        (math.nextafter(0.005, -math.inf), "0.0050", "**"),
        (0.005, "0.0050", "*"),
        (math.nextafter(0.005, math.inf), "0.0050", "*"),
        (math.nextafter(0.05, -math.inf), "0.0500", "*"),
        (0.05, "0.0500", ""),
        (math.nextafter(0.05, math.inf), "0.0500", ""),
        (math.nextafter(0.0001, -math.inf), "0.0001", "**"),
        (0.0001, "0.0001", "**"),
        (math.nextafter(0.0001, math.inf), "0.0001", "**"),
        (0.0000499, "0.0000", "**"),
        (0.0000501, "0.0001", "**"),
        (1e-100, "0.0000", "**"),
        (0.0, "0.0000", "**"),
        (0.2, "0.2000", ""),
        (1.0, "1.0000", ""),
    ],
)
def test_p_value_display_uses_four_decimals_and_classifies_before_rounding(
    p_value: float, display: str, stars: str
) -> None:
    assert significance_code(p_value) == stars
    assert format_p_value(p_value) == display
    assert format_p_value(p_value, symbols=True) == display + stars


@pytest.mark.parametrize("p_value", [None, math.nan, math.inf, -math.inf, -0.01, 1.01])
def test_p_value_missing_marker_has_no_stars(p_value: float | None) -> None:
    assert significance_code(p_value) == ""
    assert format_p_value(p_value) == "NA"
    assert format_p_value(p_value, missing="", symbols=True) == ""
