# Copyright © 2026 TU Wien

"""Shared presentation rules for statistical p-values and significance symbols."""

from __future__ import annotations

import math

SIGNIFICANCE_NOTE_LATEX = (
    r"Significance levels: $^{*}0.005 \leq p < 0.05$ (suggestive evidence), "
    r"$^{**}p < 0.005$ (statistically significant)."
)
SIGNIFICANCE_NOTE_TEXT = (
    "Significance levels: * 0.005 <= p < 0.05 (suggestive evidence), "
    "** p < 0.005 (statistically significant)."
)
_LATEX_TWO_STAR_SPACE = r"table-space-text-post={\textsuperscript{**}}"
LATEX_P_VALUE_COLUMN = f"S[table-format=1.4,{_LATEX_TWO_STAR_SPACE}]"
LATEX_SIGNED_P_VALUE_COLUMN = f"S[table-format=-2.4,{_LATEX_TWO_STAR_SPACE}]"


def _defined(p_value: float | None) -> bool:
    return p_value is not None and math.isfinite(p_value) and 0 <= p_value <= 1


def significance_code(p_value: float | None) -> str:
    """Classify an unrounded p-value for presentation, without changing inference.

    :param p_value: Original p-value, or missing.
    :return: Two stars for significance, one for suggestive evidence, or no symbol.
    """
    if p_value is None or not _defined(p_value):
        return ""
    if p_value < 0.005:
        return "**"
    return "*" if p_value < 0.05 else ""


def format_p_value(p_value: float | None, *, missing: str = "NA", symbols: bool = False) -> str:
    """Format a p-value at publication precision without rounding its classification.

    :param p_value: Original p-value, or missing.
    :param missing: Marker to use when the p-value is undefined.
    :param symbols: Whether to append the significance symbol in plain text.
    :return: Four-decimal p-value and optional symbol.
    """
    if p_value is None or not _defined(p_value):
        return missing
    value = f"{p_value:.4f}"
    return value + significance_code(p_value) if symbols else value


def format_latex_p_value(p_value: float | None, *, missing: str) -> str:
    """Format an unrounded p-value for a LaTeX table with siunitx numeric alignment.

    :param p_value: Original p-value, or missing.
    :param missing: LaTeX marker to use when the p-value is undefined.
    :return: Numeric input for siunitx, with a superscript when applicable.
    """
    value = format_p_value(p_value, missing=missing)
    stars = significance_code(p_value)
    return rf"{value}\textsuperscript{{{stars}}}" if stars else value
