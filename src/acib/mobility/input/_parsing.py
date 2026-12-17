# Copyright © 2026 TU Wien

"""Parse serialized Mobility inputs and coerce their identifiers."""

from __future__ import annotations

import ast
from typing import Any

import pandas as pd


def parse_single_identifier(value: Any) -> int | None:
    """Parse the first valid integral identifier from a value.

    :param value: Scalar or serialized identifier value.
    :return: Parsed identifier, or ``None`` when no value is usable.
    """
    identifiers = parse_sequence(value)
    return identifiers[0] if identifiers else None


def normalize_identifier(value: Any) -> str | None:
    """Normalize null and integral-float spellings of identifiers."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null"}:
        return None
    return text[:-2] if text.endswith(".0") and text[:-2].isdigit() else text


def parse_mapping(value: Any) -> dict[str, list[int]]:
    """Parse a mapping of current profile IDs to historical IDs."""
    parsed = parse_literal(value)
    if not isinstance(parsed, dict):
        return {}
    return {
        str(identifier): ids
        for identifier, history in parsed.items()
        if (ids := parse_sequence(history))
    }


def parse_sequence(value: Any) -> list[int]:
    """Parse unique integral IDs from a scalar or sequence."""
    parsed = parse_literal(value)
    if parsed is None:
        return []
    values = parsed if isinstance(parsed, (list, tuple, set)) else [parsed]
    series = pd.to_numeric(pd.Series(list(values), dtype="object"), errors="coerce").dropna()
    return series.astype("int64").drop_duplicates().tolist()


def parse_literal(value: Any) -> Any:
    """Parse Python-literal serialized values, retaining unparseable text."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (dict, list, tuple, set)):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return text


def coerce_int_column(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return a copy with a column numerically coerced."""
    result = frame.copy()
    result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def ensure_column(frame: pd.DataFrame, column: str, default: Any) -> None:
    """Add a missing schema column with its given default value."""
    if column not in frame:
        frame[column] = default
