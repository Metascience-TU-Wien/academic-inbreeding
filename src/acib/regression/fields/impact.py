# Copyright © 2026 TU Wien

"""Resolve article impact class labels to regression ASJC fields."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from acib.name_disambiguation.asjc import ASJC_TAXONOMY

from .taxonomy import (
    ASJC_FIELD_NAMES,
    ASJC_MAJOR_FIELDS,
    major_asjc_code,
)

IMPACT_CLASS_NAME_ALIASES: dict[str, int] = {
    "Tourism, Leisure and Hospitality Management": 1400,
    "Electronic, Optical and Magnetic Materials": 2500,
    "Surfaces, Coatings and Films": 2500,
    "Atomic and Molecular Physics, and Optics": 3100,
    "Radiology, Nuclear Medicine and Imaging": 2700,
    "Public Health, Environmental and Occupational Health": 2700,
    "Health, Toxicology and Mutagenesis": 2300,
    "Management, Monitoring, Policy and Law": 2300,
}


@lru_cache(maxsize=1)
def impact_class_name_asjc_map() -> dict[str, int]:
    """Map normalized impact ``class_name`` labels to ASJC major-field codes.

    :return: Normalized labels mapped to major-field codes.
    """
    mapping: dict[str, int] = {}
    for code, entry in ASJC_TAXONOMY.items():
        major_code = major_asjc_code(code)
        if major_code not in ASJC_FIELD_NAMES:
            continue
        add_impact_class_name(mapping, entry.description, major_code)
        if code == major_code:
            add_impact_class_name(mapping, entry.description.removeprefix("General "), major_code)
    for code, description in ASJC_MAJOR_FIELDS.items():
        add_impact_class_name(mapping, description, code)
        add_impact_class_name(mapping, f"{description} (all)", code)
    for label, code in IMPACT_CLASS_NAME_ALIASES.items():
        add_impact_class_name(mapping, label, code)
    return mapping


def add_impact_class_name(mapping: dict[str, int], label: str, major_code: int) -> None:
    """Add a normalized class-name label to an ASJC lookup.

    :param mapping: Lookup to update.
    :param label: Impact-file class label.
    :param major_code: Corresponding ASJC major-field code.
    """
    normalized = normalize_impact_class_name(label)
    if normalized:
        mapping[normalized] = major_code


def impact_asjc_subject_area(value: Any) -> dict[int, str]:
    """Estimate ASJC major fields from an impact-file ``class_name`` value.

    :param value: Impact-file class-name value.
    :return: Recognized major codes mapped to their descriptions.
    """
    codes = impact_asjc_major_codes(value)
    return {code: ASJC_MAJOR_FIELDS[code] for code in codes if code in ASJC_MAJOR_FIELDS}


def impact_asjc_major_codes(value: Any) -> tuple[int, ...]:
    """Infer recognized ASJC major codes from an impact class-name value.

    :param value: Impact-file class-name value.
    :return: Recognized major codes in ascending order.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return ()
    if isinstance(value, float) and np.isnan(value):
        return ()
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null", "{}"}:
        return ()

    mapping = impact_class_name_asjc_map()
    codes = {
        code
        for label in matched_impact_class_name_labels(text)
        if (code := mapping.get(normalize_impact_class_name(label)))
    }
    return tuple(sorted(codes))


def impact_class_name_tokens(value: str) -> tuple[str, ...]:
    """Split a serialized impact class-name value into nonempty tokens.

    :param value: Serialized class-name value.
    :return: Trimmed tokens in source order.
    """
    text = value.strip().strip("{}").strip()
    return tuple(token.strip() for token in text.split(",") if token.strip())


def matched_impact_class_name_labels(value: str) -> tuple[str, ...]:
    """Return full ASJC labels matched from a possibly comma-containing class string.

    :param value: Serialized impact class-name value.
    :return: Matched labels in source order.
    """
    matched, _ = parse_impact_class_name_labels(value)
    return matched


def unmatched_impact_class_name_labels(value: str) -> tuple[str, ...]:
    """Return fragments that cannot be covered by known ASJC labels.

    :param value: Serialized impact class-name value.
    :return: Unmatched fragments in source order.
    """
    _, unmatched = parse_impact_class_name_labels(value)
    return unmatched


def parse_impact_class_name_labels(value: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Separate recognized labels from unmatched class-name fragments.

    :param value: Serialized impact class-name value.
    :return: Matched labels and unmatched fragments, in source order.
    """
    parts = impact_class_name_tokens(value)
    if not parts:
        return (), ()
    known_labels = impact_class_name_asjc_map()
    _, segments = best_impact_class_name_segments(parts, known_labels=set(known_labels))
    matched: list[str] = []
    unmatched: list[str] = []
    current_unmatched: list[str] = []
    for is_known, start, end in segments:
        label = ", ".join(parts[start:end])
        if is_known:
            if current_unmatched:
                unmatched.append(", ".join(current_unmatched))
                current_unmatched = []
            matched.append(label)
        else:
            current_unmatched.extend(parts[start:end])
    if current_unmatched:
        unmatched.append(", ".join(current_unmatched))
    return tuple(matched), tuple(unmatched)


def best_impact_class_name_segments(
    parts: tuple[str, ...], *, known_labels: set[str]
) -> tuple[int, list[tuple[bool, int, int]]]:
    """Find a maximum-coverage segmentation into known class labels.

    :param parts: Ordered fragments from a class-name value.
    :param known_labels: Normalized labels recognized by the ASJC lookup.
    :return: Coverage score and ordered known/unknown segment boundaries.
    """
    n_parts = len(parts)
    best: list[tuple[int, list[tuple[bool, int, int]]]] = [(-1, []) for _ in range(n_parts + 1)]
    best[n_parts] = (0, [])
    for index in range(n_parts - 1, -1, -1):
        suffix_score, suffix_segments = best[index + 1]
        best_score = suffix_score
        best_segments = [(False, index, index + 1), *suffix_segments]
        for end in range(n_parts, index, -1):
            label = ", ".join(parts[index:end])
            if normalize_impact_class_name(label) not in known_labels:
                continue
            candidate_score, candidate_segments = best[end]
            candidate_score += end - index
            if candidate_score > best_score:
                best_score = candidate_score
                best_segments = [(True, index, end), *candidate_segments]
        best[index] = (best_score, best_segments)
    return best[0]


def normalize_impact_class_name(value: str) -> str:
    """Normalize a class-name label for case- and punctuation-insensitive matching.

    :param value: Class-name label.
    :return: Normalized label.
    """
    normalized = value.casefold().replace("&", " and ")
    normalized = re.sub(r"\(all\)", " ", normalized)
    normalized = re.sub(r"^\s*general\s+", "", normalized)
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()
