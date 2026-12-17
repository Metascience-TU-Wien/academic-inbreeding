# Copyright © 2026 TU Wien

"""Prepare publication rows and retain their original author positions."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from acib.constants import (
    EID,
    SUBJECT_AREAS,
)
from acib.mobility.constants import (
    ARTICLE_SUBTYPE,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS as ARTICLE_ASJC_FIELD_COLUMN,
    RESEARCH_PUBLICATION_SUBTYPES,
)
from acib.mobility.input import general_asjc_subject_area_dict
from acib.name_disambiguation.constants import AUTHOR_IDS
from acib.regression.constants import (
    ARTICLE_IMPACT_COLUMN_ALIASES,
    ARTICLE_IMPACT_ID,
    ARTICLE_IMPACT_PASSTHROUGH_COLUMNS,
    CLASS_NAME,
    DI1,
    DI5,
    FRACTIONAL_TOP_COLUMNS,
    IMPACT_ASJC_FIELD_COLUMN,
)
from acib.regression.fields import impact_asjc_subject_area
from acib.regression.input.history import remap_publication_author_slots

_PUBLICATION_AUTHOR_IDS = "_publication_author_ids"
_ORDERED_PUBLICATION_AUTHOR_SLOTS = "_ordered_publication_author_slots"


def merge_article_impact_indicators(
    *, author_articles: pd.DataFrame, article_impacts: pd.DataFrame | None
) -> pd.DataFrame:
    """Merge impact records using ``item_id`` preferentially and preserve existing values.

    :param author_articles: Publication-author records keyed by EID.
    :param article_impacts: Optional impact records keyed by item ID or EID.
    :return: Joined records with canonical impact columns.
    :raises KeyError: If either nonempty input lacks its required identifier.
    """
    if article_impacts is None or article_impacts.empty:
        return author_articles
    if EID not in author_articles:
        raise KeyError("Article data is missing required column for impact merge: 'eid'")
    key = ARTICLE_IMPACT_ID if ARTICLE_IMPACT_ID in article_impacts else EID
    if key not in article_impacts:
        raise KeyError("Article impact data must contain 'item_id' or 'eid'.")
    impacts = normalize_article_impact_columns(article_impacts.rename(columns={key: EID}).copy())
    columns = [
        EID,
        *[c for c in ARTICLE_IMPACT_COLUMN_ALIASES if c in impacts],
        *[c for c in ARTICLE_IMPACT_PASSTHROUGH_COLUMNS if c in impacts],
    ]
    result = author_articles.merge(
        impacts[columns].drop_duplicates(subset=[EID]), on=EID, how="left", suffixes=("", "_impact")
    )
    for column in (*ARTICLE_IMPACT_COLUMN_ALIASES, *ARTICLE_IMPACT_PASSTHROUGH_COLUMNS):
        impact_column = f"{column}_impact"
        if impact_column in result:
            result[column] = (
                result[column].combine_first(result[impact_column])
                if column in result
                else result[impact_column]
            )
            result = result.drop(columns=[impact_column])
    return result


def normalize_article_impact_columns(author_articles: pd.DataFrame) -> pd.DataFrame:
    """Convert supported source impact aliases into canonical numeric columns.

    :param author_articles: Records that may contain impact aliases.
    :return: Copied data with available canonical indicators.
    """
    result = author_articles.copy()
    for output, aliases in ARTICLE_IMPACT_COLUMN_ALIASES.items():
        source = next((column for column in aliases if column in result), None)
        if source is not None:
            result[output] = pd.to_numeric(result[source], errors="coerce")
    return result


def normalize_fractional_top_columns(author_articles: pd.DataFrame) -> pd.DataFrame:
    """Ensure fractional top-percentile indicators remain numeric and present.

    :param author_articles: Publication records.
    :return: Copied data with numeric fractional indicators.
    """
    result = author_articles.copy()
    for column in FRACTIONAL_TOP_COLUMNS:
        if column not in result:
            result[column] = np.nan
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def prepare_author_articles(
    *,
    author_articles: pd.DataFrame,
    article_impacts: pd.DataFrame | None = None,
    disruption_indicators: pd.DataFrame | None = None,
    author_aliases: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Normalize publication rows and retain author order before exploding author IDs.

    :param author_articles: Publication-author records.
    :param article_impacts: Optional impact records.
    :param disruption_indicators: Optional disruption indicators.
    :param author_aliases: Resolved historical IDs from the Mobility proxy.
    :return: Prepared publication-author records.
    """
    result = merge_article_impact_indicators(
        author_articles=author_articles, article_impacts=article_impacts
    )
    if disruption_indicators is not None and not disruption_indicators.empty:
        indicators = disruption_indicators.rename(columns={"focal_eid": EID}).copy()
        result = result.merge(indicators, on=EID, how="left", suffixes=("", "_di"))
        for col in (DI1, DI5):
            replacement = f"{col}_di"
            if replacement in result:
                result[col] = (
                    result[col].combine_first(result[replacement])
                    if col in result
                    else result[replacement]
                )
                result = result.drop(columns=[replacement])
    result = normalize_fractional_top_columns(normalize_article_impact_columns(result))
    if SUBJECT_AREAS in result and ARTICLE_ASJC_FIELD_COLUMN not in result:
        result[ARTICLE_ASJC_FIELD_COLUMN] = result[SUBJECT_AREAS].map(
            general_asjc_subject_area_dict
        )
    if CLASS_NAME in result and IMPACT_ASJC_FIELD_COLUMN not in result:
        result[IMPACT_ASJC_FIELD_COLUMN] = result[CLASS_NAME].map(impact_asjc_subject_area)
    if AUTHOR_IDS in result:
        raw_slots = result[AUTHOR_IDS].map(
            lambda value: _parse_author_identifier_source(value, keep_blank_slots=True)
        )
        identifiers = raw_slots.map(lambda slots: [str(slot) for slot in slots])
        if author_aliases:
            aliases = author_aliases
            identifiers = identifiers.map(
                lambda slots: remap_publication_author_slots(slots, aliases)
            )
        result[_ORDERED_PUBLICATION_AUTHOR_SLOTS] = identifiers.where(
            ~raw_slots.map(lambda slots: isinstance(slots, set)), None
        )
        result[AUTHOR_IDS] = identifiers
        result[_PUBLICATION_AUTHOR_IDS] = result[AUTHOR_IDS].map(
            lambda identifiers: sorted(
                {
                    normalized
                    for identifier in identifiers
                    if (normalized := normalize_author_identifier(identifier)) is not None
                }
            )
        )
        result = result.explode(AUTHOR_IDS, ignore_index=True)
        result[AUTHOR_IDS] = result[AUTHOR_IDS].map(normalize_author_identifier)
        result = result.dropna(subset=[AUTHOR_IDS]).reset_index(drop=True)
    return result


def author_identifier_values(value: Any) -> list[str]:
    """Parse author identifiers from collection, Python literal, or semicolon text.

    :param value: Serialized or structured author identifiers.
    :return: Parsed identifiers, excluding null-like values.
    """
    return [str(item) for item in _parse_author_identifier_source(value)]


def _parse_author_identifier_source(
    value: Any, *, keep_blank_slots: bool = False
) -> list[Any] | tuple[Any, ...] | set[Any]:
    """Parse authorship metadata without inventing order for unordered collections.

    :param value: Serialized or structured author identifiers.
    :param keep_blank_slots: Keep blank semicolon slots when author positions are needed.
    :return: Author identifier values in their source container when available.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, set)):
        return value
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null"}:
        return []
    parsed = parse_python_literal(text)
    if isinstance(parsed, (list, tuple, set)):
        return parsed
    parts = [part.strip() for part in text.split(";")]
    return parts if keep_blank_slots else [part for part in parts if part]


def normalize_author_identifier(value: Any) -> str | None:
    """Normalize one author identifier and discard missing values.

    :param value: Author identifier.
    :return: Normalized identifier or ``None``.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none", "null"}:
        return None
    return text[:-2] if text.endswith(".0") and text[:-2].isdigit() else text


def parse_python_literal(value: Any) -> Any:
    """Safely parse Python-literal text, mapping invalid or null-like values to ``None``.

    :param value: Value or serialized literal.
    :return: Parsed value, original non-string value, or ``None``.
    """
    if (
        value is None
        or value is pd.NA
        or value is pd.NaT
        or (isinstance(value, float) and np.isnan(value))
    ):
        return None
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return None


def research_subtype_articles(articles: pd.DataFrame) -> pd.DataFrame:
    """Select publications assigned to the approved Research subtype groups.

    :param articles: Publication-author records with a subtype field.
    :return: Research-subtype rows in their original order.
    :raises KeyError: If the subtype field is absent.
    """
    return articles.loc[_research_subtype_mask(articles)].copy()


def _research_subtype_mask(articles: pd.DataFrame) -> pd.Series:
    if ARTICLE_SUBTYPE not in articles:
        raise KeyError(f"Regression article input is missing required column '{ARTICLE_SUBTYPE}'.")
    subtype = articles[ARTICLE_SUBTYPE].astype("string").str.strip().str.casefold()
    return subtype.isin(RESEARCH_PUBLICATION_SUBTYPES)
