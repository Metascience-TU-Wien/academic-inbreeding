# Copyright © 2026 TU Wien

"""Build the corpus-based first-name frequency index."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import pandas as pd

from acib.constants import GIVEN_NAME
from acib.name_disambiguation.constants import CANONICAL_GIVEN_NAME
from acib.name_disambiguation.models import AuthorRecord
from acib.name_disambiguation.parsing import author_from_row
from acib.name_disambiguation.scoring.common import canonical_first_name


@dataclass(slots=True)
class FirstNameFrequencyIndex:
    """Corpus-derived frequency cutoff and common given-name set.

    :param counts: Frequency counts by normalized first name.
    :param general_names: Names considered common for scoring.
    :param threshold_count: Count cutoff used to create ``general_names``.
    """

    counts: dict[str, int]
    general_names: set[str]
    threshold_count: int


def build_first_name_frequency_index(
    authors: pd.DataFrame | list[AuthorRecord] | None,
    name_frequency_df: pd.DataFrame | None,
) -> FirstNameFrequencyIndex | None:
    """Estimate which first names are general/common from a large corpus.

    :param authors: Candidate frame or parsed author records.
    :param name_frequency_df: Optional corpus with a given-name column.
    :return: Frequency index, or ``None`` when no names are available.
    """
    if name_frequency_df is not None and GIVEN_NAME in name_frequency_df.columns:
        first_names = name_frequency_df[GIVEN_NAME].dropna().map(canonical_first_name)
        first_names = first_names[first_names != ""]
        counts = first_names.value_counts().to_dict()
    elif isinstance(authors, pd.DataFrame):
        first_names = authors.get(CANONICAL_GIVEN_NAME, pd.Series(dtype=str)).map(
            canonical_first_name
        )
        first_names = first_names[first_names != ""]
        counts = first_names.value_counts().to_dict()
    else:
        counts = Counter[str]()

    if not counts and authors is not None and not isinstance(authors, pd.DataFrame):
        for author in authors:
            if not isinstance(author, AuthorRecord):
                author = author_from_row(author)
            given_names = [
                author.canonical_given_name,
                *(variant.canonical_given_name for variant in author.name_variants),
            ]
            for given_name in given_names:
                first_name = canonical_first_name(given_name)
                if first_name:
                    counts[first_name] += 1

    if not counts:
        return None

    ranked_counts = sorted(counts.values(), reverse=True)
    percentile_index = max(0, math.ceil(len(ranked_counts) * 0.05) - 1)
    threshold_count = max(10, ranked_counts[percentile_index]) if ranked_counts else 10
    general_names = {name for name, count in counts.items() if count >= threshold_count}

    return FirstNameFrequencyIndex(
        counts=dict(counts),
        general_names=general_names,
        threshold_count=threshold_count,
    )
