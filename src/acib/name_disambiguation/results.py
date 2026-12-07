# Copyright © 2026 TU Wien

"""Typed in-memory inputs and results for name disambiguation."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from acib.common.geography import CityCountry
from acib.name_disambiguation.current_affiliations import CurrentAffiliationIndex
from acib.name_disambiguation.models import (
    BatchDisambiguationResult,
    StructuredProfileName,
)


@dataclass(frozen=True, slots=True)
class NameDisambiguationInputs:
    """Validated input tables for researcher-author disambiguation.

    :param matched_researchers: Producer-owned matching rows and their metadata.
    :param article_authors: Publication-author evidence used during scoring.
    :param article_references: Citation edges used during scoring.
    :param author_addresses: Direct affiliation address pairs keyed by Scopus ID.
    :param affiliation_addresses: Normalized location pairs keyed by affiliation ID.
    :param structured_profile_names: Original normalized profile names keyed by Scopus ID.
    :param candidate_orcids: Unambiguous candidate ORCIDs keyed by Scopus ID.
    :param author_aliases: Resolved history from the candidate CSV, or ``None`` for in-memory input.
    :param active_profiles: Original profile evidence for history-only replacements.
    :param picker_profile_asjc: Unambiguous same-ID profile codes for empty picker records.
    :param current_affiliations: Original current-affiliation scoring evidence, when available.
    """

    matched_researchers: pd.DataFrame
    article_authors: pd.DataFrame
    article_references: pd.DataFrame
    author_addresses: dict[str, frozenset[CityCountry]] = field(default_factory=dict)
    affiliation_addresses: dict[str, CityCountry] = field(default_factory=dict)
    structured_profile_names: dict[str, StructuredProfileName] = field(default_factory=dict)
    candidate_orcids: dict[int, str] = field(default_factory=dict)
    author_aliases: dict[str, str] | None = None
    active_profiles: pd.DataFrame | None = None
    picker_profile_asjc: dict[str, frozenset[int]] = field(default_factory=dict)
    current_affiliations: CurrentAffiliationIndex | None = None


@dataclass(frozen=True, slots=True)
class NameDisambiguationResult:
    """Complete tabular and per-batch results from disambiguation.

    :param batch_results: Per-researcher decisions, clusters, selections, and scores.
    :param pair_decisions: Collected pair-level decision artifact table.
    :param clusters: Collected author-cluster membership table.
    :param final_author_selection: Collected researcher-selection table.
    :param final_author_selection_scores: Collected cluster-score diagnostics.
    """

    batch_results: list[BatchDisambiguationResult]
    pair_decisions: pd.DataFrame
    clusters: pd.DataFrame
    final_author_selection: pd.DataFrame
    final_author_selection_scores: pd.DataFrame
