# Copyright © 2026 TU Wien

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaError

from acib.regression.data import prepare_regression_data
from acib.regression.input import build_regression_input
from acib.regression.models.specs import (
    MODEL9_REFERENCE_TERMS,
    PAPER_REGRESSION_MODEL_TERMS,
)
from acib.regression.schemas import RegressionInputOutputSchema


def _articles(author_lists: list[str]) -> pd.DataFrame:
    """Create deterministic article-author rows for a professor."""
    return pd.DataFrame(
        {
            "eid": [f"p{index}" for index in range(1, len(author_lists) + 1)],
            "subtype": ["ar"] * len(author_lists),
            "author_ids": [f"prof;{authors}" if authors else "prof" for authors in author_lists],
        }
    )


def _professor(publication_count: int) -> pd.DataFrame:
    """Create one eligible professor summary row."""
    return pd.DataFrame(
        {
            "author_ids": ["prof"],
            "selected_disambiguated_cluster_id": ["prof-cluster"],
            "sc_id": [101],
            "person_title": ["Univ.-Prof. Dr."],
            "is_inbreeding_proxy": [True],
            "n_unique": [publication_count],
            "academic_age_years": [20],
            "first_date": ["2000-01-01"],
            "median_coauthors_per_publication": [1.5],
            "n_away_years_domestic_period": [0],
            "n_away_years_abroad_period": [0],
            "n_author_away_years_domestic": [0],
            "n_author_away_years_abroad": [0],
            "n_author_away_years_domestic_period": [0],
            "n_author_away_years_abroad_period": [0],
        }
    )


def _concentration(author_lists: list[str]) -> float:
    result = build_regression_input(
        author_articles=_articles(author_lists),
        authors=_professor(len(author_lists)),
        min_publications=0,
    )
    return result.loc[0, "n_coauthors_50"]


def test_coauthor_concentration_matches_ten_publication_example() -> None:
    """Count the smallest ordered coauthor core covering over half the bibliography."""
    result = build_regression_input(
        author_articles=_articles(["A;B", "A;B", "A", "A", "A;C", "B", "C", "D", "E", "F"]),
        authors=_professor(10),
        min_publications=0,
    )
    assert result.loc[0, "n_coauthors_50"] == 2
    assert result.loc[0, "coauthors_50_reachable"] == 1
    RegressionInputOutputSchema.validate(result, lazy=True)


def test_feature_uses_publications_without_impact_data() -> None:
    """Calculate concentration from the full bibliography before impact filtering."""
    articles = _articles(["A;B", "A;B", "A", "A", "A;C", "B", "C", "D", "E", "F"])
    articles["pp_top_10"] = [1.0, 1.0, 1.0, *([np.nan] * 7)]
    result = build_regression_input(
        author_articles=articles,
        authors=_professor(10),
        min_publications=0,
    )
    assert result.loc[0, "n_coauthors_50"] == 2
    assert result.loc[0, "coauthors_50_reachable"] == 1


def test_coauthor_ties_use_stable_ids_and_original_rank_counts() -> None:
    """Keep the original tie order instead of recalculating ranks after removal."""
    # C removes four papers, leaving exactly half. A and B are tied at three
    # papers; A sorts first but adds no new paper, while B then crosses the
    # threshold. Re-ranking or sorting the tie differently would produce 2.
    assert (
        _concentration(
            [
                "A;B;C",
                "A;B;C",
                "A;C",
                "C",
                "B",
                "",
                "",
                "",
            ]
        )
        == 3
    )


def test_unreachable_threshold_uses_zero_and_reachability_flag() -> None:
    """Represent an unreachable threshold with zero plus its binary indicator."""
    result = build_regression_input(
        author_articles=_articles(["A", "A", "", ""]),
        authors=_professor(4),
        min_publications=0,
    )
    assert result.loc[0, "n_coauthors_50"] == 0
    assert result.loc[0, "coauthors_50_reachable"] == 0
    RegressionInputOutputSchema.validate(result, lazy=True)


def test_overlapping_coauthor_publications_are_removed_only_once() -> None:
    """Count the union of coauthor publications rather than summing their counts."""
    # A and B each occur on four papers, but their two shared papers are not
    # removed twice. Two of eight unique publications remain after both.
    assert (
        _concentration(
            [
                "A;B",
                "A;B",
                "A",
                "A",
                "B",
                "B",
                "C",
                "D",
            ]
        )
        == 2
    )


def test_original_m9_specification_remains_unchanged() -> None:
    """Retain the original M9 terms as the reference model."""
    assert PAPER_REGRESSION_MODEL_TERMS["m9"] == (
        *MODEL9_REFERENCE_TERMS,
        "n_coauthors_50",
        "coauthors_50_reachable",
    )
    assert "n_coauthors_50" not in MODEL9_REFERENCE_TERMS
    assert "coauthors_50_reachable" not in MODEL9_REFERENCE_TERMS


def test_log1p_predictor_is_derived_for_robustness_model() -> None:
    """Create the log-transformed covariate without changing the canonical input."""
    data = pd.DataFrame({"n_coauthors_50": [0, 1, 3]})
    prepared = prepare_regression_data(data)
    assert prepared["log1p_n_coauthors_50"].tolist() == pytest.approx(
        [0.0, np.log1p(1), np.log1p(3)]
    )
    assert "log1p_n_coauthors_50" not in data


def test_reachability_contract_rejects_nonbinary_values() -> None:
    """Reject an invalid reachability code at the regression artifact boundary."""
    result = build_regression_input(
        author_articles=_articles(["A", "A", "", ""]),
        authors=_professor(4),
        min_publications=0,
    )
    result.loc[0, "coauthors_50_reachable"] = 2
    with pytest.raises(SchemaError):
        RegressionInputOutputSchema.validate(result)
