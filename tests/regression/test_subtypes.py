# Copyright © 2026 TU Wien

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from acib.regression.input import build_regression_inputs
from acib.regression.schemas import RegressionInputOutputSchema


def _author_articles() -> pd.DataFrame:
    """Create deterministic mixed-subtype article evidence."""
    return pd.DataFrame(
        {
            "eid": ["research-1", "research-2", "affiliation-only", "unknown"],
            "subtype": [" AR ", "Cp", "le", "unlisted"],
            "cover_date": ["2010-01-01", "2012-01-01", "1990-01-01", "1980-01-01"],
            "author_ids": ["prof;A", "prof;B", "prof;C", "prof;D"],
            "pp_top_10": [1.0, 0.0, 1.0, 0.0],
            "hazen_perc_med": [90.0, 10.0, 80.0, 20.0],
            "article_general_asjc_subject_areas": [
                {2700: "Medicine"},
                {3200: "Psychology"},
                {1500: "Chemical Engineering"},
                {1600: "Chemistry"},
            ],
        }
    )


def _authors() -> pd.DataFrame:
    """Create one eligible researcher with an older Mobility first date."""
    return pd.DataFrame(
        {
            "author_ids": ["prof"],
            "selected_disambiguated_cluster_id": ["cluster-prof"],
            "sc_id": [101],
            "person_title": ["Univ.-Prof. Dr."],
            "is_inbreeding_proxy": [True],
            "n_unique": [4],
            "academic_age_years": [20],
            "first_date": ["1980-01-01"],
            "last_date": ["2020-01-01"],
            "median_coauthors_per_publication": [2.0],
            "mean_coauthors_per_publication": [3.0],
            "n_away_years_domestic_period": [1],
            "n_away_years_abroad_period": [2],
            "n_author_away_years_domestic": [1],
            "n_author_away_years_abroad": [2],
            "n_author_away_years_domestic_period": [1],
            "n_author_away_years_abroad_period": [2],
        }
    )


def _build(
    articles: pd.DataFrame | None = None,
    *,
    min_first_year: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result = build_regression_inputs(
        author_articles=_author_articles() if articles is None else articles,
        authors=_authors(),
        min_publications=0,
        min_first_year=min_first_year,
    )
    return result.regression_input, result.field_shares.shares


def test_research_subtypes_drive_field_shares_core_and_first_year() -> None:
    regression, shares = _build()

    assert regression.loc[0, "first_year"] == 2010
    assert regression.loc[0, "n_coauthors_50"] == 2
    assert regression.loc[0, "coauthors_50_reachable"] == 1
    assert regression.loc[0, "median_coauthors_per_publication"] == 2.0
    assert regression.loc[0, "mean_coauthors_per_publication"] == 3.0
    assert shares.loc[0, "med_share"] == 0.5
    assert shares.loc[0, "psych_share"] == 0.5
    assert shares.loc[0, "chem_eng_share"] == 0.0
    RegressionInputOutputSchema.validate(regression, lazy=True)


def test_regression_input_contract_rejects_missing_median_column() -> None:
    """Require median evidence in existing and newly built regression artifacts."""
    regression, _ = _build()

    with pytest.raises(SchemaErrors, match="median_coauthors_per_publication"):
        RegressionInputOutputSchema.validate(
            regression.drop(columns="median_coauthors_per_publication"),
            lazy=True,
        )


def test_subtype_filter_does_not_change_outcomes_or_publication_counts() -> None:
    regression, _ = _build()
    row = regression.iloc[0]

    assert row["n_public"] == 4
    assert row["pp_top_10"] == 0.5
    assert row["hazen_perc_med"] == 50.0
    assert row["public_prod"] == pytest.approx(4 / 41)


def test_min_first_year_uses_research_first_year() -> None:
    regression, _ = _build(min_first_year=2000)

    assert regression["first_year"].tolist() == [2010]


def test_missing_subtype_column_is_an_error() -> None:
    articles = _author_articles().drop(columns="subtype")

    with pytest.raises(KeyError, match="missing required column 'subtype'"):
        _build(articles)


def test_missing_and_unlisted_subtypes_are_excluded() -> None:
    articles = _author_articles()
    articles.loc[2, "subtype"] = pd.NA
    articles.loc[3, "subtype"] = "other"
    regression, shares = _build(articles)

    assert regression.loc[0, "first_year"] == 2010
    assert regression.loc[0, "n_coauthors_50"] == 2
    assert shares.loc[0, "med_share"] == 0.5
    assert shares.loc[0, "psych_share"] == 0.5


def test_no_research_publication_year_leaves_first_year_missing() -> None:
    articles = _author_articles()
    articles["subtype"] = ["le", "ed", "no", None]
    regression, _ = _build(articles)

    assert np.isnan(regression.loc[0, "first_year"])
    assert regression.loc[0, "n_coauthors_50"] == 0
    assert regression.loc[0, "med_share"] == 0.0
