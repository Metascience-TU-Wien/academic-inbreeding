# Copyright © 2026 TU Wien

from __future__ import annotations

import pandas as pd
import pytest

from acib.mobility.inbreeding import analyze_academic_inbreeding
from acib.mobility.input import process_input_data


def test_mobility_requires_source_subtype_column() -> None:
    with pytest.raises(KeyError, match="required column 'subtype'"):
        process_input_data(
            author_affiliations=pd.DataFrame(
                [{"affiliation_id": 10, "affiliation_id_parent": pd.NA}]
            ),
            articles=pd.DataFrame(
                [
                    {
                        "eid": "paper",
                        "author_ids": "1001",
                        "author_afids": "10",
                        "cover_date": "2020-01-01",
                    }
                ]
            ),
            resolved_authors=pd.DataFrame(),
            max_workers=1,
        )


def test_mobility_uses_research_and_affiliation_subtype_views() -> None:
    articles = pd.DataFrame(
        [
            {
                "eid": "research-coaffiliated",
                "subtype": " AR ",
                "author_ids": "1001;2001",
                "author_afids": "10-20;30",
                "cover_date": "2000-01-01",
                "subject_areas": '[{"area": "Bioengineering", "code": 1502}]',
            },
            {
                "eid": "research-single",
                "subtype": "cp",
                "author_ids": "1001;2001;2002",
                "author_afids": "10;20;40",
                "cover_date": "2020-01-01",
                "subject_areas": '[{"area": "Chemistry", "code": 1600}]',
            },
            {
                "eid": "affiliation-coaffiliated",
                "subtype": "le",
                "author_ids": "1001;2003",
                "author_afids": "40-50;60",
                "cover_date": "1990-01-01",
                "subject_areas": '[{"area": "Computer Science", "code": 1702}]',
            },
            {
                "eid": "affiliation-single",
                "subtype": "no",
                "author_ids": "1001",
                "author_afids": "30",
                "cover_date": "2025-01-01",
                "subject_areas": '[{"area": "Mathematics", "code": 2600}]',
            },
            {
                "eid": "unlisted",
                "subtype": "er",
                "author_ids": "1001",
                "author_afids": "50",
                "cover_date": "1980-01-01",
            },
            {
                "eid": "missing",
                "subtype": pd.NA,
                "author_ids": "1001",
                "author_afids": "60",
                "cover_date": "1979-01-01",
            },
        ]
    )
    affiliations = pd.DataFrame(
        [
            {"affiliation_id": identifier, "affiliation_id_parent": pd.NA}
            for identifier in (10, 20, 30, 40, 50, 60)
        ]
    )
    resolved_authors = pd.DataFrame(
        [
            {
                "selected_disambiguated_cluster_id": 1001,
                "selected_author_ids": "[1001]",
                "sc_id": 1,
            }
        ]
    )

    result = analyze_academic_inbreeding(
        author_affiliations=affiliations,
        articles=articles,
        resolved_authors=resolved_authors,
        max_workers=1,
    )

    profile = result.author_summary.iloc[0]
    assert profile["first_date"] == pd.Timestamp("1990-01-01")
    assert profile["last_date"] == pd.Timestamp("2025-01-01")
    assert profile["first_inst_set"] == [40, 50]
    assert profile["last_inst_set"] == [30]
    assert not profile["is_inbreeding_proxy"]
    assert profile["academic_age_years"] == 20
    assert profile["first_publication_year"] == 2000
    assert profile["publication_history_years"] == 35
    assert profile["n_unique"] == 2
    assert profile["mean_coauthors_per_publication"] == 1.5
    assert profile["median_coauthors_per_publication"] == 1.5
    assert profile["n_coaffiliation_publications"] == 1
    assert profile["coaffiliation_publication_share"] == 0.5
    assert {40, 50}.issubset(set(result.author_affiliations["affiliation_id"]))
    assert 1700 not in profile["article_general_asjc_subject_areas"]
    assert 2600 not in profile["article_general_asjc_subject_areas"]
    assert set(result.author_articles["eid"]) == {
        "research-coaffiliated",
        "research-single",
        "affiliation-coaffiliated",
        "affiliation-single",
    }
    assert result.author_articles["selected_author_ids"].iloc[0] == "[1001]"
    assert set(result.author_articles["subtype"]) == {" AR ", "cp", "le", "no"}
