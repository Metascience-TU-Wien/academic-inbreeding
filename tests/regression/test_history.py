# Copyright © 2026 TU Wien

"""Verify historical Scopus IDs in the Regression input builders."""

import pandas as pd
import pytest
from structlog.testing import capture_logs

from acib.regression.constants import AUTHORSHIP_POSITIONS
from acib.regression.input import (
    build_professor_article_input,
    build_regression_inputs,
    merge_professor_article_data,
    prepare_author_articles,
)


def _proxy() -> pd.DataFrame:
    """Return synthetic researcher profiles with a chain and a coauthor alias."""
    return pd.DataFrame(
        {
            "sc_id": [1, 2],
            "author_ids": [-701, 4202],
            "selected_disambiguated_cluster_id": [4103, 4202],
            "selected_author_ids": ["[4103, 4104]", "[4202]"],
            "selected_history": ["{4102: [4101], 4103: [4102]}", "{4202:[4201]}"],
            "person_title": ["Univ.-Prof. Dr.", "Univ.-Prof. Dr."],
            "is_inbreeding_proxy": [True, False],
            "n_unique": [4, 3],
            "academic_age_years": [20, 15],
            "first_date": ["2015-01-01", "2018-01-01"],
            "median_coauthors_per_publication": [1.5, 1.0],
        }
    )


def _articles() -> pd.DataFrame:
    """Return raw fictional publications with distinct dates, fields, and slots."""
    return pd.DataFrame(
        [
            ("fictional-old", "4101;4201", "51;52", "2001-01-01", "ar", 1900, 0.2),
            ("fictional-shared", "4103;4101;4202", "53;51;52", "2005-01-01", "cp", 1900, 0.4),
            ("fictional-shared", "4102;4202", "51;52", "2005-01-01", "cp", 1900, 0.4),
            ("fictional-third", "4104;4202", "53;52", "2010-01-01", "ar", 1600, 0.0),
            ("fictional-solo", "4103", "53", "2012-01-01", "ar", 1600, 0.2),
            ("fictional-editorial", "4101", "51", "1999-01-01", "ed", 1700, 0.1),
        ],
        columns=[
            "eid",
            "author_ids",
            "author_afids",
            "cover_date",
            "subtype",
            "subject_code",
            "ptop10_frac",
        ],
    ).assign(subject_areas=lambda data: data["subject_code"].map(lambda code: [{"code": code}]))


def test_history_reaches_career_year_and_coauthors_without_double_counting() -> None:
    """Retain all unique EIDs and collapse both the focal ID and coauthor aliases."""
    articles, authors = _articles(), _proxy()
    original_articles, original_authors = articles.copy(deep=True), authors.copy(deep=True)

    result = build_regression_inputs(author_articles=articles, authors=authors, min_publications=0)

    pairs = result.professor_articles
    assert not pairs.duplicated(["sc_id", "eid"]).any()
    assert pairs.groupby("sc_id")["eid"].agg(set).to_dict() == {
        1: {
            "fictional-old",
            "fictional-shared",
            "fictional-third",
            "fictional-solo",
            "fictional-editorial",
        },
        2: {"fictional-old", "fictional-shared", "fictional-third"},
    }
    assert pairs.loc[pairs["eid"].eq("fictional-old"), "author_ids"].tolist() == ["4103", "4202"]
    assert pairs.set_index(["sc_id", "eid"])[AUTHORSHIP_POSITIONS].to_dict() == {
        (1, "fictional-old"): ["first"],
        (2, "fictional-old"): ["last"],
        (1, "fictional-shared"): ["first", "middle"],
        (2, "fictional-shared"): ["last"],
        (1, "fictional-third"): ["first"],
        (2, "fictional-third"): ["last"],
        (1, "fictional-solo"): ["single"],
        (1, "fictional-editorial"): ["single"],
    }
    assert AUTHORSHIP_POSITIONS not in result.regression_input
    focal = result.regression_input.set_index("sc_id").loc[1]
    assert focal["first_year"] == 2001
    assert focal["n_public_impact"] == 5
    assert focal["P_top10"] == pytest.approx(0.9)
    assert focal["n_coauthors_50"] == 1
    assert focal["coauthors_50_reachable"] == 1
    assert focal["median_coauthors_per_publication"] == 1.5
    assert focal["earth_share"] == 0.5
    assert focal["chem_share"] == 0.5
    pd.testing.assert_frame_equal(articles, original_articles)
    pd.testing.assert_frame_equal(authors, original_authors)


@pytest.mark.parametrize("with_unmatched", [False, True])
def test_publication_join_preserves_order_first_duplicate_and_dtypes(with_unmatched: bool) -> None:
    """Keep distinct researchers on a shared paper and honor legacy left-join dtypes."""
    authors = pd.DataFrame(
        {
            "author_ids": ["11", "11", "22"],
            "sc_id": [2, 1, 3],
            "is_inbreeding_proxy": [True, False, True],
        }
    )
    rows = [
        ("paper-z", "11", "first-record"),
        ("paper-a", "22;11", "shared-record"),
        ("paper-z", "11", "duplicate-record"),
    ]
    if with_unmatched:
        rows.insert(1, ("unmatched-one", "33", "unmatched"))
        rows.append(("unmatched-two", "44", "unmatched"))
    articles = prepare_author_articles(
        author_articles=pd.DataFrame(rows, columns=["eid", "author_ids", "doi"])
    )
    result = merge_professor_article_data(author_articles=articles, authors=authors)

    expected = pd.DataFrame(
        {
            "eid": ["paper-z", "paper-z", "paper-a", "paper-a", "paper-a"],
            "sc_id": pd.Series([2, 1, 3, 2, 1], dtype="float64" if with_unmatched else "int64"),
            "is_inbred": pd.Series(
                [True, False, True, True, False], dtype="object" if with_unmatched else "bool"
            ),
            "doi": ["first-record", "first-record", *["shared-record"] * 3],
            AUTHORSHIP_POSITIONS: [["single"], ["single"], ["first"], ["last"], ["last"]],
        }
    )
    pd.testing.assert_frame_equal(result.loc[:, expected.columns], expected, check_exact=True)


def test_publication_join_with_no_matching_slots_keeps_empty_schema() -> None:
    """Keep the original column contract even when all candidate IDs are absent."""
    authors = pd.DataFrame({"author_ids": ["11"], "sc_id": [1], "is_inbreeding_proxy": [True]})
    articles = prepare_author_articles(
        author_articles=pd.DataFrame({"eid": ["paper-a", "paper-b"], "author_ids": ["22", "33"]})
    )
    result = merge_professor_article_data(author_articles=articles, authors=authors)

    assert result.empty
    assert {"sc_id", "eid", "is_inbred", AUTHORSHIP_POSITIONS}.issubset(result.columns)
    assert result["sc_id"].dtype == "float64"


@pytest.mark.parametrize(
    ("author_ids", "expected"),
    [
        ("4101;", ["first"]),
        (";4101;", ["middle"]),
        (";4101", ["last"]),
        (["4104", None, "4101"], ["first", "last"]),
        ({"4101", "4104"}, []),
    ],
)
def test_position_evidence_does_not_change_legacy_article_matching(
    author_ids: str | list[str | None] | set[str], expected: list[str]
) -> None:
    """Preserve empty ordered slots and abstain for unordered inputs."""
    articles = _articles().iloc[[0]].assign(author_ids=[author_ids])
    result = build_professor_article_input(
        author_articles=articles, authors=_proxy().iloc[[0]], min_publications=0
    )

    assert result["eid"].tolist() == ["fictional-old"]
    assert result[AUTHORSHIP_POSITIONS].tolist() == [expected]


def test_remap_keeps_authorship_slot_order_and_the_original_affiliation_field() -> None:
    """Resolve IDs before exploding so that alias duplicates do not shift slots."""
    raw = _articles().iloc[[1]]
    prepared = prepare_author_articles(
        author_articles=raw, author_aliases={"4101": "4103", "4202": "4203"}
    )

    assert prepared["author_ids"].tolist() == ["4103", "4103", "4203"]
    assert prepared["author_afids"].tolist() == ["53;51;52"] * 3
    assert raw["author_ids"].tolist() == ["4103;4101;4202"]


def test_author_does_not_become_their_own_coauthor_through_history() -> None:
    """A bibliography with only source ID duplicates remains entirely solo."""
    articles = _articles().iloc[[1, 2, 4]].assign(author_ids=["4103;4101", "4102", "4101"])
    authors = _proxy().iloc[[0]]

    result = build_regression_inputs(author_articles=articles, authors=authors, min_publications=0)

    assert len(result.professor_articles) == 2
    assert result.regression_input.loc[0, "n_coauthors_50"] == 0
    assert result.regression_input.loc[0, "coauthors_50_reachable"] == 0


def test_blocked_history_cannot_become_unambiguous_after_sample_filtering() -> None:
    """Resolve against all proxy rows, not just those with professor titles."""
    authors = _proxy()
    authors["selected_history"] = [
        "{4103: [4101, 4301], 4310: [4311], 4311: [4310], 4399: [4320]}",
        "{4202: [4101]}",
    ]
    authors.loc[1, "person_title"] = "Researcher"
    articles = (
        _articles()
        .iloc[[0, 0, 0, 0, 0]]
        .assign(
            eid=[
                "fictional-conflict",
                "fictional-ok",
                "fictional-cycle",
                "fictional-missing",
                "fictional-direct",
            ],
            author_ids=["4101", "4301", "4310", "4320", "4103"],
        )
    )
    with capture_logs() as logs:
        result = build_professor_article_input(
            author_articles=articles, authors=authors, min_publications=0
        )

    assert result["eid"].tolist() == ["fictional-ok", "fictional-direct"]
    assert result["author_ids"].tolist() == ["4103", "4103"]
    reasons = {
        item["historical_author_id"]: item["reason"]
        for item in logs
        if item["log_level"] == "warning"
    }
    assert reasons.keys() == {"4101", "4310", "4311", "4320"}
    assert "conflicting targets" in reasons["4101"]
    assert "cycle" in reasons["4310"] and "cycle" in reasons["4311"]
    assert "missing active target" in reasons["4320"]


def test_empty_or_absent_selected_history_keeps_direct_joins() -> None:
    """Do not read raw candidate or legacy history from a proxy extra column."""
    authors = (
        _proxy()
        .drop(columns=["selected_history"])
        .assign(historical_identifier=["[4101]", "[4201]"])
    )
    articles = _articles()
    without_history, empty_history = [
        build_regression_inputs(author_articles=articles, authors=profiles, min_publications=0)
        for profiles in [authors, authors.assign(selected_history=["{}", None])]
    ]

    assert "fictional-old" not in without_history.professor_articles["eid"].tolist()
    pd.testing.assert_frame_equal(without_history.regression_input, empty_history.regression_input)
    pd.testing.assert_frame_equal(
        without_history.professor_articles, empty_history.professor_articles
    )
