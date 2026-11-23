# Copyright © 2026 TU Wien

from __future__ import annotations

import pandas as pd
import pytest

from acib.constants import EID, RESEARCHER_ID, UNIVERSITY_NAME
from acib.name_matching.matching import (
    compound_name_merge,
    find_fuzzy_matches,
    match_researchers,
    names_match,
    normalize_name,
    simple_name_merge,
)


def test_simple_name_merge_preserves_strategy_priorities(
    researcher_names: pd.DataFrame, author_names: pd.DataFrame
) -> None:
    matches = simple_name_merge(researcher_names, author_names)

    expected = {1: ("P1", 1), 2: ("P2", 2), 3: ("P3", 3), 4: ("P4", 4)}
    for researcher_id, (eid, priority) in expected.items():
        accepted = matches.loc[matches[RESEARCHER_ID].eq(researcher_id) & matches[EID].eq(eid)]
        assert len(accepted) == 1
        assert accepted.iloc[0]["priority"] == priority


@pytest.mark.parametrize(
    ("name", "expected_tokens"),
    [
        ("  Dr. Avelin-Torven Qorven  ", ["avelin", "torven", "qorven"]),
        ("Prof. van der Velthas", ["velthas"]),
        ("", []),
        ("Dr. Ing.", []),
    ],
)
def test_normalize_name_filters_short_tokens_and_stopwords(
    name: str, expected_tokens: list[str]
) -> None:
    assert normalize_name(name) == expected_tokens


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("smith anna", "anna smith", True),
        ("smith anna", "smith anita", False),
        ("smith", "smith", False),
        ("", "smith anna", False),
    ],
)
def test_names_match_applies_token_guards(left: str, right: str, expected: bool) -> None:
    matched, _ = names_match(left, right)
    assert matched is expected


def test_find_fuzzy_matches_keeps_duplicate_author_rows() -> None:
    authors = pd.DataFrame({"name": ["John Doe", "John Doe", "Jane Doe"]})

    assert find_fuzzy_matches("Doe John", authors, "name") == ["John Doe", "John Doe"]


def test_compound_name_merge_returns_no_rows_when_researchers_are_empty() -> None:
    researchers = pd.DataFrame(columns=[RESEARCHER_ID, "researcher_name"])
    authors = pd.DataFrame({"author_id": [10], EID: ["P1"], "author_name": ["smith, anna"]})

    assert compound_name_merge(researchers, authors).empty


def test_compound_name_merge_returns_no_rows_when_authors_are_empty() -> None:
    researchers = pd.DataFrame({RESEARCHER_ID: [1], "researcher_name": ["smith, anna"]})
    authors = pd.DataFrame(columns=["author_id", EID, "author_name"])

    assert compound_name_merge(researchers, authors).empty


def test_compound_name_merge_returns_no_rows_when_both_frames_are_empty() -> None:
    researchers = pd.DataFrame(columns=[RESEARCHER_ID, "researcher_name"])
    authors = pd.DataFrame(columns=["author_id", EID, "author_name"])

    assert compound_name_merge(researchers, authors).empty


def test_organization_filter_restricts_authors_to_mapped_affiliations() -> None:
    researchers = pd.DataFrame(
        {
            RESEARCHER_ID: [1, 2],
            "person_name": ["Anna", "Nobody"],
            "person_surname": ["Smith", "Matches"],
            UNIVERSITY_NAME: ["TU Wien", "TU Wien"],
        }
    )
    authors = pd.DataFrame(
        {
            "author_id": [10, 20],
            EID: ["correct", "wrong"],
            "author_name": ["smith, anna", "smith, anna"],
            "affiliation_id": [60018163, 60025988],
        }
    )

    filtered = match_researchers(
        researchers,
        authors,
        org_mapping={"TU Wien": [60018163]},
        enable_organisation_filter=True,
    )
    unfiltered = match_researchers(
        researchers,
        authors,
        org_mapping={"TU Wien": [60018163]},
        enable_organisation_filter=False,
    )

    assert filtered.matched[EID].tolist() == ["correct"]
    assert set(unfiltered.matched[EID]) == {"correct", "wrong"}


def test_researcher_projection_does_not_require_university_when_filter_disabled() -> None:
    researchers = pd.DataFrame(
        {
            RESEARCHER_ID: [1],
            "person_name": ["Anna"],
            "person_surname": ["Smith"],
        }
    )
    authors = pd.DataFrame({"author_id": [10], EID: ["P1"], "author_name": ["smith, anna"]})

    result = match_researchers(
        researchers,
        authors,
        enable_organisation_filter=False,
    )

    assert result.matched[RESEARCHER_ID].tolist() == [1]


def test_match_researchers_prefers_structured_compound_surname() -> None:
    researchers = pd.DataFrame(
        {
            RESEARCHER_ID: [1241],
            "person_name": ["Avelin"],
            "person_surname": ["Qorven Velthas"],
            "person_fullname": ["Avelin Qorven Velthas"],
        }
    )
    authors = pd.DataFrame(
        {
            "author_id": [880012],
            EID: ["compound-surname"],
            "author_name": ["qorven velthas, avelin"],
            "given_name": ["Avelin"],
            "surname": ["Qorven-Velthas"],
        }
    )

    result = match_researchers(researchers, authors, enable_organisation_filter=False)

    assert result.matched[[RESEARCHER_ID, "author_id", "priority"]].to_dict("records") == [
        {RESEARCHER_ID: 1241, "author_id": 880012, "priority": 3}
    ]
    assert result.matched.iloc[0]["researcher_name"] == "velthas, avelin qorven"


def test_match_researchers_falls_back_to_display_name_when_components_are_incomplete() -> None:
    researchers = pd.DataFrame(
        {
            RESEARCHER_ID: [1],
            "person_name": [""],
            "person_surname": ["Smith"],
            "person_fullname": ["Anna Smith"],
        }
    )
    authors = pd.DataFrame(
        {
            "author_id": [10],
            EID: ["P1"],
            "author_name": ["smith, anna"],
            "given_name": ["Anna"],
            "surname": ["Smith"],
        }
    )

    result = match_researchers(researchers, authors, enable_organisation_filter=False)

    assert result.matched[RESEARCHER_ID].tolist() == [1]
    assert result.matched.iloc[0]["researcher_name"] == "smith, anna"


def test_match_researchers_uses_candidate_name_fallback_and_normalizes_spacing() -> None:
    researchers = pd.DataFrame(
        {
            RESEARCHER_ID: [1],
            "person_name": ["Anna"],
            "person_surname": ["Smith"],
        }
    )
    authors = pd.DataFrame(
        {
            "author_id": [10],
            EID: ["P1"],
            "author_name": [""],
            "name": ["Smith, Anna"],
            "given_name": [""],
            "surname": [""],
        }
    )

    result = match_researchers(researchers, authors, enable_organisation_filter=False)

    assert result.matched["author_id"].tolist() == [10]
    assert result.matched.iloc[0]["researcher_name"] == "smith, anna"
    assert result.matched.iloc[0]["author_name"] == "smith, anna"


def test_match_researchers_recovers_full_candidate_given_name_from_display_name() -> None:
    researchers = pd.DataFrame(
        {
            RESEARCHER_ID: [1],
            "person_name": ["Avelin Torven"],
            "person_surname": ["Qorven"],
        }
    )
    authors = pd.DataFrame(
        {
            "author_id": [10],
            EID: ["P1"],
            "author_name": ["Qorven, Avelin Torven"],
            "given_name": ["A. T."],
            "surname": ["Qorven"],
        }
    )

    result = match_researchers(researchers, authors, enable_organisation_filter=False)

    assert result.matched["author_id"].tolist() == [10]
    assert result.matched.iloc[0]["author_name"] == "qorven, avelin torven"


def test_match_researchers_rejects_surname_only_candidate() -> None:
    researchers = pd.DataFrame(
        {
            RESEARCHER_ID: [1],
            "person_name": ["Anna"],
            "person_surname": ["Smith"],
        }
    )
    authors = pd.DataFrame(
        {
            "author_id": [10],
            EID: ["P1"],
            "author_name": [""],
            "name": ["Smith"],
            "given_name": [""],
            "surname": ["Smith"],
        }
    )

    result = match_researchers(researchers, authors, enable_organisation_filter=False)

    assert result.matched.empty
    assert result.unmatched[RESEARCHER_ID].tolist() == [1]


def test_organization_filter_handles_all_researchers_matched() -> None:
    researchers = pd.DataFrame(
        {
            RESEARCHER_ID: [1],
            "person_name": ["Anna"],
            "person_surname": ["Smith"],
            UNIVERSITY_NAME: ["TU Wien"],
        }
    )
    authors = pd.DataFrame(
        {
            "author_id": [10],
            EID: ["P1"],
            "author_name": ["smith, anna"],
            "affiliation_id": [60018163],
        }
    )

    result = match_researchers(
        researchers,
        authors,
        org_mapping={"TU Wien": [60018163]},
        enable_organisation_filter=True,
    )

    assert result.matched[RESEARCHER_ID].tolist() == [1]
    assert result.unmatched.empty


def test_organization_with_authors_but_no_researchers_creates_no_orphan_matches() -> None:
    researchers = pd.DataFrame(
        {
            RESEARCHER_ID: [1],
            "person_name": ["Anna"],
            "person_surname": ["Smith"],
            UNIVERSITY_NAME: ["TU Wien"],
        }
    )
    authors = pd.DataFrame(
        {
            "author_id": [10],
            EID: ["P1"],
            "author_name": ["other, person"],
            "affiliation_id": [60023270],
        }
    )

    result = match_researchers(
        researchers,
        authors,
        org_mapping={"FH Johanneum": [60023270]},
        enable_organisation_filter=True,
    )

    assert result.matched.empty
    assert result.unmatched.empty
