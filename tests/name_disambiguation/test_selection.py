# Copyright © 2026 TU Wien

import json

import pandas as pd
import pytest

from acib.name_disambiguation.affiliations.current import CurrentAffiliations
from acib.name_disambiguation.parsing import author_from_row, parse_subject_areas
from acib.name_disambiguation.scoring.context import (
    ScoringContext,
    build_scoring_context,
)
from acib.name_disambiguation.scoring.pairs import score_pair
from acib.name_disambiguation.service import (
    build_final_selection_scores,
    select_final_author,
)
from acib.name_disambiguation.workflow import prepare_scoring_author_frame


def selection_inputs(
    records: list[dict[str, object]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build candidate and singleton-cluster tables for selection rules.

    :param records: Candidate profile dictionaries.
    :return: Prepared input frames for the selection service.
    """
    authors = pd.DataFrame(records)
    if "subject_areas_parsed" not in authors:
        authors["subject_areas_parsed"] = [[] for _ in range(len(authors))]
    clusters = pd.DataFrame(
        [
            {
                "cluster_id": index,
                "author_id": str(row["author_id"]),
                "cluster_size": 1,
                "disambiguated_cluster_id": str(row["author_id"]),
            }
            for index, row in enumerate(records, start=1)
        ]
    )
    return authors, clusters


def candidate(
    author_id: str,
    *,
    name: str = "example, eva",
    given: str = "eva",
    codes: str = "",
    subjects: str = "[]",
    **extra: object,
) -> dict[str, object]:
    """Build one concise researcher-author input record.

    :param author_id: Synthetic Scopus author ID.
    :param name: Researcher full name.
    :param given: Candidate author given name.
    :param codes: Inferred ASJC codes.
    :param subjects: Serialized candidate subject areas.
    :param extra: Additional evidence columns.
    :return: Input record consumed by selection tests.
    """
    return {
        "author_id": author_id,
        "researcher_name": name,
        "canonical_given_name": given,
        "inferred_asjc_codes": codes,
        "subject_areas_parsed": parse_subject_areas(subjects),
        **extra,
    }


def publication_context(records: list[tuple[str, str, tuple[int, ...]]]) -> ScoringContext:
    """Build the scoring context from synthetic EID, owner, and ASJC tuples.

    :param records: EID, semicolon-separated author IDs, and subject codes per row.
    :return: Shared publication evidence for selection tests.
    """
    return build_scoring_context(
        pd.DataFrame(
            [
                {
                    "eid": eid,
                    "author_ids": author_ids,
                    "subject_areas": [{"code": code} for code in codes],
                }
                for eid, author_ids, codes in records
            ]
        )
    )


@pytest.mark.parametrize(
    ("staff_code", "publication_code", "given", "slot", "parent", "expected"),
    [
        (1105, 2303, "eva", "60011394;", "[60011394]", ["11"]),
        (2303, 1105, "eva", "60011394;", "[60011394]", ["11"]),
        (1105, 2303, "eva", ";60011394", "[60011394]", []),
        (1105, 2303, "mia eva", "60011394;", "[60011394]", []),
        (1105, 2303, "e.", "60011394;", "[60011394]", []),
        (1105, 2303, "eva", "60011394;", "[]", []),
        (1105, 2300, "eva", "60011394;", "[60011394]", []),
    ],
)
def test_specific_fallback_requires_evidence_on_own_slot(
    staff_code: int,
    publication_code: int,
    given: str,
    slot: str,
    parent: str,
    expected: list[str],
) -> None:
    """Use actual specific codes and require the target on the focal author's slot."""
    authors, clusters = selection_inputs(
        [
            candidate(
                "11",
                given=given,
                given_name=given,
                codes=f"[{staff_code}]",
                university_name="MEDUNI Wien",
                affiliation_ids_current="[999991]",
                affiliation_ids_current_parent=parent,
            )
        ]
    )
    context = build_scoring_context(
        pd.DataFrame(
            [
                {
                    "eid": "fictional-paper",
                    "author_ids": "11;22",
                    "author_afids": slot,
                    "subject_areas": [{"code": publication_code}],
                }
            ]
        )
    )
    result, scores = select_final_author(authors, clusters, "fictional-staff", context=context)

    assert result.selected_author_ids == expected
    assert scores.iloc[0]["asjc_fallback_evidence_passed"] == bool(expected)
    if expected:
        assert result.status == "assigned_by_specific_asjc_compatibility"
        assert scores.iloc[0]["asjc_compatibility_pairs"] == [(staff_code, publication_code)]


@pytest.mark.parametrize(
    ("source", "legacy", "slot", "expected"),
    [
        (None, "[60011394]", "60011394;", ["11"]),
        ({}, "[60011394]", "60011394;", []),
        (
            {"11": CurrentAffiliations(frozenset({"951"}), frozenset({"60011394"}))},
            "[]",
            "60011394;",
            ["11"],
        ),
        (
            {"11": CurrentAffiliations(frozenset({"951"}), frozenset({"60011394"}))},
            "[]",
            ";60011394",
            [],
        ),
    ],
)
def test_specific_fallback_uses_source_current_evidence_and_separate_own_publication(
    source: dict[str, CurrentAffiliations] | None, legacy: str, slot: str, expected: list[str]
) -> None:
    """Do not treat legacy links or a coauthor's publication address as current evidence."""
    authors, clusters = selection_inputs(
        [
            candidate(
                "11",
                given_name="eva",
                codes="1105",
                university_name="MEDUNI Wien",
                affiliation_ids_current_parent=legacy,
            )
        ]
    )
    context = build_scoring_context(
        pd.DataFrame(
            [
                {
                    "eid": "fictional-paper",
                    "author_ids": "11;22",
                    "author_afids": slot,
                    "subject_areas": [{"code": 2303}],
                }
            ]
        ),
        current_affiliations=source,
    )

    result, scores = select_final_author(authors, clusters, "fictional-staff", context)

    assert result.selected_author_ids == expected
    assert scores.iloc[0]["asjc_fallback_evidence_passed"] == bool(expected)


@pytest.mark.parametrize(
    ("source", "expected", "counts"),
    [
        (None, ["22"], [0, 1]),
        ({}, ["11"], [0, 0]),
        (
            {
                "11": CurrentAffiliations(frozenset({"951"}), frozenset({"60011394"})),
                "22": CurrentAffiliations(frozenset({"60011394"}), frozenset({"60011394"})),
            },
            ["11"],
            [1, 1],
        ),
    ],
)
def test_picker_ranks_source_direct_and_parent_matches_equally(
    source: dict[str, CurrentAffiliations] | None, expected: list[str], counts: list[int]
) -> None:
    """Prefer publication evidence when current target affiliation is tied."""
    authors, clusters = selection_inputs(
        [
            candidate("11", codes="2705", university_name="MEDUNI Wien"),
            candidate("22", codes="2705", affiliation_ids_current="[60011394]"),
        ]
    )
    context = publication_context(
        [
            ("fictional-11a", "11", (2705,)),
            ("fictional-11b", "11", (2705,)),
            ("fictional-22", "22", (2705,)),
        ]
    )
    context.current_affiliations = source

    result, scores = select_final_author(authors, clusters, "fictional-staff", context)

    assert scores["current_affiliation_overlap_count"].tolist() == counts
    assert result.selected_author_ids == expected
    assert result.status == (
        "assigned_by_current_affiliation" if source is None else "assigned_by_article_asjc"
    )


def test_picker_deduplicates_current_parent_hit_without_staff_asjc() -> None:
    """Treat a parent as current target evidence without counting the same ID twice."""
    authors, clusters = selection_inputs(
        [
            candidate(
                "11",
                university_name="MEDUNI Wien",
                affiliation_ids_current="[60011394, 999991]",
                affiliation_ids_current_parent="[60011394]",
            ),
            candidate(
                "22",
                university_name="MEDUNI Wien",
                affiliation_ids_current_parent="[999992]",
            ),
        ]
    )
    result, scores = select_final_author(
        authors, clusters, "fictional-staff", require_staff_asjc=False
    )

    assert result.selected_author_ids == ["11"]
    assert scores["current_affiliation_overlap_count"].tolist() == [1, 0]
    authors.loc[0, "affiliation_ids_current"] = "[999991]"
    result, _ = select_final_author(authors, clusters, "fictional-staff", require_staff_asjc=False)
    assert result.selected_author_ids == ["11"]
    strict, scores = select_final_author(authors, clusters, "fictional-staff")
    assert strict.status == "manual_selection_required"
    assert strict.selected_author_ids == []
    assert scores["current_affiliation_overlap_count"].tolist() == [1, 0]
    assert scores["selection_plausibility"].tolist() == ["staff_asjc_required"] * 2


@pytest.mark.parametrize(
    ("second_code", "same_cluster", "years", "expected"),
    [
        (1105, False, 70, ["22"]),
        (2303, False, 70, []),
        (2303, True, 70, ["11", "22"]),
        (2303, True, 71, []),
    ],
)
def test_specific_fallback_keeps_regular_priority_uniqueness_and_span(
    second_code: int, same_cluster: bool, years: int, expected: list[str]
) -> None:
    """Keep regular precedence and reject ambiguous or overly long fallback choices."""
    authors, clusters = selection_inputs(
        [
            candidate(
                author,
                given_name="eva",
                codes="[1105]",
                university_name="MEDUNI Wien",
                affiliation_ids_current="[60011394]",
            )
            for author in ("11", "22")
        ]
    )
    if same_cluster:
        clusters["cluster_id"] = 1
        clusters["cluster_size"] = 2
        clusters["disambiguated_cluster_id"] = "11"
    clusters["publication_start"] = 1950
    clusters["publication_end"] = 1950 + years
    context = build_scoring_context(
        pd.DataFrame(
            [
                {
                    "eid": f"fictional-paper-{author}",
                    "author_ids": author,
                    "author_afids": "60011394",
                    "subject_areas": [{"code": code}],
                }
                for author, code in (("11", 2303), ("22", second_code))
            ]
        )
    )

    result, _ = select_final_author(authors, clusters, "fictional-staff", context=context)

    assert result.selected_author_ids == expected


def test_political_science_organization_supplies_specific_codes_for_selection() -> None:
    """Derive the parent and distinguish specific evidence within Social Sciences."""
    authors, clusters = selection_inputs(
        [
            candidate(
                "11",
                organization='[{"type":"unordered","value":["Institut für Staatswissenschaft"]}]',
                subjects='[{"code":3312},{"code":3320}]',
            ),
            candidate(
                "22",
                organization='[{"type":"unordered","value":["Institut für Staatswissenschaft"]}]',
                subjects='[{"code":3316}]',
            ),
        ]
    )
    original = authors.copy(deep=True)

    prepared = prepare_scoring_author_frame(authors)
    selection, scores = select_final_author(prepared, clusters, sc_id="1")

    assert selection.inferred_asjc_codes == [3312, 3320]
    assert scores["profile_parent_subject_overlap_codes"].tolist() == [[3300], [3300]]
    assert scores["exact_specific_overlap_codes"].tolist() == [[3312, 3320], []]
    assert selection.status == "assigned_by_profile_asjc"
    assert selection.selected_author_ids == ["11"]
    pd.testing.assert_frame_equal(authors, original)


@pytest.mark.parametrize(
    ("left_codes", "right_codes", "right_affiliation", "expected", "status"),
    [
        ([1314], [2737, 2737, 2737], "[60011394]", ["22"], "assigned_by_article_asjc"),
        ([1314] * 3, [2737] * 3 + [None], "[60011394]", [], "manual_selection_required"),
        ([1400], [2737], "[]", ["22"], "assigned_single_cluster"),
        ([2718], [2737] * 3, "[]", ["11"], "assigned_by_current_affiliation"),
        ([1300], [2700], "[60011394]", [], "manual_selection_required"),
    ],
)
def test_physiology_selection_uses_plausibility_affiliation_and_publication_counts(
    left_codes: list[int | None],
    right_codes: list[int | None],
    right_affiliation: str,
    expected: list[str],
    status: str,
) -> None:
    """Distinguish exact matches, broad-only matches, and unrelated publications."""
    organization = '[{"type":"unordered","value":["Institut für Physiologie"]}]'
    authors, clusters = selection_inputs(
        [
            candidate(
                "11",
                organization=organization,
                university_name="MEDUNI Wien",
                affiliation_ids_current="[60011394]",
            ),
            candidate(
                "22",
                organization=organization,
                university_name="MEDUNI Wien",
                affiliation_ids_current=right_affiliation,
            ),
        ]
    )
    articles = pd.DataFrame(
        [
            {
                "eid": f"fictional-{author_id}-{i}",
                "author_ids": author_id,
                "subject_areas": [] if code is None else [{"code": code}],
            }
            for author_id, codes in [("11", [*left_codes, None]), ("22", right_codes)]
            for i, code in enumerate(codes)
        ]
    )
    prepared = prepare_scoring_author_frame(authors)
    result, _ = select_final_author(
        prepared, clusters, "fictional-staff", context=build_scoring_context(articles)
    )

    assert result.inferred_asjc_codes == [1314, 2737]
    assert result.selected_author_ids == expected
    assert result.status == status


@pytest.mark.parametrize(
    ("affiliation", "left_given", "right_given", "expected_status", "overlap_counts"),
    [
        ("[]", "", "eva", "assigned_by_current_affiliation", [1, 0, 0]),
        (
            "[101928095,114521147]",
            "eva",
            "",
            "assigned_by_researcher_given_name",
            [1, 2, 0],
        ),
    ],
)
def test_affiliation_precedes_other_evidence_and_treats_any_match_equally(
    affiliation: str,
    left_given: str,
    right_given: str,
    expected_status: str,
    overlap_counts: list[int],
) -> None:
    """Use affiliation presence before name and article counts, regardless of ID count."""
    authors, clusters = selection_inputs(
        [
            candidate(
                "11",
                given=left_given,
                codes="1314",
                university_name="FH Oberösterreich",
                affiliation_ids_current="[101928095]",
                subjects='[{"code":1300}]',
            ),
            candidate("22", given=right_given, codes="1314", affiliation_ids_current=affiliation),
            candidate("33", codes="1314", subjects='[{"code":1314}]'),
        ]
    )
    context = publication_context(
        [
            ("fictional-22", "22", (1314,)),
            ("fictional-33a", "33", (1314,)),
            ("fictional-33b", "33", (1314,)),
        ]
    )

    result, scores = select_final_author(authors, clusters, "fictional-staff", context)

    assert result.selected_author_ids == ["11"]
    assert result.status == expected_status
    assert result.possible_clusters == [["11"], ["22"], ["33"]]
    assert scores["current_affiliation_overlap_count"].tolist() == overlap_counts


def test_exact_publication_count_beats_broad_count_profile_and_share() -> None:
    """Pick two distinct exact hits over one despite weaker other measures."""
    authors, clusters = selection_inputs(
        [
            candidate(
                author_id,
                codes="1314",
                subjects='[{"code":1314}]' if author_id == "11" else "[]",
            )
            for author_id in ("11", "22")
        ]
    )
    portfolios = {"11": [1314, 1312, 1300], "22": [1314, 1314, 1401, 1401, 1401, 1401, 1401]}
    context = publication_context(
        [
            (f"fictional-{author_id}-{index}", author_id, (code,))
            for author_id, codes in portfolios.items()
            for index, code in enumerate(codes)
        ]
    )

    result, scores = select_final_author(authors, clusters, "fictional-staff", context)

    assert result.selected_author_ids == ["22"]
    assert result.status == "assigned_by_article_asjc"
    assert "exact specific" in result.reason
    assert scores["specific_publication_match_count"].tolist() == [1, 2]
    assert scores["broad_publication_match_count"].tolist() == [3, 2]


def test_publication_matches_count_distinct_eids_per_cluster() -> None:
    """Deduplicate shared EIDs and multiple matches while retaining codes from duplicate rows."""
    authors, clusters = selection_inputs(
        [candidate(author_id, codes="1314,2737") for author_id in ("11", "12", "22")]
    )
    cluster_members = clusters["author_id"].isin(["11", "12"])
    clusters.loc[cluster_members, "cluster_id"] = 1
    clusters.loc[cluster_members, "cluster_size"] = 2
    clusters.loc[cluster_members, "disambiguated_cluster_id"] = "11"
    context = publication_context(
        [
            ("fictional-shared", "11;12;22", (1314, 2737)),
            ("fictional-shared", "11", (1314,)),
            ("fictional-second", "12", (1312,)),
            ("fictional-second", "12", (1314,)),
            ("fictional-second", "22", (3203,)),
            ("fictional-broad", "11", (1300, 2718)),
            ("fictional-unrelated", "12", (3203,)),
            ("fictional-unknown", "12", (9999,)),
            ("fictional-unclassified", "12", ()),
            ("", "12", (1314,)),
            ("fictional-22", "22", (2737,)),
        ]
    )

    result, scores = select_final_author(authors, clusters, "fictional-staff", context)

    assert result.selected_author_ids == ["11", "12"]
    assert result.status == "assigned_by_article_asjc"
    assert "parent matches" in result.reason
    assert scores["specific_publication_match_count"].tolist() == [2, 2]
    assert scores["broad_publication_match_count"].tolist() == [3, 2]
    assert scores["article_parent_subject_overlap_codes"].tolist() == [[1300, 2700], [1300, 2700]]


@pytest.mark.parametrize(
    ("extra_broad_code", "right_profile_code", "expected_ids", "expected_status"),
    [
        (2703, 2700, ["22"], "assigned_by_article_asjc"),
        (1700, 2700, ["11"], "assigned_by_profile_asjc"),
        (1700, 2705, [], "manual_selection_required"),
    ],
)
def test_hierarchy_keeps_ties_and_never_reintroduces_eliminated_clusters(
    extra_broad_code: int,
    right_profile_code: int,
    expected_ids: list[str],
    expected_status: str,
) -> None:
    """Keep the top name and exact-count ties for the broad and profile stages."""
    authors, clusters = selection_inputs(
        [
            candidate(
                author_id,
                name="flaxwicker, eva anne",
                given="eva" if author_id == "33" else "eva anne",
                codes="2700,2705",
                university_name="MEDUNI Wien",
                affiliation_ids_current="[]" if author_id == "44" else "[60011394]",
                subjects=f'[{{"code":{profile_code}}}]',
            )
            for author_id, profile_code in [
                ("11", 2705),
                ("22", right_profile_code),
                ("33", 2705),
                ("44", 2705),
                ("55", 2705),
            ]
        ]
    )
    context = publication_context(
        [
            ("fictional-11", "11", (2705,)),
            ("fictional-22", "22", (2705,)),
            ("fictional-extra", "22", (extra_broad_code,)),
            ("fictional-33a", "33", (2705,)),
            ("fictional-33b", "33", (2705,)),
            ("fictional-44a", "44", (2705,)),
            ("fictional-44b", "44", (2705,)),
            ("fictional-55a", "55", (2703,)),
            ("fictional-55b", "55", (2703,)),
            ("fictional-55c", "55", (2703,)),
        ]
    )

    result, scores = select_final_author(authors, clusters, "fictional-staff", context)

    assert result.selected_author_ids == expected_ids
    assert result.status == expected_status
    assert result.possible_clusters == [["11"], ["22"], ["33"], ["44"], ["55"]]
    assert scores["selection_plausibility"].tolist() == ["eligible"] * 5
    assert scores["researcher_given_name_overlap_count"].tolist() == [2, 2, 1, 2, 2]
    assert scores["specific_publication_match_count"].tolist() == [1, 1, 2, 2, 0]
    assert scores["broad_publication_match_count"].tolist() == [
        1,
        2 if extra_broad_code == 2703 else 1,
        2,
        2,
        3,
    ]


@pytest.mark.parametrize(
    ("staff_name", "given", "raw_given"),
    [
        ("", "eva", "Eva"),
        ("flaxwicker, eva", "", ""),
        ("flaxwicker, eva", "eva", "E.V.A."),
    ],
    ids=["missing-staff-name", "missing-candidate-name", "dotted-initials"],
)
def test_zero_full_given_name_overlap_defers_to_publications(
    staff_name: str, given: str, raw_given: str
) -> None:
    """Skip a name stage with missing names or abbreviated given-name evidence."""
    authors, clusters = selection_inputs(
        [
            candidate(
                "11",
                name=staff_name,
                given=given,
                given_name=raw_given,
                codes="2700,2705",
                subjects='[{"code":2705}]',
            ),
            candidate("22", name=staff_name, given="e", codes="2700,2705"),
        ]
    )
    context = publication_context([("fictional-exact", "22", (2705,))])

    result, scores = select_final_author(authors, clusters, "fictional-staff", context)

    assert result.selected_author_ids == ["22"]
    assert result.status == "assigned_by_article_asjc"
    assert scores["researcher_given_name_overlap_count"].tolist() == [0, 0]


def test_parent_only_staff_asjc_supports_broad_publication_selection() -> None:
    """Use explicit parent-only staff evidence without treating a parent as exact."""
    authors, clusters = selection_inputs(
        [candidate(author_id, inferred_asjc_parent_codes="2700") for author_id in ("11", "22")]
    )
    context = publication_context(
        [
            ("fictional-general", "11", (2700,)),
            ("fictional-specific", "22", (2705,)),
            ("fictional-sibling", "22", (2703,)),
        ]
    )

    result, scores = select_final_author(authors, clusters, "fictional-staff", context)

    assert result.selected_author_ids == ["22"]
    assert result.status == "assigned_by_article_asjc"
    assert scores["specific_publication_match_count"].tolist() == [0, 0]
    assert scores["broad_publication_match_count"].tolist() == [1, 2]


@pytest.mark.parametrize(
    ("third_profile", "third_plausibility", "expected_status", "expected_ids", "expected_codes"),
    [
        ("[]", "scopus_asjc_unavailable", "manual_selection_required", [], [[], [1700], []]),
        ('[{"code":2703}]', "eligible", "assigned_single_cluster", ["33"], [2700]),
    ],
)
def test_staff_asjc_requires_broad_match_before_name_or_current_affiliation(
    third_profile: str,
    third_plausibility: str,
    expected_status: str,
    expected_ids: list[str],
    expected_codes: list[int] | list[list[int]],
) -> None:
    """Reject missing and unrelated Scopus ASJC despite strong name and affiliation."""
    authors, clusters = selection_inputs(
        [
            candidate(
                "11",
                codes="2705",
                university_name="MEDUNI Wien",
                affiliation_ids_current="[60011394]",
            ),
            candidate("22", codes="2705", affiliation_ids_current="[60011394]"),
            candidate("33", given="e", codes="2705", subjects=third_profile),
        ]
    )
    context = publication_context([("fictional-unrelated", "22", (1702,))])

    result, scores = select_final_author(authors, clusters, "fictional-staff", context)

    assert result.possible_clusters == [["11"], ["22"], ["33"]]
    assert scores["selection_plausibility"].tolist() == [
        "scopus_asjc_unavailable",
        "no_broad_asjc_overlap",
        third_plausibility,
    ]
    assert scores["current_affiliation_overlap_count"].tolist() == [1, 1, 0]
    assert result.status == expected_status
    assert result.selected_author_ids == expected_ids
    assert result.scopus_asjc_codes == expected_codes


@pytest.mark.parametrize("candidate_ids", [("11",), ("11", "22")], ids=["singleton", "multiple"])
@pytest.mark.parametrize("require_asjc", [True, False])
def test_no_staff_asjc_or_target_affiliation_requires_manual_selection(
    candidate_ids: tuple[str, ...],
    require_asjc: bool,
) -> None:
    """Require staff-side corroboration even when the name strongly favors one candidate."""
    authors, clusters = selection_inputs(
        [
            candidate(
                author_id,
                given="eva" if author_id == "11" else "e",
                university_name="MEDUNI Wien",
                affiliation_ids_current="[60025988]",
                subjects='[{"code":2705}]',
            )
            for author_id in candidate_ids
        ]
    )
    context = publication_context([("fictional-11", "11", (2705,))])

    result, scores = select_final_author(
        authors, clusters, "fictional-staff", context, require_staff_asjc=require_asjc
    )

    assert result.status == "manual_selection_required"
    assert result.selected_author_ids == []
    assert result.possible_clusters == [[author_id] for author_id in candidate_ids]
    expected_reason = (
        "staff ASJC is required" if require_asjc else "no staff ASJC or current target-university"
    )
    assert expected_reason in result.reason
    expected_plausibility = "staff_asjc_required" if require_asjc else "eligible"
    assert scores["selection_plausibility"].tolist() == [expected_plausibility] * len(candidate_ids)


@pytest.mark.parametrize(
    (
        "institute",
        "explicit_codes",
        "publication_codes",
        "inferred_codes",
    ),
    [
        (
            "Institut für Osteuropäische Geschichte",
            "",
            (1208, 1202),
            [1200, 1202],
        ),
        (
            "Institut für Geschichte",
            "",
            (1208, 1202),
            [1200, 1202],
        ),
        (
            "Institut für Archäologien",
            "",
            (1208, 1204),
            [1204, 3302],
        ),
        (
            "Fakultät für Geschichte",
            "",
            (1208, 1202),
            [1200, 1202],
        ),
        (
            "Institut für Osteuropäische Geschichte",
            "1200",
            (1208, 1202),
            [1200, 1202],
        ),
        (
            "Institut für Politikwissenschaft",
            "",
            (3316, 3320),
            [3300, 3320],
        ),
        (
            "Institut für Politikwissenschaft",
            "3300",
            (3316, 3320),
            [3300, 3320],
        ),
        (
            "Universitätsklinik für Kinder- und Jugendheilkunde",
            "",
            (2728, 2735),
            [2700, 2735],
        ),
        (
            "Universitätsklinik für Frauenheilkunde",
            "",
            (2748, 2729),
            [2700, 2729],
        ),
        (
            "Universitätsklinik für Frauenheilkunde",
            "2700",
            (2748, 2729),
            [2700, 2729],
        ),
    ],
)
def test_institute_supplies_specific_evidence_for_selection(
    institute: str,
    explicit_codes: str,
    publication_codes: tuple[int, int],
    inferred_codes: list[int],
) -> None:
    """Use specific organization evidence even when the input contains stale codes."""
    organization = f'[{{"type":"unordered","value":["{institute}"]}}]'
    authors, clusters = selection_inputs(
        [
            candidate(
                author_id,
                codes=explicit_codes,
                organization=organization,
                university_name="University of Vienna",
                affiliation_ids_current="[60025988]",
            )
            for author_id in ("11", "22")
        ]
    )
    articles = pd.DataFrame(
        [
            {
                "eid": f"fictional-{author_id}-{i}",
                "author_ids": author_id,
                "subject_areas": [{"code": code}],
            }
            for author_id, code in zip(("11", "22"), publication_codes, strict=True)
            for i in range(3)
        ]
    )

    selection, scores = select_final_author(
        prepare_scoring_author_frame(authors),
        clusters,
        sc_id="fictional-staff",
        context=build_scoring_context(articles),
    )

    assert scores["current_affiliation_overlap_count"].tolist() == [1, 1]
    assert selection.inferred_asjc_codes == inferred_codes
    assert selection.selected_author_ids == ["22"]
    assert selection.status == "assigned_by_article_asjc"
    assert scores["specific_publication_match_count"].tolist() == [0, 3]


@pytest.mark.parametrize(
    ("organization", "expected"),
    [
        ("Institut für Slawistik", "1200,1203,1208"),
        ("Institut für Romanistik", "1200,1203,1208"),
        ("Schnee und Lawinen", ""),
        ("Faculty of Law", "3308"),
        ("Institut für Steuerrecht", "3308"),
        ("Abteilung Biobank Graz", ""),
        ("Zeitschriften und Datenbanken", ""),
        ("Institute of Banking", "2000,2003"),
        ("Hydrobiologie und Gewässermanagement", "1100,1104,2300,2312"),
        (
            '["Hydrobiologie und Gewässermanagement", "Strategic Management"]',
            "1100,1104,1400,1408,2300,2312",
        ),
        ("Universitätsbibliothek - Medien-, Lizenz- und Datenmanagement", "3300,3309"),
        ("OE Studienmanagement", ""),
        ("Universitätsklinik für Neurologie", "2700,2728"),
        (
            "Universitätsklinik für Anästhesie, Allgemeine Intensivmedizin und Schmerztherapie",
            "2700,2703,2706",
        ),
        ("Universitätsklinik für Dermatologie", "2700,2708"),
        ("Klinisches Institut für Pathologie", "2700,2734"),
        ("Universitätsklinik für Psychiatrie und Psychotherapie", "2700,2738"),
        ("Department für Pharmazeutische Wissenschaften", "3000,3003"),
        ("Universitätsklinik für Radiologie und Nuklearmedizin", "2700,2741"),
        ("Universitätsklinik für Innere Medizin III", "2700,2724"),
        ("Universitätszahnklinik Wien GmbH", "3500"),
        ("Institute of Chemical Technologies and Analytics", "1602"),
        ("Services of the Institute of Discrete Mathematics and Geometry", ""),
        ("Universitätsklinik für Frauenheilkunde", "2700,2729"),
        ("Universitätsklinik für Frauenheilkunde und Geburtshilfe", "2700,2729"),
        ("Universitätsklinik für Urologie", "2700,2748"),
        ("Universitätsklinik für Augenheilkunde und Optometrie", "2700,2731,3610"),
        (
            "Universitätsklinik für Hals-, Nasen- und Ohrenheilkunde, Kopf- und Halschirurgie",
            "2700,2733",
        ),
        ("Universitätsklinik für  Hals-, Nasen- und Ohrenheilkunde", "2700,2733"),
        ("Universitätsklinik für Dermatologie und Venerologie", "2700,2708"),
        ("Abteilung für Anatomie", "2702"),
        ("Klinische Abteilung für Onkologie", "2700,2730"),
        (
            "Klinische Abteilung für Allgemein-, Viszeral- und Transplantationschirurgie",
            "2700,2746,2747",
        ),
        ("Klinische Abteilung für Anästhesiologie und Intensivmedizin 1", "2700,2703,2706"),
        ("Institut für Philosophie", "1200,1211"),
        ("Institut für Geschichte", "1200,1202"),
        ("Institut für Archäologien", "1204,3302"),
        ("Philosophisch-Historische Fakultät", ""),
        (
            (
                '[{"type":"ordered","value":'
                '["Philosophisch-Historische Fakultät","Institut für Archäologien"]}]'
            ),
            "1204,3302",
        ),
        ("Institut für Bildungswissenschaft", "3304"),
        ("Institute of Discrete Mathematics and Geometry", "2600,2607,2608"),
        ("Institut für Diskrete Mathematik", "2600,2607"),
        ("Institute of Energy Systems and Electrical Drives", "2100,2208"),
        ("Institute of Powertrain and Automotive Technology", "2203"),
        ("Research Unit of Powertrains & Automotive Technology", "2203"),
        ("Research Unit of Technical Electrochemistry", "1603"),
        ("Institut für Molekularbiologie", "1312"),
        ("Lehrstuhl für Molekularbiologie und Biochemie", "1303,1312"),
        ("Atomic and Subatomic Physics", "3100,3106,3107"),
        ("Institut für Artificial Intelligence und Cybersecurity", "1700,1702"),
        ("Institute of Software Engineering and Artificial Intelligence", "1700,1702,1712"),
        ("Center for Artificial Intelligence", "1700,1702"),
        ('["Faculty of Law", "Institut für Philosophie"]', "1200,1211,3308"),
    ],
)
def test_targeted_organization_asjc_codes(organization: str, expected: str) -> None:
    """Verify targeted refinements without extending incidental keyword matches."""
    authors, _ = selection_inputs([candidate("11", organization=organization)])

    prepared = prepare_scoring_author_frame(authors)

    assert prepared["inferred_asjc_codes"].tolist() == [expected]


def test_scoring_refreshes_explicit_inferred_asjc_codes() -> None:
    """Rebuild scoring codes from organization evidence when stale codes are present."""
    authors, _ = selection_inputs(
        [
            candidate("11", codes="1700", organization="Angewandte Pflegewissenschaft"),
            candidate("22", organization="Sozialwissenschaften"),
            candidate("33", codes="1200", organization="Universitätszahnklinik"),
        ]
    )

    prepared = prepare_scoring_author_frame(authors)

    assert prepared["inferred_asjc_codes"].tolist() == [
        "2900",
        "3300",
        "3500",
    ]


def test_parent_asjc_matching_retains_parent_coverage_and_code_alignment() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "a1",
                codes="2700,3003",
                subjects=(
                    '[{"area":"Medicine","code":2700},'
                    '{"area":"Anesthesiology and Pain Medicine","code":2703}]'
                ),
            ),
            candidate("a2", codes="2700,3003", subjects='[{"area":"Chemistry","code":1600}]'),
        ]
    )
    selection, scores = select_final_author(authors, clusters, sc_id="1")
    assert selection.status == "assigned_single_cluster"
    assert selection.selected_author_ids == ["a1"]
    assert selection.scopus_asjc_codes == [2700]
    assert scores["inferred_code_overlap_codes"].tolist() == [[2700], []]


def test_profile_parent_asjc_tie_remains_manual_and_preserves_possible_codes() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "a1",
                codes="2700,2705",
                subjects='[{"area":"Cardiology and Cardiovascular Medicine","code":2705}]',
            ),
            candidate(
                "a2",
                codes="2700,2705",
                subjects=(
                    '[{"area":"General Medicine","code":2700},'
                    '{"area":"Anesthesiology and Pain Medicine","code":2703},'
                    '{"area":"Cardiology and Cardiovascular Medicine","code":2705},'
                    '{"area":"Emergency Medicine","code":2711},'
                    '{"area":"Surgery","code":2746}]'
                ),
            ),
        ]
    )
    selection, scores = select_final_author(authors, clusters, sc_id="fictional-staff")
    assert selection.status == "manual_selection_required"
    assert selection.selected_author_ids == []
    assert scores["inferred_code_coverage"].tolist() == [1.0, 1.0]
    assert scores["cluster_subject_count"].tolist() == [1, 1]


def test_reliable_researcher_gender_filters_incompatible_asjc_candidate() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "fictional-author-1",
                name="flaxwicker, sandra",
                given="josef s",
                codes="2600",
                university_name="MEDUNI Wien",
                affiliation_ids_current="[60011394]",
                subjects='[{"area":"General Mathematics","code":2600}]',
            ),
            candidate(
                "fictional-author-2",
                name="flaxwicker, sandra",
                given="sandra",
                codes="2600",
                subjects='[{"area":"General Mathematics","code":2600}]',
            ),
            candidate(
                "fictional-author-3",
                name="flaxwicker, sandra",
                given="sandra",
                codes="2600",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
        ]
    )
    context = publication_context([("fictional-math", "fictional-author-1", (2604,))])
    selection, scores = select_final_author(authors, clusters, "fictional-staff", context)
    assert selection.status == "assigned_single_cluster"
    assert selection.selected_author_ids == ["fictional-author-2"]
    assert selection.scopus_asjc_codes == [2600]
    assert scores["current_affiliation_overlap_count"].tolist() == [1, 0, 0]
    assert scores["broad_publication_match_count"].tolist() == [1, 0, 0]
    assert scores["gender_compatible"].tolist() == [False, True, True]
    assert scores["selection_plausibility"].tolist() == [
        "gender_conflict",
        "eligible",
        "no_broad_asjc_overlap",
    ]


@pytest.mark.parametrize(
    ("codes", "status", "selected_ids"),
    [
        ("2208", "assigned_by_current_affiliation", ["a1"]),
        ("", "manual_selection_required", []),
        ("1406", "manual_selection_required", []),
    ],
)
def test_current_affiliation_breaks_tie_only_with_compatible_staff_asjc(
    codes: str, status: str, selected_ids: list[str]
) -> None:
    """Use university overlap unless available staff ASJC conflicts with Scopus evidence."""
    authors, clusters = selection_inputs(
        [
            candidate(
                "a1",
                codes=codes,
                subjects='[{"code":2203}]',
                university_name="FH Oberösterreich",
                affiliation_id_current="101928095.0",
            ),
            candidate(
                "a2",
                codes=codes,
                subjects='[{"code":2203}]',
                university_name="FH Oberösterreich",
                affiliation_id_current="60013500.0",
            ),
        ]
    )
    selection, scores = select_final_author(authors, clusters, sc_id="fictional-staff")
    assert selection.status == status
    assert selection.selected_author_ids == selected_ids
    selected = scores.loc[scores["author_ids"].map(lambda ids: ids == ["a1"])].iloc[0]
    assert selected["university_affiliation_ids"] == [
        "101928095",
        "114521147",
        "119146064",
        "60032193",
    ]
    assert selected["cluster_current_affiliation_ids"] == ["101928095"]
    assert selected["current_affiliation_overlap_ids"] == ["101928095"]
    assert selected["current_affiliation_overlap_count"] == 1
    other = scores.loc[scores["author_ids"].map(lambda ids: ids == ["a2"])].iloc[0]
    assert other["current_affiliation_overlap_count"] == 0


def test_researcher_given_name_precedes_publications_and_tie_stays_manual() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "a1",
                name="strawfen, karl heinz",
                given="karl heinz",
                codes="2700,2705",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
            candidate(
                "a2",
                name="strawfen, karl heinz",
                given="h",
                codes="2700,2705",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
        ]
    )
    context = publication_context([("fictional-exact", "a2", (2705,))])
    selection, scores = select_final_author(authors, clusters, "fictional-staff", context)
    assert selection.status == "assigned_by_researcher_given_name"
    assert selection.selected_author_ids == ["a1"]
    assert scores["researcher_given_name_overlap_count"].tolist() == [2, 0]
    assert scores["specific_publication_match_count"].tolist() == [0, 1]

    tied, tied_clusters = selection_inputs(
        [
            candidate(
                "b1",
                name="strawfen, karl heinz",
                given="karl",
                codes="2700",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
            candidate(
                "b2",
                name="strawfen, karl heinz",
                given="heinz",
                codes="2700",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
        ]
    )
    tie_selection, tie_scores = select_final_author(tied, tied_clusters, sc_id="fictional-staff")
    assert tie_selection.status == "manual_selection_required"
    assert tie_scores["researcher_given_name_overlap_count"].tolist() == [1, 1]


def test_asjc_plausibility_excludes_strong_name_but_equal_partial_profiles_tie() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "a1",
                name="strawfen, karl heinz",
                given="karl heinz",
                codes="2700",
                subjects='[{"area":"Computer Science Applications","code":1706}]',
            ),
            candidate(
                "a2",
                name="strawfen, karl heinz",
                given="h",
                codes="2700",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
        ]
    )
    selection, _ = select_final_author(authors, clusters, sc_id="fictional-staff")
    assert selection.status == "assigned_single_cluster"
    assert selection.selected_author_ids == ["a2"]

    partial, partial_clusters = selection_inputs(
        [
            candidate(
                "p1",
                codes="2700,3003",
                subjects='[{"area":"Medicine (miscellaneous)","code":2701}]',
            ),
            candidate(
                "p2",
                codes="2700,3003",
                subjects=(
                    '[{"area":"General Medicine","code":2700},'
                    '{"area":"Anesthesiology and Pain Medicine","code":2703}]'
                ),
            ),
        ]
    )
    unresolved, partial_scores = select_final_author(
        partial, partial_clusters, sc_id="fictional-staff"
    )
    assert unresolved.status == "manual_selection_required"
    assert partial_scores["inferred_code_coverage"].tolist() == [0.5, 0.5]


def test_exact_profile_asjc_breaks_parent_tie_but_sibling_child_does_not() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "a1",
                name="barleyquill, johannes",
                given="johannes",
                codes="2204,2700",
                subjects=(
                    '[{"area":"Biomedical Engineering","code":2204},'
                    '{"area":"General Medicine","code":2700}]'
                ),
            ),
            candidate(
                "a2",
                name="barleyquill, johannes",
                given="johannes",
                codes="2204,2700",
                subjects=(
                    '[{"area":"Civil and Structural Engineering","code":2207},'
                    '{"area":"Computational Mechanics","code":2208},'
                    '{"area":"Radiology","code":2742}]'
                ),
            ),
        ]
    )
    selection, scores = select_final_author(authors, clusters, sc_id="fictional-staff")
    assert selection.status == "assigned_by_profile_asjc"
    assert selection.selected_author_ids == ["a1"]
    selected = scores.loc[scores["author_ids"].map(lambda ids: ids == ["a1"])].iloc[0]
    other = scores.loc[scores["author_ids"].map(lambda ids: ids == ["a2"])].iloc[0]
    assert selected["overlap_codes"] == [2200, 2700]
    assert other["overlap_codes"] == [2200, 2700]
    assert selected["exact_overlap_codes"] == [2204, 2700]
    assert other["exact_overlap_codes"] == [2700]

    sibling, sibling_clusters = selection_inputs(
        [
            candidate(
                "s1",
                name="fernclock, karl",
                given="karl",
                codes="2700,2706",
                subjects='[{"area":"Anesthesiology and Pain Medicine","code":2703}]',
            ),
            candidate(
                "s2",
                name="fernclock, karl",
                given="karl",
                codes="2700,2706",
                subjects='[{"area":"Surgery","code":2746}]',
            ),
        ]
    )
    sibling_selection, sibling_scores = select_final_author(
        sibling, sibling_clusters, sc_id="fictional-staff"
    )
    assert sibling_selection.status == "manual_selection_required"
    assert sibling_scores["inferred_code_overlap_codes"].tolist() == [[2700], [2700]]


def test_parent_overlap_makes_one_cluster_plausible_and_maps_child_to_parent() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "fictional-author-1",
                name="duskrill, michal",
                given="m",
                codes="2100,2207,2209",
                subjects='[{"area":"Modeling and Simulation","code":2611}]',
            ),
            candidate(
                "fictional-author-2",
                name="duskrill, michal",
                given="michal",
                codes="2100,2207,2209",
                subjects=(
                    '[{"area":"General Computer Science","code":1700},'
                    '{"area":"Electrical and Electronic Engineering","code":2208},'
                    '{"area":"Modeling and Simulation","code":2611}]'
                ),
            ),
        ]
    )
    selection, scores = select_final_author(authors, clusters, sc_id="fictional-staff")
    assert selection.status == "assigned_single_cluster"
    assert selection.selected_author_ids == ["fictional-author-2"]
    selected = scores.iloc[1]
    assert selected["inferred_code_overlap_count"] == 0
    assert selected["overlap_codes"] == [2200]

    parent, parent_clusters = selection_inputs(
        [candidate("a1", codes="2700", subjects='[{"area":"Radiology","code":2741}]')]
    )
    parent_scores = build_final_selection_scores(parent, parent_clusters, inferred_codes=[2700])
    assert parent_scores.iloc[0]["cluster_level_two_subject_codes"] == [2700]
    assert parent_scores.iloc[0]["inferred_code_overlap_codes"] == [2700]
    assert parent_scores.iloc[0]["inferred_code_overlap_count"] == 1
    assert parent_scores.iloc[0]["inferred_code_coverage"] == 1.0
    assert parent_scores.iloc[0]["exact_specific_overlap_count"] == 0


def test_manual_selection_preserves_scopus_codes_aligned_with_possible_clusters() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "a1",
                codes="2700,3003",
                subjects=(
                    '[{"area":"Medicine","code":2700},'
                    '{"area":"Anesthesiology and Pain Medicine","code":2703},'
                    '{"area":"Health Policy","code":2719}]'
                ),
            ),
            candidate(
                "a2",
                codes="2700,3003",
                subjects=(
                    '[{"area":"Medicine","code":2700},'
                    '{"area":"Anesthesiology and Pain Medicine","code":2703}]'
                ),
            ),
        ]
    )
    selection, _ = select_final_author(authors, clusters, sc_id="fictional-staff")
    assert selection.status == "manual_selection_required"
    assert selection.possible_clusters == [["a1"], ["a2"]]
    assert selection.scopus_asjc_codes == [[2700], [2700]]


def test_specific_child_asjc_breaks_hierarchical_profile_overlap_tie() -> None:
    authors, clusters = selection_inputs(
        [
            candidate("a1", codes="2700,2741", subjects='[{"area":"Radiology","code":2741}]'),
            candidate(
                "a2", codes="2700,2741", subjects='[{"area":"General Medicine","code":2700}]'
            ),
        ]
    )
    selection, scores = select_final_author(authors, clusters, sc_id="1")
    assert selection.status == "assigned_by_profile_asjc"
    assert selection.selected_author_ids == ["a1"]
    selected = scores.loc[scores["author_ids"].map(lambda ids: ids == ["a1"])].iloc[0]
    other = scores.loc[scores["author_ids"].map(lambda ids: ids == ["a2"])].iloc[0]
    assert selected["inferred_code_overlap_codes"] == [2700, 2741]
    assert other["inferred_code_overlap_codes"] == [2700, 2741]
    assert selected["exact_specific_overlap_codes"] == [2741]
    assert other["exact_specific_overlap_codes"] == []


@pytest.mark.parametrize(
    ("staff_codes", "left_codes", "right_codes", "hierarchical_counts", "exact_counts"),
    [
        ("2700,2705,3003", (2700, 3000), (2705,), [3, 2], [0, 1]),
        ("2705,3003", (2703, 3002), (2703,), [0, 0], [0, 0]),
    ],
    ids=["hierarchical-over-exact-specific", "parent-coverage-breaks-tie"],
)
def test_profile_asjc_compares_hierarchical_exact_then_parent_overlap(
    staff_codes: str,
    left_codes: tuple[int, ...],
    right_codes: tuple[int, ...],
    hierarchical_counts: list[int],
    exact_counts: list[int],
) -> None:
    """Choose higher hierarchical coverage first, with parent coverage as a fallback."""
    authors, clusters = selection_inputs(
        [
            candidate(
                author_id,
                codes=staff_codes,
                subjects=json.dumps([{"code": code} for code in codes]),
            )
            for author_id, codes in [("11", left_codes), ("22", right_codes)]
        ]
    )

    result, scores = select_final_author(authors, clusters, "fictional-staff")

    assert result.status == "assigned_by_profile_asjc"
    assert result.selected_author_ids == ["11"]
    assert scores["inferred_code_overlap_count"].tolist() == hierarchical_counts
    assert scores["exact_specific_overlap_count"].tolist() == exact_counts
    assert scores["profile_parent_subject_overlap_count"].tolist() == [2, 1]


def test_single_candidate_assignment_and_possible_cluster_scopus_codes() -> None:
    one_author, one_cluster = selection_inputs(
        [
            candidate(
                "a1",
                codes="2700,3003",
                subjects=(
                    '[{"area":"Medicine","code":2700},'
                    '{"area":"Anesthesiology and Pain Medicine","code":2703}]'
                ),
            )
        ]
    )
    assigned, _ = select_final_author(one_author, one_cluster, sc_id="1")
    assert assigned.status == "assigned_single_candidate"
    assert assigned.selected_author_ids == ["a1"]
    assert assigned.scopus_asjc_codes == [2700]

    authors, clusters = selection_inputs(
        [
            candidate(
                "fictional-author-1",
                name="thimblecroft, manul",
                given="manuel",
                subjects='[{"area":"Plant Science","code":1110}]',
            ),
            candidate(
                "fictional-author-2",
                name="thimblecroft, manul",
                given="manuel",
                subjects='[{"area":"Arts and Humanities (all)","code":1200}]',
            ),
        ]
    )
    manual, _ = select_final_author(authors, clusters, sc_id="fictional-staff")
    assert manual.status == "manual_selection_required"
    assert manual.scopus_asjc_codes == [[1100], [1200]]


def test_final_selection_score_parent_categories_and_coverage_are_exact() -> None:
    authors = pd.DataFrame(
        [
            {
                "author_id": "a1",
                "subject_areas_parsed": parse_subject_areas(
                    '[{"area":"Applied Mathematics","code":2604}]'
                ),
            },
            {
                "author_id": "a2",
                "subject_areas_parsed": parse_subject_areas(
                    '[{"area":"Statistics and Probability","code":2613}]'
                ),
            },
            {
                "author_id": "b1",
                "subject_areas_parsed": parse_subject_areas('[{"area":"Virology","code":2406}]'),
            },
        ]
    )
    clusters = pd.DataFrame(
        [
            {
                "cluster_id": 1,
                "author_id": "a1",
                "cluster_size": 2,
                "disambiguated_cluster_id": "a1",
            },
            {
                "cluster_id": 1,
                "author_id": "a2",
                "cluster_size": 2,
                "disambiguated_cluster_id": "a1",
            },
            {
                "cluster_id": 2,
                "author_id": "b1",
                "cluster_size": 1,
                "disambiguated_cluster_id": "b1",
            },
        ]
    )
    scores = build_final_selection_scores(authors, clusters, inferred_codes=[2604, 2403])
    first = scores.loc[scores["cluster_id"] == 1].iloc[0]
    second = scores.loc[scores["cluster_id"] == 2].iloc[0]
    assert first["cluster_level_two_subject_codes"] == [2600]
    assert first["overlap_codes"] == [2600]
    assert first["overlap_count"] == 1
    assert first["inferred_coverage"] == 0.5
    assert second["cluster_level_two_subject_codes"] == [2400]
    assert second["overlap_codes"] == [2400]
    assert second["overlap_count"] == 1


def test_article_general_code_only_supports_parent_overlap() -> None:
    left = author_from_row(
        {
            "author_id": "1",
            "name": "Möorquill, Thomas",
            "surname": "Möorquill",
            "given_name": "Thomas",
            "initials": "T",
            "indexed_name": "Möorquill T",
            "name_variants": "[]",
            "subject_areas": "[]",
        }
    )
    right = author_from_row(
        {
            "author_id": "2",
            "name": "Möorquill, Thomas",
            "surname": "Möorquill",
            "given_name": "Thomas",
            "initials": "T",
            "indexed_name": "Möorquill T",
            "name_variants": "[]",
            "subject_areas": "[]",
        }
    )
    articles = pd.DataFrame(
        [
            {"author_ids": "1", "eid": "A1", "subject_areas": '[{"area":"Marketing","code":1406}]'},
            {"author_ids": "2", "eid": "B1", "subject_areas": '[{"area":"Business","code":1400}]'},
        ]
    )
    decision = score_pair(left, right, context=build_scoring_context(articles))
    component = next(item for item in decision.components if item.label == "subject_area_overlap")
    assert component.weight == 1.5
    assert "parent-level" in component.reason
    assert "specific codes: none" in component.reason
    assert "subject_conflict" not in {item.label for item in decision.components}
