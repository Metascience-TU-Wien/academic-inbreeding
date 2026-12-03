# Copyright © 2026 TU Wien

import pandas as pd
import pytest

from acib.name_disambiguation.parsing import author_from_row, parse_subject_areas
from acib.name_disambiguation.scoring import build_scoring_context, score_pair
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
        ([1314], [2737, 2737, 2737], "[60011394]", ["22"], "assigned_by_combined_asjc"),
        ([1314] * 3, [2737] * 3 + [None], "[60011394]", [], "manual_selection_required"),
        ([1400], [2737], "[]", ["22"], "assigned_by_article_asjc"),
        ([2718], [2737] * 3, "[]", ["11"], "assigned_by_current_affiliation"),
        ([1300], [2700], "[60011394]", [], "manual_selection_required"),
    ],
)
def test_physiology_selection_combines_current_affiliation_and_specific_publication_share(
    left_codes: list[int | None],
    right_codes: list[int | None],
    right_affiliation: str,
    expected: list[str],
    status: str,
) -> None:
    """Use exact publication shares among affiliated clusters and preserve fallback."""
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
    ("specific_papers", "expected_status"),
    [(2, "assigned_by_current_affiliation"), (3, "assigned_by_combined_asjc")],
)
def test_specific_publication_rule_precedes_unique_broad_affiliation_match(
    specific_papers: int, expected_status: str
) -> None:
    """Prefer the specific rule at its unchanged evidence boundary.

    :param specific_papers: Number of articles with the target specialty.
    :param expected_status: Rule that should select the affiliated candidate.
    """
    authors, clusters = selection_inputs(
        [
            candidate(
                "11",
                codes="1314",
                university_name="MEDUNI Wien",
                affiliation_ids_current="[60011394]",
                subjects='[{"code":1300}]',
            ),
            candidate("22", codes="1314", university_name="MEDUNI Wien"),
        ]
    )
    articles = pd.DataFrame(
        [
            {
                "eid": f"fictional-specific-{index}",
                "author_ids": "11",
                "subject_areas": [{"code": 1314}],
            }
            for index in range(specific_papers)
        ]
        + [{"eid": "fictional-broad-only", "author_ids": "11", "subject_areas": [{"code": 1300}]}]
    )

    result, _ = select_final_author(
        authors, clusters, "fictional-staff", context=build_scoring_context(articles)
    )

    assert result.selected_author_ids == ["11"]
    assert result.status == expected_status
    assert result.possible_clusters == [["11"], ["22"]]


def test_combined_selection_weights_cluster_members_by_publication_count() -> None:
    """A short strong fragment cannot outweigh its cluster's longer unrelated record."""
    authors, clusters = selection_inputs(
        [
            candidate(
                author_id,
                codes="1314",
                university_name="MEDUNI Wien",
                affiliation_ids_current="[60011394]",
                subjects='[{"code":1314}]',
            )
            for author_id in ("11", "12", "22")
        ]
    )
    clusters.loc[clusters["author_id"].isin(["11", "12"]), "cluster_id"] = 1
    clusters.loc[clusters["cluster_id"].eq(1), "cluster_size"] = 2
    clusters.loc[clusters["cluster_id"].eq(1), "disambiguated_cluster_id"] = "11"
    portfolios: dict[str, list[int | None]] = {
        "11": [1314],
        "12": [None] * 7,
        "22": [1314, 1314, 1401, None, None],
    }
    articles = pd.DataFrame(
        [
            {
                "eid": f"fictional-{author_id}-{i}",
                "author_ids": author_id,
                "subject_areas": [] if code is None else [{"code": code}],
            }
            for author_id, codes in portfolios.items()
            for i, code in enumerate(codes)
        ]
    )

    result, _ = select_final_author(
        authors, clusters, "fictional-staff", context=build_scoring_context(articles)
    )

    assert result.selected_author_ids == ["22"]
    assert result.status == "assigned_by_combined_asjc"
    assert "40.00%" in result.reason


@pytest.mark.parametrize(
    ("third_code", "expected", "status"),
    [
        (3203, ["11", "12"], "assigned_by_combined_asjc"),
        (3200, ["33"], "assigned_by_researcher_given_name"),
        (9999, ["33"], "assigned_by_researcher_given_name"),
        (None, ["33"], "assigned_by_researcher_given_name"),
    ],
)
def test_combined_selection_checks_distinct_classified_eids_after_ranking(
    third_code: int | None, expected: list[str], status: str
) -> None:
    """Count shared EIDs once and use the normal fallback instead of the runner-up."""
    authors, clusters = selection_inputs(
        [
            candidate(
                author_id,
                given="eva" if author_id == "33" else "e",
                codes="1314",
                university_name="MEDUNI Wien",
                affiliation_ids_current="[60011394]",
            )
            for author_id in ("11", "12", "22", "33")
        ]
    )
    cluster_members = clusters["author_id"].isin(["11", "12"])
    clusters.loc[cluster_members, "cluster_id"] = 1
    clusters.loc[cluster_members, "cluster_size"] = 2
    clusters.loc[cluster_members, "disambiguated_cluster_id"] = "11"
    records = [
        ("shared", "11;12", 1314),
        ("shared", "11", 1314),
        ("second", "11", 1314),
        ("third", "12", third_code),
        ("runner-1", "22", 1314),
        ("runner-2", "22", 3203),
        ("runner-3", "22", 3203),
        ("fallback", "33", 3203),
    ]
    articles = pd.DataFrame(
        [
            {
                "eid": eid,
                "author_ids": ids,
                "subject_areas": [] if code is None else [{"code": code}],
            }
            for eid, ids, code in records
        ]
    )

    result, _ = select_final_author(
        authors, clusters, "fictional-staff", context=build_scoring_context(articles)
    )

    assert result.selected_author_ids == expected
    assert result.status == status


@pytest.mark.parametrize(
    (
        "institute",
        "explicit_codes",
        "publication_codes",
        "inferred_codes",
        "selected_ids",
        "status",
    ),
    [
        (
            "Institut für Osteuropäische Geschichte",
            "",
            (1208, 1202),
            [1200, 1202],
            ["22"],
            "assigned_by_combined_asjc",
        ),
        (
            "Institut für Geschichte",
            "",
            (1208, 1202),
            [1200, 1202],
            ["22"],
            "assigned_by_combined_asjc",
        ),
        (
            "Institut für Archäologien",
            "",
            (1208, 1204),
            [1204, 3302],
            ["22"],
            "assigned_by_combined_asjc",
        ),
        (
            "Fakultät für Geschichte",
            "",
            (1208, 1202),
            [1200, 1202],
            ["22"],
            "assigned_by_combined_asjc",
        ),
        (
            "Institut für Osteuropäische Geschichte",
            "1200",
            (1208, 1202),
            [1200, 1202],
            ["22"],
            "assigned_by_combined_asjc",
        ),
        (
            "Institut für Politikwissenschaft",
            "",
            (3316, 3320),
            [3300, 3320],
            ["22"],
            "assigned_by_combined_asjc",
        ),
        (
            "Institut für Politikwissenschaft",
            "3300",
            (3316, 3320),
            [3300, 3320],
            ["22"],
            "assigned_by_combined_asjc",
        ),
        (
            "Universitätsklinik für Kinder- und Jugendheilkunde",
            "",
            (2728, 2735),
            [2700, 2735],
            ["22"],
            "assigned_by_combined_asjc",
        ),
        (
            "Universitätsklinik für Frauenheilkunde",
            "",
            (2748, 2729),
            [2700, 2729],
            ["22"],
            "assigned_by_combined_asjc",
        ),
        (
            "Universitätsklinik für Frauenheilkunde",
            "2700",
            (2748, 2729),
            [2700, 2729],
            ["22"],
            "assigned_by_combined_asjc",
        ),
    ],
)
def test_institute_supplies_specific_evidence_for_selection(
    institute: str,
    explicit_codes: str,
    publication_codes: tuple[int, int],
    inferred_codes: list[int],
    selected_ids: list[str],
    status: str,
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
    assert selection.selected_author_ids == selected_ids
    assert selection.status == status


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
    assert selection.status == "assigned_by_profile_asjc"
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
    selection, scores = select_final_author(authors, clusters, sc_id="16849")
    assert selection.status == "manual_selection_required"
    assert selection.selected_author_ids == []
    assert scores["inferred_code_coverage"].tolist() == [1.0, 1.0]
    assert scores["cluster_subject_count"].tolist() == [1, 1]


def test_reliable_researcher_gender_filters_incompatible_asjc_candidate() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "880001",
                name="muller, sandra",
                given="josef s",
                codes="2600",
                subjects='[{"area":"General Mathematics","code":2600}]',
            ),
            candidate(
                "880006",
                name="muller, sandra",
                given="sandra",
                codes="2600",
                subjects='[{"area":"General Mathematics","code":2600}]',
            ),
            candidate(
                "880007",
                name="muller, sandra",
                given="sandra",
                codes="2600",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
        ]
    )
    selection, scores = select_final_author(authors, clusters, sc_id="68920")
    assert selection.status == "assigned_by_profile_asjc"
    assert selection.selected_author_ids == ["880006"]
    assert selection.scopus_asjc_codes == [2600]
    male_math = scores.loc[scores["author_ids"].map(lambda ids: ids == ["880001"])].iloc[0]
    assert not male_math["gender_compatible"]


@pytest.mark.parametrize(
    ("codes", "status", "selected_ids"),
    [
        ("2208", "assigned_by_current_affiliation", ["a1"]),
        ("", "manual_selection_required", []),
        ("1406", "manual_selection_required", []),
    ],
)
def test_current_affiliation_breaks_tie_only_with_broad_asjc(
    codes: str, status: str, selected_ids: list[str]
) -> None:
    """Require a compatible field before using a unique university match."""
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


def test_researcher_given_name_selects_full_name_and_tie_stays_manual() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "a1",
                name="leitner, karl heinz",
                given="karl heinz",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
            candidate(
                "a2",
                name="leitner, karl heinz",
                given="h",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
        ]
    )
    selection, scores = select_final_author(authors, clusters, sc_id="27831")
    assert selection.status == "assigned_by_researcher_given_name"
    assert selection.selected_author_ids == ["a1"]
    assert scores["researcher_given_name_overlap_count"].tolist() == [2, 0]

    tied, tied_clusters = selection_inputs(
        [
            candidate(
                "b1",
                name="leitner, karl heinz",
                given="karl",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
            candidate(
                "b2",
                name="leitner, karl heinz",
                given="heinz",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
        ]
    )
    tie_selection, tie_scores = select_final_author(tied, tied_clusters, sc_id="27831")
    assert tie_selection.status == "manual_selection_required"
    assert tie_scores["researcher_given_name_overlap_count"].tolist() == [1, 1]


def test_asjc_beats_given_name_but_partial_parent_coverage_is_not_decisive() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "a1",
                name="leitner, karl heinz",
                given="karl heinz",
                codes="2700",
                subjects='[{"area":"Computer Science Applications","code":1706}]',
            ),
            candidate(
                "a2",
                name="leitner, karl heinz",
                given="h",
                codes="2700",
                subjects='[{"area":"General Medicine","code":2700}]',
            ),
        ]
    )
    selection, _ = select_final_author(authors, clusters, sc_id="27831")
    assert selection.status == "assigned_by_profile_asjc"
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
    unresolved, partial_scores = select_final_author(partial, partial_clusters, sc_id="16811")
    assert unresolved.status == "manual_selection_required"
    assert partial_scores["inferred_code_coverage"].tolist() == [0.5, 0.5]


def test_exact_profile_asjc_breaks_parent_tie_but_sibling_child_does_not() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "a1",
                name="martinek, johannes",
                given="johannes",
                codes="2204,2700",
                subjects=(
                    '[{"area":"Biomedical Engineering","code":2204},'
                    '{"area":"General Medicine","code":2700}]'
                ),
            ),
            candidate(
                "a2",
                name="martinek, johannes",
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
    selection, scores = select_final_author(authors, clusters, sc_id="12690")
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
                name="hormandinger, karl",
                given="karl",
                codes="2700,2706",
                subjects='[{"area":"Anesthesiology and Pain Medicine","code":2703}]',
            ),
            candidate(
                "s2",
                name="hormandinger, karl",
                given="karl",
                codes="2700,2706",
                subjects='[{"area":"Surgery","code":2746}]',
            ),
        ]
    )
    sibling_selection, sibling_scores = select_final_author(
        sibling, sibling_clusters, sc_id="17615"
    )
    assert sibling_selection.status == "manual_selection_required"
    assert sibling_scores["inferred_code_overlap_codes"].tolist() == [[2700], [2700]]


def test_parent_overlap_can_assign_unique_profile_and_maps_specific_child_to_parent() -> None:
    authors, clusters = selection_inputs(
        [
            candidate(
                "880002",
                name="zauner, michal",
                given="m",
                codes="2100,2207,2209",
                subjects='[{"area":"Modeling and Simulation","code":2611}]',
            ),
            candidate(
                "880010",
                name="zauner, michal",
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
    selection, scores = select_final_author(authors, clusters, sc_id="10835")
    assert selection.status == "assigned_by_profile_asjc"
    assert selection.selected_author_ids == ["880010"]
    selected = scores.loc[scores["author_ids"].map(lambda ids: ids == ["880010"])].iloc[0]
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
    selection, _ = select_final_author(authors, clusters, sc_id="16811")
    assert selection.status == "manual_selection_required"
    assert selection.possible_clusters == [["a1"], ["a2"]]
    assert selection.scopus_asjc_codes == [[2700], [2700]]


def test_specific_child_asjc_breaks_parent_tie_and_partial_coverage_does_not() -> None:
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


def test_single_cluster_assignment_and_possible_cluster_scopus_codes() -> None:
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
    assert assigned.status == "assigned_single_cluster"
    assert assigned.selected_author_ids == ["a1"]
    assert assigned.scopus_asjc_codes == [2700]

    authors, clusters = selection_inputs(
        [
            candidate(
                "880003",
                name="selg, manul",
                given="manuel",
                subjects='[{"area":"Plant Science","code":1110}]',
            ),
            candidate(
                "880008",
                name="selg, manul",
                given="manuel",
                subjects='[{"area":"Arts and Humanities (all)","code":1200}]',
            ),
        ]
    )
    manual, _ = select_final_author(authors, clusters, sc_id="11210")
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
            "name": "Müller, Thomas",
            "surname": "Müller",
            "given_name": "Thomas",
            "initials": "T",
            "indexed_name": "Müller T",
            "name_variants": "[]",
            "subject_areas": "[]",
        }
    )
    right = author_from_row(
        {
            "author_id": "2",
            "name": "Müller, Thomas",
            "surname": "Müller",
            "given_name": "Thomas",
            "initials": "T",
            "indexed_name": "Müller T",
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
