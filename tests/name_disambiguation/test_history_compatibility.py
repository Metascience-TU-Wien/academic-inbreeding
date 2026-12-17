# Copyright © 2026 TU Wien

"""Verify explicit compatibility links and their isolated subject evidence."""

import json

import pandas as pd
import pytest

from acib.name_disambiguation.parsing import author_from_row, parse_subject_areas
from acib.name_disambiguation.scoring.context import build_scoring_context
from acib.name_disambiguation.scoring.pairs import score_pair
from acib.name_disambiguation.service import select_final_author

_FICTIONAL_AUTHOR = "9101"
_OTHER_AUTHOR = "9102"
_TARGET = "60022457"
_FH_BURGENLAND_TARGET = "60022233"
_OTHER_AFFILIATION = "90000099"
_GRAZ_PSYCHOLOGY = "Institut für Psychologie"
_BURGENLAND_ENERGY = "Dep. Energie & Umwelt"


def _candidate(
    author_id: str,
    staff_code: int,
    *,
    profile_subjects: str = "[]",
    given: str = "Eva",
    current: str = _TARGET,
) -> dict[str, object]:
    """Provide one fictional candidate with configurable ASJC and identity evidence."""
    return {
        "author_id": author_id,
        "name": f"Velnorin, {given}",
        "given_name": given,
        "surname": "Velnorin",
        "researcher_name": "Velnorin, Eva",
        "canonical_given_name": given.casefold(),
        "university_name": "Karl Franzens Uni Graz",
        "inferred_asjc_codes": str(staff_code),
        "subject_areas": profile_subjects,
        "subject_areas_parsed": parse_subject_areas(profile_subjects),
        "affiliation_ids_current": json.dumps([current]),
    }


def _clusters(*author_ids: str, span: int = 70) -> pd.DataFrame:
    """Return one dated cluster per fictional candidate."""
    return pd.DataFrame(
        [
            {
                "cluster_id": index,
                "cluster_size": 1,
                "author_id": author_id,
                "disambiguated_cluster_id": author_id,
                "publication_start": 1950,
                "publication_end": 1950 + span,
            }
            for index, author_id in enumerate(author_ids, start=1)
        ]
    )


def _paper(
    subjects: object,
    *,
    eid: str = "fictional-paper",
    owners: str = _FICTIONAL_AUTHOR,
    slots: str = _TARGET,
) -> dict[str, object]:
    """Return a publication row with evidence at explicit author positions."""
    return {"eid": eid, "author_ids": owners, "author_afids": slots, "subject_areas": subjects}


@pytest.mark.parametrize(
    ("staff_code", "profile_subjects", "publication_subjects", "expected_pair"),
    [
        (1202, "[]", '[["Social Sciences", "SOCI", 3300]]', (1202, 3300)),
        (1202, '[["Social Sciences", "SOCI", 3300]]', "[]", (1202, 3300)),
        (1202, '[{"code": 2002}]', '[{"code": 3300}]', (1202, 3300)),
        pytest.param(
            1202,
            "[]",
            '[["General Social Sciences", "SOCI", 3300], ["Law", "SOCI", 3308]]',
            None,
            id="general-and-law-in-alternate-publication-format",
        ),
        pytest.param(
            1202,
            "[]",
            '[["Education", "SOCI", 3305]]',
            None,
            id="education-alone-does-not-imply-explicit-parent",
        ),
        (1202, '[{"code": 3300}]', '[["Education", "SOCI", 3305]]', None),
        (1202, '[["Education", "SOCI", 3305]]', '[{"code": 3300}]', None),
        (1202, "[]", '[{"code": 3300}, {"code": 3312}]', (1202, 3312)),
        (1202, "[]", '[["Sociology and Political Science", "SOCI", 3312]]', (1202, 3312)),
        (3312, "[]", '[["History", "ARTS", 1202]]', (3312, 1202)),
        (3312, "[]", '[{"code": 1200}]', None),
        (1200, "[]", '[{"code": 3300}]', None),
        (3300, "[]", '[{"code": 1202}]', None),
        (1202, "[]", '[["Invalid code", "SOCI", "bad"]]', None),
    ],
)
def test_history_links_use_explicit_codes_without_parent_inference(
    staff_code: int,
    profile_subjects: str,
    publication_subjects: str,
    expected_pair: tuple[int, int] | None,
) -> None:
    """Require an explicit directed or specific link and read both metadata formats.

    :param staff_code: Staff ASJC code for the fictional researcher.
    :param profile_subjects: Serialized profile subject-area metadata.
    :param publication_subjects: Serialized publication subject-area metadata.
    :param expected_pair: Permitted oriented link, or no link.
    """
    authors = pd.DataFrame(
        [_candidate(_FICTIONAL_AUTHOR, staff_code, profile_subjects=profile_subjects)]
    )
    context = build_scoring_context(article_author_df=pd.DataFrame([_paper(publication_subjects)]))
    result, scores = select_final_author(
        authors, _clusters(_FICTIONAL_AUTHOR), "fictional-staff", context=context
    )

    assert scores.iloc[0]["asjc_compatibility_pairs"] == ([expected_pair] if expected_pair else [])
    assert result.selected_author_ids == ([_FICTIONAL_AUTHOR] if expected_pair else [])
    assert result.status == (
        "assigned_by_specific_asjc_compatibility" if expected_pair else "manual_selection_required"
    )


@pytest.mark.parametrize(
    ("university", "unit", "staff", "scopus", "target", "expected"),
    [
        ("FH Burgenland", _BURGENLAND_ENERGY, 2308, 3300, _FH_BURGENLAND_TARGET, True),
        ("FH Burgenland", _BURGENLAND_ENERGY, 2300, 3300, _FH_BURGENLAND_TARGET, False),
        ("FH Burgenland", _GRAZ_PSYCHOLOGY, 2308, 3300, _FH_BURGENLAND_TARGET, False),
        ("Karl Franzens Uni Graz", _GRAZ_PSYCHOLOGY, 3200, 3308, _TARGET, True),
        ("Karl Franzens Uni Graz", _GRAZ_PSYCHOLOGY, 3200, 1200, _TARGET, False),
        ("Karl Franzens Uni Graz", _GRAZ_PSYCHOLOGY, 3300, 3200, _TARGET, False),
        ("Karl Franzens Uni Graz", _GRAZ_PSYCHOLOGY, 2308, 3300, _TARGET, False),
        (
            "Karl Franzens Uni Graz",
            "Institut für Wirtschaftspsychologie",
            3200,
            3300,
            _TARGET,
            False,
        ),
        ("Karl Franzens Uni Graz", "", 3200, 3300, _TARGET, False),
        ("FH Burgenland", _GRAZ_PSYCHOLOGY, 3200, 3300, _FH_BURGENLAND_TARGET, False),
    ],
)
def test_institutional_links_require_the_approved_scope_and_direction(
    university: str, unit: str, staff: int, scopus: int, target: str, expected: bool
) -> None:
    """Only enable an approved Staff-to-Scopus-parent link for its institution and unit.

    :param university: Institution providing the Staff affiliation.
    :param unit: Department name in the Staff metadata.
    :param staff: Staff ASJC code for the fictional researcher.
    :param scopus: Scopus ASJC code from a fictional publication.
    :param target: Institutional Scopus affiliation used by the identity checks.
    :param expected: Whether the scoped link should enable selection.
    """
    candidate = _candidate(_FICTIONAL_AUTHOR, staff, current=target)
    candidate["university_name"] = university
    candidate["organization"] = json.dumps([{"type": "ordered", "value": ["Faculty", unit]}])
    context = build_scoring_context(
        article_author_df=pd.DataFrame([_paper([{"code": scopus}], slots=target)])
    )
    result, scores = select_final_author(
        pd.DataFrame([candidate]), _clusters(_FICTIONAL_AUTHOR), "fictional-staff", context=context
    )

    assert result.inferred_asjc_codes == [staff]
    assert result.selected_author_ids == ([_FICTIONAL_AUTHOR] if expected else [])
    assert result.status == (
        "assigned_by_specific_asjc_compatibility" if expected else "manual_selection_required"
    )
    assert scores.iloc[0]["asjc_compatibility_pairs"] == ([(staff, 3300)] if expected else [])
    assert (scores.iloc[0]["asjc_compatibility_layer"] == "institutional_compatibility") == expected


@pytest.mark.parametrize(
    ("given", "current", "slots", "span", "expected_rejection"),
    [
        ("E.", _TARGET, f"{_TARGET};", 70, "no_matching_first_given_name"),
        ("Paul", _TARGET, f"{_TARGET};", 70, "gender_conflict"),
        ("Eva", _OTHER_AFFILIATION, f"{_TARGET};", 70, "no_current_target_affiliation"),
        ("Eva", _TARGET, f";{_TARGET}", 70, "no_target_publication_at_own_position"),
        ("Eva", _TARGET, f"{_TARGET};", 71, "publication_span_over_70_years"),
    ],
)
@pytest.mark.parametrize(("staff", "scopus"), [(1202, 3300), (2916, 1106), (3200, 3300)])
def test_reported_links_preserve_identity_and_temporal_safeguards(
    given: str,
    current: str,
    slots: str,
    span: int,
    expected_rejection: str,
    staff: int,
    scopus: int,
) -> None:
    """Reject explicit links without the same-profile identity or date evidence.

    :param given: Fictional candidate's given name.
    :param current: Current affiliation ID in that profile.
    :param slots: Position-aligned publication affiliations.
    :param span: Candidate cluster's publication span.
    :param expected_rejection: Fallback score diagnostic for the manual case.
    :param staff: Staff ASJC code for the fictional researcher.
    :param scopus: Scopus ASJC code providing a specific fallback link.
    """
    authors = pd.DataFrame([_candidate(_FICTIONAL_AUTHOR, staff, given=given, current=current)])
    if staff == 3200:
        authors["organization"] = _GRAZ_PSYCHOLOGY
    papers = [
        _paper([{"code": scopus}], owners=f"{_FICTIONAL_AUTHOR};{_OTHER_AUTHOR}", slots=slots)
    ]
    context = build_scoring_context(article_author_df=pd.DataFrame(papers))
    result, scores = select_final_author(
        authors, _clusters(_FICTIONAL_AUTHOR, span=span), "fictional-staff", context=context
    )

    assert result.status == "manual_selection_required"
    assert result.selected_author_ids == []
    assert scores.iloc[0]["asjc_fallback_rejection_reason"] == expected_rejection


@pytest.mark.parametrize(
    ("staff", "other_code", "chosen"),
    [
        (1202, 1202, [_OTHER_AUTHOR]),
        (1202, 3312, []),
        (3200, 3200, [_OTHER_AUTHOR]),
        (3200, 3308, []),
    ],
)
def test_new_links_never_override_regular_selection_or_break_fallback_ties(
    staff: int, other_code: int, chosen: list[str]
) -> None:
    """Keep regular precedence and require a unique fallback cluster.

    :param staff: Staff ASJC code for the fictional researcher.
    :param other_code: Subject code of the second otherwise plausible cluster.
    :param chosen: Expected final selection.
    """
    authors = pd.DataFrame([_candidate(aid, staff) for aid in (_FICTIONAL_AUTHOR, _OTHER_AUTHOR)])
    if staff == 3200:
        authors["organization"] = _GRAZ_PSYCHOLOGY
    context = build_scoring_context(
        article_author_df=pd.DataFrame(
            [
                _paper([{"code": 3300}]),
                _paper([{"code": other_code}], eid="fictional-second", owners=_OTHER_AUTHOR),
            ]
        )
    )
    result, scores = select_final_author(
        authors, _clusters(_FICTIONAL_AUTHOR, _OTHER_AUTHOR), "fictional-staff", context=context
    )

    assert result.selected_author_ids == chosen
    if chosen:
        assert result.status == "assigned_single_cluster"
    else:
        assert (
            scores["asjc_fallback_rejection_reason"].tolist()
            == ["multiple_eligible_fallback_clusters"] * 2
        )


def test_alternate_subjects_do_not_leak_between_duplicate_publication_rows() -> None:
    """Assign the alternate ASJC code only to the owners of its own source row."""
    authors = pd.DataFrame([_candidate(_FICTIONAL_AUTHOR, 1202)])
    context = build_scoring_context(
        article_author_df=pd.DataFrame(
            [
                _paper([{"code": 3300}]),
                _paper([["Law", "SOCI", 3308]], owners=_OTHER_AUTHOR),
            ]
        )
    )
    result, _ = select_final_author(
        authors, _clusters(_FICTIONAL_AUTHOR), "fictional-staff", context=context
    )
    assert result.selected_author_ids == [_FICTIONAL_AUTHOR]


def test_shared_alternate_subjects_leave_pair_scoring_and_manual_outcome_unchanged() -> None:
    """Keep alternate formats out of pair scoring without favoring either author."""
    profiles = [_candidate(aid, 3308) for aid in (_FICTIONAL_AUTHOR, _OTHER_AUTHOR)]
    left, right = map(author_from_row, profiles)
    empty = [_paper("[]", owners=f"{_FICTIONAL_AUTHOR};{_OTHER_AUTHOR}", slots=f"{_TARGET};")]
    alternate = [empty[0] | {"subject_areas": '[["Law", "SOCI", 3308]]'}]
    contexts = [
        build_scoring_context(article_author_df=pd.DataFrame(papers))
        for papers in (empty, alternate)
    ]
    original, alternate_decision = [score_pair(left, right, context=item) for item in contexts]
    assert original == alternate_decision
    for context in contexts:
        result, _ = select_final_author(
            pd.DataFrame(profiles),
            _clusters(_FICTIONAL_AUTHOR, _OTHER_AUTHOR),
            "fictional-staff",
            context=context,
        )
        assert result.status == "manual_selection_required"


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (1106, 2916),
        (1110, 2303),
        (1111, 2404),
        (1202, 3317),
        (1303, 3003),
        (2216, 3305),
        (2712, 2916),
        (2724, 2916),
        (3204, 3304),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("source", ["profile", "publication"])
def test_reported_pairs_select_in_both_directions(
    left: int, right: int, reverse: bool, source: str
) -> None:
    """Apply approved pairs to explicit profile or publication triplet evidence.

    :param left: First code of the approved pair.
    :param right: Second code of the approved pair.
    :param reverse: Read the pair in reverse order.
    :param source: Source of the explicit Scopus code.
    """
    staff, scopus = (right, left) if reverse else (left, right)
    triplets = json.dumps([["Fictional export label", "TEST", scopus]])
    profile_subjects = triplets if source == "profile" else "[]"
    publication_subjects = triplets if source == "publication" else "[]"
    authors = pd.DataFrame(
        [_candidate(_FICTIONAL_AUTHOR, staff, profile_subjects=profile_subjects)]
    )
    context = build_scoring_context(article_author_df=pd.DataFrame([_paper(publication_subjects)]))
    result, scores = select_final_author(
        authors, _clusters(_FICTIONAL_AUTHOR), "fictional-staff", context=context
    )
    assert result.status == "assigned_by_specific_asjc_compatibility"
    assert result.selected_author_ids == [_FICTIONAL_AUTHOR]
    assert scores.iloc[0]["asjc_compatibility_pairs"] == [(staff, scopus)]


@pytest.mark.parametrize(
    ("staff", "scopus"),
    [
        (1202, 3309),
        (3309, 1202),
        (1709, 3315),
        (3315, 1709),
        (1106, 2724),
        (1100, 2916),
        (1106, 2900),
        (1105, 2303),  # An older pair does not consume triplet-only evidence.
        (3305, 1900),  # Reading both formats does not create a geography-to-earth-science link.
    ],
)
def test_reported_pairs_do_not_expand_other_code_relations(staff: int, scopus: int) -> None:
    """Keep excluded links, transitive cases, and unrelated parent codes manual.

    :param staff: Staff ASJC code for the fictional researcher.
    :param scopus: Raw publication code with no approved fallback link.
    """
    authors = pd.DataFrame([_candidate(_FICTIONAL_AUTHOR, staff)])
    papers = [_paper([["Fictional export label", "TEST", scopus]])]
    context = build_scoring_context(article_author_df=pd.DataFrame(papers))
    result, scores = select_final_author(
        authors, _clusters(_FICTIONAL_AUTHOR), "fictional-staff", context=context
    )
    assert result.status == "manual_selection_required"
    assert result.selected_author_ids == []
    assert scores.iloc[0]["asjc_compatibility_pairs"] == []


@pytest.mark.parametrize(
    "subjects",
    [
        pytest.param('[{"code": 3305}]', id="dictionary"),
        pytest.param('[["Geography", "SOCI", 3305]]', id="triplet"),
        pytest.param('[{"code": 3305}, ["Geography", "SOCI", 3305]]', id="both"),
    ],
)
@pytest.mark.parametrize("source", ["profile", "publication"])
def test_regular_asjc_match_accepts_both_formats_without_a_bridge(
    subjects: str, source: str
) -> None:
    """Count the same code in either format, and count a publication at most once.

    :param subjects: Serialized subject evidence in one or both formats.
    :param source: Evidence source for the code.
    """
    profile_subjects = subjects if source == "profile" else "[]"
    publication_subjects = subjects if source == "publication" else "[]"
    authors = pd.DataFrame([_candidate(_FICTIONAL_AUTHOR, 3305, profile_subjects=profile_subjects)])
    context = build_scoring_context(article_author_df=pd.DataFrame([_paper(publication_subjects)]))
    result, scores = select_final_author(
        authors, _clusters(_FICTIONAL_AUTHOR), "fictional-staff", context=context
    )

    assert result.status == "assigned_single_candidate"
    assert result.selected_author_ids == [_FICTIONAL_AUTHOR]
    score = scores.iloc[0]
    assert score["asjc_compatibility_pairs"] == []
    assert score["specific_publication_match_count"] == (1 if source == "publication" else 0)
    assert score["exact_specific_overlap_codes"] == ([3305] if source == "profile" else [])


def test_reported_pair_cannot_combine_identity_evidence_across_cluster_ids() -> None:
    """Keep the cluster manual if full first name and current affiliation are split."""
    authors = pd.DataFrame(
        [
            _candidate(_FICTIONAL_AUTHOR, 2916, current=_OTHER_AFFILIATION),
            _candidate(_OTHER_AUTHOR, 2916, given="Elise"),
        ]
    )
    cluster = _clusters(_FICTIONAL_AUTHOR, _OTHER_AUTHOR).assign(
        cluster_id=1, disambiguated_cluster_id="fictional-joined", cluster_size=2
    )
    papers = [_paper([["Food Science", "AGRI", 1106]], owners=_OTHER_AUTHOR)]
    context = build_scoring_context(article_author_df=pd.DataFrame(papers))
    result, scores = select_final_author(authors, cluster, "fictional-staff", context=context)

    assert result.status == "manual_selection_required"
    assert result.selected_author_ids == []
    assert scores.iloc[0]["asjc_compatibility_pairs"] == [(2916, 1106)]
    assert (
        scores.iloc[0]["asjc_fallback_rejection_reason"] == "name_and_affiliation_on_different_ids"
    )
