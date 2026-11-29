# Copyright © 2026 TU Wien

from __future__ import annotations

import pandas as pd
import pytest

from acib.common import names as name_utils
from acib.common.names import (
    compound_match,
    given_name_compatible,
    normalize_person_name,
)
from acib.constants import AUTHOR_ID, EID, GIVEN_NAME, RESEARCHER_ID, UNIVERSITY_NAME
from acib.name_matching.constants import (
    AUTHOR_NAME,
    NAME_VARIANTS,
    RESEARCHER_NAME,
)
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


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("Northfield, Alex", "Northfield, Alex", True),
        ("Li, Wei", "Wei, Li", True),
        ("Miller, Anna", "Anna, Miller", True),
        ("Northfield-River, Alex", "River, Alex", True),
        ("Riverside Meadows, Alex Brookfield Cedar", "Cedar Brookfield, Alex", True),
        ("Danielle, Pine Hill", "Pine Hill, D.", True),
        ("Andersen, Peter", "Anderson, Peter", True),
        ("Miller, Anna", "Miller, Ana", True),
        ("Muller, Anna", "Mueller, Anna", True),
        ("Miller, Johann", "Miller, J.", True),
        ("Miller, Anna Maria", "Miller, Anna", True),
        ("Northfield, Paul Michal", "Paul, Michal C", False),
        ("Paul, Jean", "Vernant, Jean Paul", False),
        ("Paul, Jean", "Squifflet, Jean Paul", False),
        ("Beringer, Elena", "Elena Beringer, D I", True),
        ("Almer, Gunter", "Gunter Almer, Mag", True),
        ("Doci, Viliam Stefan", "Viliam Stefan Doci, O P", True),
        ("Miller, Anna", "Dr Anna Miller", True),
        ("Miller, Anna", "Anna Miller, PhD", True),
        ("Miller, Anna", "Anna Miller, M Sc", True),
        ("Miller, Anna", "Prof Dr Anna Miller", True),
        ("Miller, Anna", "Anna Schmidt, PhD", False),
        ("Barta, Cornelia", "Barta, Reinhold C", False),
        ("Weber, Sandra", "Weber, Andrea S", False),
        ("Baumgartner, Rene", "Baumgartner, Renate R", False),
        ("Popa, Liana", "Popa, Ioana L", False),
        ("Braun, Luisa", "Braun, Matthias L", False),
        ("Cech, Maria", "Cech, Ramona M", False),
        ("Fischer, Michal", "Fischer, Barbara M", False),
        ("Frank, Stefan", "Frank, Thomas S", False),
        ("Muller, Horst M", "Muller, Michal", False),
        ("Agyiri, Mabel", "Agyiri, M", True),
        ("Schmidt, Johann", "Schmidt, J", True),
        ("Muller, Anna Maria", "Muller, Anna", True),
        ("Muller, Anna Maria", "Muller, Maria Anna", True),
        ("Miller, Anna", "Schmidt, Anna", False),
        ("Miller, Anna", "Miller, Anton", False),
        ("Northfield, Westlake", "Westlake Northfield, Jordan", False),
        ("Windmere, Martin David", "Martin, David", False),
        ("Easton, Julius Paul Christian", "Julius, Paul", False),
        ("Northfield-River, Wenzel", "Northfield-River, Th", False),
        ("Southmere-River, Benjamin", "Southmere-River, M.", False),
        ("", "Miller, Anna", False),
        ("Miller, Anna", "", False),
        ("   ", "Miller, Anna", False),
    ],
)
def test_names_match_uses_role_and_relocated_surname_evidence(
    left: str, right: str, expected: bool
) -> None:
    matched, _ = names_match(left, right)

    assert matched is expected


def test_names_match_preserves_researcher_to_candidate_transposition() -> None:
    left = "Northfield, Alex Westlake"
    right = "Westlake, Alex D"

    forward = names_match(left, right)
    reverse = names_match(right, left)

    assert forward == (True, 100.0)
    assert reverse == (False, 0.0)
    assert names_match(left, right) == forward


def test_names_match_respects_similarity_thresholds() -> None:
    assert names_match("Miller, Anna", "Miller, Ana", min_fuzzy_ratio=90)[0]
    assert not names_match("Miller, Anna", "Miller, Ana", min_fuzzy_ratio=101)[0]
    assert not names_match("Miller, Anna", "Miller, Ana", min_shared_tokens=3)[0]


def test_find_fuzzy_matches_keeps_duplicate_author_rows() -> None:
    authors = pd.DataFrame({"name": ["John Doe", "John Doe", "Jane Doe"]})

    assert find_fuzzy_matches("Doe John", authors, "name") == ["John Doe", "John Doe"]


def test_find_fuzzy_matches_blocks_on_partial_surname_relocation() -> None:
    authors = pd.DataFrame({"name": ["Westlake, Alex D"]})

    assert find_fuzzy_matches("Northfield, Alex Westlake", authors, "name") == ["Westlake, Alex D"]


@pytest.mark.parametrize(
    ("researcher_name", "author_name", "expected"),
    [
        ("Paul, Jean", "Vernant, Jean Paul", []),
        ("Paul, Jean", "Squifflet, Jean Paul", []),
        ("Northfield, Alex Westlake", "Westlake, Alex D", ["Westlake, Alex D"]),
        (
            "Riverside Meadows, Alex Brookfield Cedar",
            "Cedar Brookfield, Alex",
            ["Cedar Brookfield, Alex"],
        ),
    ],
)
def test_p3_fuzzy_matches_account_for_candidate_surname(
    researcher_name: str,
    author_name: str,
    expected: list[str],
) -> None:
    """Verify P3 accepts explained surname shifts and rejects unexplained surnames.

    :param researcher_name: Researcher name in surname-first format.
    :param author_name: Candidate name in surname-first format.
    :param expected: Expected P3 candidate names.
    """
    authors = pd.DataFrame({"name": [author_name]})

    assert find_fuzzy_matches(researcher_name, authors, "name") == expected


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


@pytest.mark.parametrize("enable_aliases", [False, True])
@pytest.mark.parametrize(
    ("researcher_name", "author_name", "expected"),
    [
        ("river, cornelia", "river, reinhold c", False),
        ("hill, luisa", "hill, matthias l", False),
        ("valley, sandra", "valley, andrea s", False),
        ("forest, rene", "forest, renate r", False),
        ("island, liana", "island, ioana l", False),
        ("coraca huber, debora cristina", "huber, debora coraca", True),
        ("piralic spitzl, sanela", "spitzl, s piralic", True),
        ("navarrete, jorge frias", "frias navarrete, jorge eduardo", True),
        ("buhler paschen, silke", "paschen, s buhler", True),
        ("ionita schrittwieser, codrina", "schrittwieser, c ionita", True),
        ("mohebbi, mohammadreza", "mohebbi, mohammad reza", True),
        ("wu, hsiang yun", "wu, hsiangyun", True),
        ("wozniak, pawel w", "wozniak, paweł w", True),
        ("guo, kangli", "guo, kang li", True),
    ],
)
def test_compound_name_merge_checks_full_given_names(
    researcher_name: str,
    author_name: str,
    expected: bool,
    enable_aliases: bool,
) -> None:
    """Check compound matching for conflicts, initials, and spelling variants.

    :param researcher_name: Researcher name in surname-first form.
    :param author_name: Candidate author name in surname-first form.
    :param expected: Whether the candidate should be accepted.
    :param enable_aliases: Whether configured given-name aliases are enabled.
    """
    researcher_surname, researcher_given = researcher_name.split(",", maxsplit=1)
    author_surname, author_given = author_name.split(",", maxsplit=1)
    normalized_researcher = (
        f"{normalize_person_name(researcher_surname)}, "
        f"{normalize_person_name(researcher_given)}"
    )
    normalized_author = (
        f"{normalize_person_name(author_surname)}, {normalize_person_name(author_given)}"
    )
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [normalized_researcher]})
    authors = pd.DataFrame({AUTHOR_ID: [10], AUTHOR_NAME: [normalized_author]})

    matches = simple_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    )

    assert (not matches.empty) is expected


@pytest.mark.parametrize(
    ("enable_aliases", "expected"),
    [(False, False), (True, True)],
)
def test_compound_name_merge_preserves_explicit_given_name_aliases(
    enable_aliases: bool,
    expected: bool,
) -> None:
    """Retain the existing opt-in behavior for explicit given-name aliases."""
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: ["smith, gertrude"]})
    authors = pd.DataFrame({AUTHOR_ID: [10], AUTHOR_NAME: ["smith, gerti"]})

    matches = compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    )

    assert (not matches.empty) is expected


@pytest.mark.parametrize("enable_aliases", [False, True])
@pytest.mark.parametrize(
    ("researcher_name", "author_name", "raw_given_name"),
    [
        ("northfield, alex brandon", "northfield, a br", "A. Br"),
        ("westmere, jordan morgan", "westmere, and j m", "And J.M."),
    ],
)
def test_compound_name_merge_accepts_positional_initial_metadata_patterns(
    researcher_name: str,
    author_name: str,
    raw_given_name: str,
    enable_aliases: bool,
) -> None:
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame(
        {
            AUTHOR_ID: [10],
            AUTHOR_NAME: [author_name],
            GIVEN_NAME: [raw_given_name],
        }
    )

    matches = compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    )

    assert not matches.empty


@pytest.mark.parametrize(
    ("researcher_name", "author_name", "raw_given_name"),
    [
        ("northfield, alex brandon", "northfield, br a", "Br A."),
        ("northfield, alex brandon", "northfield, a x", "A. X."),
        ("northfield, alex brandon", "northfield, a br", "A Br"),
        ("westmere, jordan morgan", "westmere, and j x", "And J. X."),
        ("westmere, jordan morgan", "westmere, and j", "And J."),
        (
            "melenk, jens markus",
            "gebhardt und melenk, and j m",
            "And J. M.",
        ),
    ],
)
@pytest.mark.parametrize("enable_aliases", [False, True])
def test_compound_name_merge_rejects_unsafe_initial_metadata_patterns(
    researcher_name: str,
    author_name: str,
    raw_given_name: str,
    enable_aliases: bool,
) -> None:
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame(
        {
            AUTHOR_ID: [10],
            AUTHOR_NAME: [author_name],
            GIVEN_NAME: [raw_given_name],
        }
    )

    assert compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    ).empty


@pytest.mark.parametrize("enable_aliases", [False, True])
@pytest.mark.parametrize(
    ("researcher_name", "author_name", "raw_given_name"),
    [
        ("qorven, avelin", "avelin qorven, and", "and"),
        ("velthas, avelin torven", "avelin torven velthas, wien", "wien"),
        (
            "qorven ridge, avelin torven",
            "avelin torven qorven ridge, und",
            "und",
        ),
        ("northfield, alex-brandon", "alex brandon northfield, and", "and"),
    ],
)
def test_compound_name_merge_accepts_exact_full_name_surname_metadata(
    researcher_name: str,
    author_name: str,
    raw_given_name: str,
    enable_aliases: bool,
) -> None:
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame(
        {
            AUTHOR_ID: [10],
            AUTHOR_NAME: [author_name],
            GIVEN_NAME: [raw_given_name],
        }
    )

    assert not compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    ).empty


@pytest.mark.parametrize("enable_aliases", [False, True])
@pytest.mark.parametrize(
    ("researcher_name", "author_name", "raw_given_name"),
    [
        ("qorven, avelin", "avelin qorven, and extra", "and extra"),
        ("qorven, avelin", "avelin qorven meadow, and", "and"),
        ("qorven, avelin", "qorven avelin, and", "and"),
        ("qorven, avelin", "avelin qorven, maria", "maria"),
        ("qorven, avelin", "other, avelin qorven and", "avelin qorven and"),
    ],
)
def test_compound_name_merge_rejects_inexact_full_name_surname_metadata(
    researcher_name: str,
    author_name: str,
    raw_given_name: str,
    enable_aliases: bool,
) -> None:
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame(
        {
            AUTHOR_ID: [10],
            AUTHOR_NAME: [author_name],
            GIVEN_NAME: [raw_given_name],
        }
    )

    assert compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    ).empty


@pytest.mark.parametrize("enable_aliases", [False, True])
def test_compound_name_merge_does_not_strip_academic_title_tokens(
    enable_aliases: bool,
) -> None:
    """Do not treat an academic-title-like token as a generally removable alias."""
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: ["qorven, avelin"]})
    authors = pd.DataFrame(
        {
            AUTHOR_ID: [10],
            AUTHOR_NAME: ["qorven, md a"],
            GIVEN_NAME: ["Md A"],
        }
    )

    assert compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    ).empty


@pytest.mark.parametrize("enable_aliases", [False, True])
@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("northfield, alex", "northfield, alexa"),
        ("southmere, maya", "southmere, mayer"),
        ("westlake, joanne", "westlake, joann"),
        ("eastfield, julian", "eastfield, julia"),
        ("pine, daniel", "pine, daniela"),
        ("cedar, daniela", "cedar, daniel"),
        ("brook, martina", "brook, martin"),
        ("meadow, johanna", "meadow, johann"),
        ("river, cornelia", "river, reinhold c"),
        ("hill, luisa", "hill, matthias l"),
        ("valley, sandra", "valley, andrea s"),
        ("forest, rene", "forest, renate r"),
        ("island, liana", "island, ioana l"),
        ("northfield, alex", "otherfield, northfield alex"),
        ("westlake, jordan taylor", "jordan, taylor"),
        ("pine ridge, alex morgan", "morgan, alex c"),
        ("cedar, jordan morgan", "qorven, jordan c"),
        ("northfield, alex", "cedar and alex northfield, bea"),
        ("westmere, jordan", "jordan westmere, gunther gastl"),
        ("eastfield, alex", "alex eastfield, menghuai wu"),
    ],
)
def test_compound_match_preserves_protected_negative_pairs(
    left: str,
    right: str,
    enable_aliases: bool,
) -> None:
    assert not compound_match(
        left,
        right,
        enable_given_name_aliases=enable_aliases,
    )
    assert not compound_match(
        right,
        left,
        enable_given_name_aliases=enable_aliases,
    )


@pytest.mark.parametrize("enable_aliases", [False, True])
@pytest.mark.parametrize(
    ("researcher_name", "author_name"),
    [
        ("Northfield, Alex", "Bernadette, Northfield Alex"),
        ("Westmere, Jordan", "Johann, Westmere Jordan"),
    ],
)
def test_compound_name_merge_accepts_supported_p4_component_shift(
    researcher_name: str,
    author_name: str,
    enable_aliases: bool,
) -> None:
    """Accept exact role-supported component shifts through the production P4 merge."""
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame({AUTHOR_ID: [10], AUTHOR_NAME: [author_name]})

    matches = compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    )

    assert not matches.empty


@pytest.mark.parametrize(
    ("researcher_name", "author_name", "raw_given_name", "expected"),
    [
        ("Northfield, Alex", "Graz, Alex Northfield", "Alex Northfield", True),
        ("Northfield, Alex", "And, Alex Northfield", "Alex Northfield", True),
        ("Northfield, Alex", "Graz, Alex", "Alex", False),
        ("Northfield, Alex", "Graz, Alex Northfield River", "Alex Northfield River", False),
        ("Northfield, Alex", "Graz, Jordan Northfield", "Jordan Northfield", False),
        ("Northfield, Alex", "Graz, Northfield Alex", "Northfield Alex", False),
        ("Northfield, Alex", "Alex, Graz Northfield", "Graz Northfield", False),
        ("Northfield, Alex", "Vienna, Alex Northfield", "Alex Northfield", False),
    ],
)
def test_p4_metadata_surname_artifacts_require_complete_ordered_names(
    researcher_name: str,
    author_name: str,
    raw_given_name: str,
    expected: bool,
) -> None:
    """Verify exact name reconstruction for the restricted metadata artifact rule."""
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame(
        {
            AUTHOR_ID: [10],
            AUTHOR_NAME: [author_name],
            GIVEN_NAME: [raw_given_name],
        }
    )

    assert (not compound_name_merge(researchers, authors).empty) is expected


@pytest.mark.parametrize(
    ("researcher_name", "author_name", "expected"),
    [
        ("Raven Willow, Ava Stone", "Stone Ravenwillow, Ava", True),
        ("Raven Willow, Ava Stone", "Stone Ravenfield, Ava", False),
        ("Raven Willow, Ava Stone", "Stone Ravenwillow, Eva", False),
        ("Raven Willow, Ava Stone", "Other Ravenwillow, Ava", False),
        ("Barnfield Willow, Alex", "Bamfield Willow, Alex", True),
        ("Barnfield Willow, Alex", "Bamfield Other, Alex", False),
        ("Barnfield Willow, Alex", "Bamfield Willow, Alec", False),
        ("van de Northfield, Alex", "van den Northfield, Alex", True),
        ("van de Northfield, Alex", "van den Other, Alex", False),
        ("van de Northfield, Alex", "van den Northfield, Arlo", False),
    ],
)
def test_p4_constrained_surname_variants_require_complete_alignment(
    researcher_name: str,
    author_name: str,
    expected: bool,
) -> None:
    """Verify only the approved fused, transcription, and particle variants."""
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame({AUTHOR_ID: [10], AUTHOR_NAME: [author_name]})

    assert (not compound_name_merge(researchers, authors).empty) is expected


@pytest.mark.parametrize(
    ("researcher_name", "author_name", "aliases", "expected"),
    [
        ("Northfield, Ava Bella", "Northfield, Bella Ava", False, True),
        ("Northfield, Gertrude", "Northfield, Gerti", True, True),
        ("Northfield, Alex", "Northfield, A.", False, True),
        ("Northfield, Ava", "Northfield, Dana Ava", False, False),
        ("Northfield, Bella", "Northfield, Carla Bella", False, False),
        ("Northfield, Dana Alex", "Northfield, Alex", False, False),
        ("Northfield, Ava Bella", "Northfield, Carla", False, False),
    ],
)
def test_p4_given_name_alignment_blocks_partial_overlap(
    researcher_name: str,
    author_name: str,
    aliases: bool,
    expected: bool,
) -> None:
    """Prevent a matching middle name from overriding a conflicting first name."""
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame({AUTHOR_ID: [10], AUTHOR_NAME: [author_name]})

    matches = compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=aliases,
    )
    assert (not matches.empty) is expected


@pytest.mark.parametrize(
    ("researcher_name", "author_name"),
    [
        ("Paul, Jean", "Vernant, Jean Paul"),
        ("Paul, Jean", "Squifflet, Jean Paul"),
        ("Northfield, Ava", "Northfield, Jordan A"),
        ("Westlake, Bella", "Westlake, Carla B"),
        ("Eastfield, Dana", "Eastfield, Erica D"),
        ("Southmere, Alex", "Southmere, Casey A"),
        ("Brookfield, Jordan", "Brookfield, Riley J"),
        ("Northfield, Alex", "Zagar, Northfield Alex"),
        ("Windmere, Alex Morgan", "Morgan, Alex"),
        ("Northfield, Alex Morgan", "Morgan, Alex C"),
    ],
)
def test_p4_protected_false_positives_remain_rejected(
    researcher_name: str,
    author_name: str,
) -> None:
    """Keep established false-positive name pairs out of the P4 merge."""
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame({AUTHOR_ID: [10], AUTHOR_NAME: [author_name]})

    assert compound_name_merge(researchers, authors).empty


@pytest.mark.parametrize("enable_aliases", [False, True])
@pytest.mark.parametrize(
    ("researcher_name", "author_name"),
    [
        ("Northfield, Alex", "Strobl, Northfield Alex"),
        ("Northfield, Alex", "Koppen, Northfield Alex"),
        ("Northfield, Alex", "Raindl, Northfield Alex"),
        ("Northfield, Alex", "Müller, Northfield Alex"),
        ("Northfield, Alex", "Roth, Northfield Alex"),
        ("Northfield, Alex", "Zagar, Northfield Alex"),
        ("Northfield, Alex", "Bernadette, Alex Northfield"),
        ("Northfield, Alex", "Bernadette, Northfieldish Alex"),
        ("Northfield, Alex", "Bernadette, Northfield A"),
        ("Northfield, Alex Maria", "Bernadette, Northfield Alex Helena"),
        ("Northfield, Teresa", "Bernadette, Northfield Maria"),
        ("Northfield, Alex", "Bernadette, Otherfield Alex"),
    ],
)
def test_compound_name_merge_rejects_unsupported_p4_component_shift(
    researcher_name: str,
    author_name: str,
    enable_aliases: bool,
) -> None:
    """Reject unknown roles, partial or out-of-order alignment, and conflicts."""
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame({AUTHOR_ID: [10], AUTHOR_NAME: [author_name]})

    matches = compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    )

    assert matches.empty


@pytest.mark.parametrize("enable_aliases", [False, True])
@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("Northfield, Alex", "Alex Northfield, G", True),
        ("Northfield, Alex", "Alex Northfield, Gordon", False),
        ("Northfield, Westlake", "Westlake Northfield, Jordan", False),
        ("Northfield, Diana Westlake", "Westlake Northfield, C", False),
        ("Gruber, Andreas", "Gruber, Michael A", False),
        ("Niederle, Bruno", "Niederle, Martin B", False),
    ],
)
def test_compound_match_realigns_edge_given_name_without_weakening_conflicts(
    left: str,
    right: str,
    expected: bool,
    enable_aliases: bool,
) -> None:
    """Keep edge realignment constrained by surname and full-name evidence."""
    assert compound_match(left, right, enable_given_name_aliases=enable_aliases) is expected
    assert compound_match(right, left, enable_given_name_aliases=enable_aliases) is expected


@pytest.mark.parametrize("enable_aliases", [False, True])
def test_compound_name_merge_uses_documented_full_name_variant(
    enable_aliases: bool,
) -> None:
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: ["rosenmayr, agathe"]})
    authors = pd.DataFrame(
        {
            AUTHOR_ID: [10],
            AUTHOR_NAME: ["rosenmayr, a hajek"],
            NAME_VARIANTS: ['[{"surname":"rosenmayr","given_name":"Agathe Hajek","doc_count":13}]'],
        }
    )

    matches = compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    )

    assert len(matches) == 1


@pytest.mark.parametrize(
    ("researcher_name", "variant_given_name"),
    [
        ("gruber, andreas", "Michael Andreas"),
        ("gruber, andreas", "M. Andreas"),
        ("mayer, christoph", "Christopher C."),
        ("niederle, bruno", "Martin Bruno"),
    ],
)
@pytest.mark.parametrize("enable_aliases", [False, True])
def test_compound_name_merge_does_not_use_middle_name_as_first_name(
    researcher_name: str,
    variant_given_name: str,
    enable_aliases: bool,
) -> None:
    surname = researcher_name.split(",", maxsplit=1)[0]
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame(
        {
            AUTHOR_ID: [10],
            AUTHOR_NAME: [f"{surname}, unrelated"],
            NAME_VARIANTS: [f'[{{"surname":"{surname}","given_name":"{variant_given_name}"}}]'],
        }
    )

    matches = compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    )

    assert matches.empty


@pytest.mark.parametrize("enable_aliases", [False, True])
@pytest.mark.parametrize(
    ("researcher_name", "primary_given", "variant_given"),
    [
        ("gruber, andreas", "Michael A", "Michael Andreas"),
        ("niederle, bruno", "Martin B", "Martin Bruno"),
        ("mayer, christoph", "Christopher C", "Christopher C"),
        ("northfield, john", "Peter", "John Peter"),
    ],
)
def test_compound_name_merge_rejects_variant_conflicting_with_primary_first_name(
    researcher_name: str,
    primary_given: str,
    variant_given: str,
    enable_aliases: bool,
) -> None:
    surname = researcher_name.split(",", maxsplit=1)[0]
    researchers = pd.DataFrame({RESEARCHER_ID: [1], RESEARCHER_NAME: [researcher_name]})
    authors = pd.DataFrame(
        {
            AUTHOR_ID: [10],
            AUTHOR_NAME: [f"{surname}, {primary_given}"],
            NAME_VARIANTS: [f'[{{"surname":"{surname}","given_name":"{variant_given}"}}]'],
        }
    )

    matches = compound_name_merge(
        researchers,
        authors,
        enable_given_name_aliases=enable_aliases,
    )

    assert matches.empty


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (
            "northfield, eleonora hendrika gertruda",
            "northfield, ellen h g",
            True,
        ),
        ("northfield, ilse christine", "northfield, ille c", True),
        ("northfield, christopher anthony", "northfield, chris a", True),
        ("northfield, johana genest", "northfield, johanna g", True),
        ("northfield, emeric alexander", "northfield, emery a", True),
        ("northfield, wolf dietrich", "northfield, dieter w", True),
        ("northfield, a min", "northfield, amin", True),
        ("northfield, helfried", "northfield, hellfried h", True),
        ("northfield, jakub tomasz", "northfield, j akub", True),
        ("northfield, johann peter", "northfield, hans p", True),
        ("northfield, helmut", "northfield, helmuth", True),
        ("northfield, philip", "northfield, philipp", True),
        ("northfield, susanna", "northfield, susanne", True),
        ("northfield, sophie", "northfield, sophia", True),
        ("northfield, leah maria", "northfield, marie l", True),
        ("northfield, maria", "northfield, marie", False),
        ("northfield, elena maria", "northfield, marie j", False),
        ("northfield, andrea", "northfield, andreas", False),
        ("northfield, maria", "northfield, mario", False),
        ("northfield, christiane", "northfield, christian", False),
        ("northfield, julian", "northfield, julia", False),
        ("northfield, daniel", "northfield, daniela", False),
        ("northfield, daniela", "northfield, daniel", False),
        ("northfield, martina", "northfield, martin", False),
        ("northfield, johanna", "northfield, johann", False),
        ("northfield, cornelia", "northfield, reinhold c", False),
        ("northfield, luisa", "northfield, matthias l", False),
        ("northfield, sandra", "northfield, andrea s", False),
        ("northfield, rene", "northfield, renate r", False),
        ("northfield, liana", "northfield, ioana l", False),
    ],
)
@pytest.mark.parametrize("enable_aliases", [False, True])
def test_compound_match_p4_variants_are_symmetric_and_conservative(
    left: str, right: str, expected: bool, enable_aliases: bool
) -> None:
    """Check P4 variants and conflicts symmetrically under both alias settings.

    :param left: First synthetic surname-first name.
    :param right: Second synthetic surname-first name.
    :param expected: Whether the candidate names are compatible.
    :param enable_aliases: Whether configured aliases are enabled.
    """
    assert compound_match(left, right, enable_given_name_aliases=enable_aliases) is expected
    assert compound_match(right, left, enable_given_name_aliases=enable_aliases) is expected


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("northfield, abcdef", "northfield, abxcdef"),
        ("northfield, abcd", "northfield, abxd"),
    ],
)
def test_compound_match_allows_supported_internal_single_character_edits(
    left: str, right: str
) -> None:
    """Allow one internal insertion, deletion, or substitution with surname support."""
    assert compound_match(left, right)
    assert compound_match(right, left)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("northfield, abcd", "northfield, abcde"),
        ("northfield, abcde", "northfield, abcd"),
        ("northfield, abcde", "northfield, abcdf"),
    ],
)
def test_compound_match_rejects_terminal_single_character_edits(left: str, right: str) -> None:
    """Reject generic name matches when the only edit is at the final character."""
    assert not compound_match(left, right)
    assert not compound_match(right, left)


@pytest.mark.parametrize(
    ("enable_aliases", "expected"),
    [(False, False), (True, True)],
)
def test_compound_match_applies_existing_aliases_only_when_enabled(
    enable_aliases: bool, expected: bool
) -> None:
    """Keep the existing configured alias behavior symmetric in P4."""
    left, right = "northfield, gertrude", "northfield, gerti"
    assert compound_match(left, right, enable_given_name_aliases=enable_aliases) is expected
    assert compound_match(right, left, enable_given_name_aliases=enable_aliases) is expected


@pytest.mark.parametrize(
    ("enable_aliases", "expected"),
    [(False, False), (True, True)],
)
def test_compound_match_applies_fused_name_expansion_only_when_enabled(
    enable_aliases: bool, expected: bool
) -> None:
    """Exercise the configured fused-name prefix and suffix expansion."""
    left, right = "northfield, mariacarmen", "northfield, maria"
    assert compound_match(left, right, enable_given_name_aliases=enable_aliases) is expected
    assert compound_match(right, left, enable_given_name_aliases=enable_aliases) is expected


def test_explicit_alias_can_match_even_when_only_edit_is_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit configured alias takes precedence over generic edit limits."""
    monkeypatch.setitem(name_utils._GIVEN_NAME_ALIASES, "invented", {"invente"})
    monkeypatch.setitem(name_utils._GIVEN_NAME_ALIASES, "invente", {"invented"})

    left, right = "northfield, invented", "northfield, invente"
    assert not compound_match(left, right)
    assert compound_match(left, right, enable_given_name_aliases=True)
    assert compound_match(right, left, enable_given_name_aliases=True)


def test_p4_spelling_tolerance_does_not_change_shared_given_name_rules() -> None:
    """Keep P4-only spelling tolerance out of shared disambiguation semantics."""
    assert not given_name_compatible("northfield", "northfiel")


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
