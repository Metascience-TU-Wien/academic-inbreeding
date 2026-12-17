# Copyright © 2026 TU Wien

"""Check the scoring contract for a corroborated surname field shift."""

import pytest

from acib.constants import GIVEN_NAME_PREFERRED, RESEARCHER_ID, SURNAME_PREFERRED
from acib.name_disambiguation.parsing import author_from_row
from acib.name_disambiguation.scoring.pairs import score_pair
from acib.name_matching.constants import RESEARCHER_GIVEN_NAME, RESEARCHER_SURNAME

_ALIGNMENT = "preferred_surname_field_alignment"
_INITIALS_CONFLICT = "initials_conflict"
_FULL_CONFLICT = "preferred_given_name_conflict"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("reference", "crossed_given", "staff_given", "aligns", "bonus"),
    [
        ("Tavian Edrin", "Farnvick T.", "Tavian Edrin", True, 5.0),
        ("Tavian Edrin", "Farnvick O.", "Tavian Edrin", False, 0.0),
        ("Tavian Edrin", "Farnvick Taviel", "Tavian Edrin", False, 0.0),
        ("Tavian Edrin", "Farnvick T. O.", "Tavian Edrin", False, 0.0),
        ("Tavian Edrin", "Farnvick T.", "", False, 0.0),
        ("Tavian Edrin", "Farnvick T.", "Orel Edrin", False, 0.0),
        ("Tavian Trelor Edrin", "Farnvick T. T.", "Tavian Trelor Edrin", False, 0.0),
        ("Tavian Orel Edrin", "Farnvick T. O.", "Tavian Orel Edrin", True, 0.0),
    ],
)
def test_crossed_fields_preserve_all_name_tokens_and_only_score_two_aligned_initials(
    reverse: bool,
    reference: str,
    crossed_given: str,
    staff_given: str,
    aligns: bool,
    bonus: float,
) -> None:
    """Require a complete staff-supported assignment before replacing the conflict."""
    first = author_from_row(
        {
            "author_id": "71",
            RESEARCHER_ID: "61",
            "surname": "Farnvick",
            "given_name": reference,
            SURNAME_PREFERRED: "Farnvick",
            GIVEN_NAME_PREFERRED: reference,
            RESEARCHER_SURNAME: "Farnvick",
            RESEARCHER_GIVEN_NAME: staff_given,
        }
    )
    second = author_from_row(
        {
            "author_id": "72",
            RESEARCHER_ID: "61",
            "surname": "Edrin",
            "given_name": crossed_given,
            SURNAME_PREFERRED: "Edrin",
            GIVEN_NAME_PREFERRED: crossed_given,
        }
    )
    result = score_pair(second, first) if reverse else score_pair(first, second)
    weights = {c.label: c.weight for c in result.components}
    assert (_ALIGNMENT in weights) is aligns
    assert (_FULL_CONFLICT in weights) is not aligns
    assert {label: weight for label, weight in weights.items() if weight > 0} == (
        {"shared_initials_2": bonus} if bonus else {}
    )


def test_crossed_fields_do_not_stack_initials_on_a_scored_given_name() -> None:
    """Keep the original first-name bonus if it already accounts for the match."""
    staff = {
        RESEARCHER_ID: "61",
        RESEARCHER_SURNAME: "Bernhard",
        RESEARCHER_GIVEN_NAME: "Tavian Bernd",
    }
    first = author_from_row(
        {
            **staff,
            "author_id": "71",
            SURNAME_PREFERRED: "Bernhard",
            GIVEN_NAME_PREFERRED: "Tavian Bernd",
        }
    )
    second = author_from_row(
        {
            **staff,
            "author_id": "72",
            SURNAME_PREFERRED: "Bernd",
            GIVEN_NAME_PREFERRED: "Bernhard Tavian",
        }
    )
    result = score_pair(first, second)
    assert {c.label: c.weight for c in result.components if c.weight > 0} == {
        "shared_first_name_general": 3.0
    }


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("reference", "crossed_given", "staff_given", "aligns"),
    [
        ("Tavian Elvren", "Farnvick E.", "Tavian", True),
        ("Tavian Elvren", "Farnvick Elvren", "Tavian", True),
        ("Tavian Elvren", "Farnvick K.", "Tavian", False),
        ("Tavian Elvren", "Farnvick Edrin", "Tavian", False),
        ("Tavian Elvren", "Farnvick E. K.", "Tavian", False),
        ("Tavian Elvren Edrin", "Farnvick E. E.", "Tavian", False),
        ("Tavian Elvren", "Farnvick E.", "Elvren", False),
        ("Tavian Elvren", "Farnvick E.", "", False),
    ],
)
def test_crossed_fields_with_staff_prefix_only_remove_the_false_conflict(
    reverse: bool, reference: str, crossed_given: str, staff_given: str, aligns: bool
) -> None:
    """Use unique additional preferred tokens for conflict scoring without a bonus."""
    first = author_from_row(
        {
            "author_id": "71",
            RESEARCHER_ID: "61",
            "surname": "Farnvick",
            "given_name": reference,
            SURNAME_PREFERRED: "Farnvick",
            GIVEN_NAME_PREFERRED: reference,
            RESEARCHER_SURNAME: "Farnvick",
            RESEARCHER_GIVEN_NAME: staff_given,
        }
    )
    second = author_from_row(
        {
            "author_id": "72",
            RESEARCHER_ID: "61",
            "surname": "Tavian",
            "given_name": crossed_given,
            SURNAME_PREFERRED: "Tavian",
            GIVEN_NAME_PREFERRED: crossed_given,
        }
    )

    result = score_pair(second, first) if reverse else score_pair(first, second)

    weights = {c.label: c.weight for c in result.components}
    assert (_ALIGNMENT in weights) is aligns
    assert weights.get(_FULL_CONFLICT) == (None if aligns else -15.0)
    assert not any(weight > 0.0 for weight in weights.values())


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("staff_surname", "staff_given", "witness_batch", "expected_source"),
    [
        ("Dravell Farnvick", "Tavian", "", "staff fields"),
        ("Farnvick-Dravell", "Tavian", "61", "staff fields"),
        ("", "", "61", "profile(s): 3"),
        ("Dravell Farnvick", "", "61", "profile(s): 3"),
        ("", "Tavian", "", ""),
        ("", "", "62", ""),
        ("Farnvick", "Tavian", "61", ""),
        ("Dravell Farnvick", "Tavian Dravell", "61", ""),
    ],
)
def test_shift_requires_staff_or_same_batch_witness_without_contradiction(
    reverse: bool,
    staff_surname: str,
    staff_given: str,
    witness_batch: str,
    expected_source: str,
) -> None:
    """Keep the original penalty unless the proposed field assignment is corroborated."""
    first = author_from_row(
        {
            "author_id": "1",
            RESEARCHER_ID: "61",
            SURNAME_PREFERRED: "Farnvick",
            GIVEN_NAME_PREFERRED: "Tavian Dravell",
            RESEARCHER_SURNAME: staff_surname,
            RESEARCHER_GIVEN_NAME: staff_given,
        }
    )
    second = author_from_row(
        {
            "author_id": "2",
            RESEARCHER_ID: "61",
            SURNAME_PREFERRED: "Dravell",
            GIVEN_NAME_PREFERRED: "Tavian O.",
        }
    )
    witness = author_from_row(
        {
            "author_id": "3",
            RESEARCHER_ID: witness_batch,
            SURNAME_PREFERRED: "Dravell-Farnvick",
            GIVEN_NAME_PREFERRED: "Tavian",
        }
    )
    if reverse:
        first, second = second, first
    result = score_pair(first, second, surname_witnesses=(witness,))
    weights = {c.label: c.weight for c in result.components}
    assert {label: weight for label, weight in weights.items() if weight > 0} == {
        "shared_first_name_general": 3.0
    }
    if expected_source:
        diagnostic = next(c for c in result.components if c.label == _ALIGNMENT)
        assert diagnostic.weight == 0.0
        assert "dravell" in diagnostic.reason and expected_source in diagnostic.reason
        assert _INITIALS_CONFLICT not in weights
        assert result.raw_score == 3.0
    else:
        assert _ALIGNMENT not in weights
        assert weights[_INITIALS_CONFLICT] == -10.0
        assert result.raw_score == -7.0


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("first_given", "second_given", "conflict_label", "conflict_weight", "aligned"),
    [
        ("Tavian Edrin Dravell", "Tavian Orel", _FULL_CONFLICT, -15.0, True),
        ("Tavian E. Dravell", "Tavian O.", _INITIALS_CONFLICT, -10.0, True),
        ("Tavian Dravell", "Tavian Orel Farnvick", _FULL_CONFLICT, -15.0, False),
        ("Tavian Dravell Edrin", "Tavian O.", _INITIALS_CONFLICT, -10.0, False),
        ("Tavian Dravell Dravell", "Tavian O.", _INITIALS_CONFLICT, -10.0, False),
        ("Tavian Dravell", "Osvian O.", _FULL_CONFLICT, -15.0, False),
    ],
)
def test_shift_preserves_residual_conflicts_and_rejects_ambiguous_names(
    reverse: bool,
    first_given: str,
    second_given: str,
    conflict_label: str,
    conflict_weight: float,
    aligned: bool,
) -> None:
    """Score only the remaining disagreement when a unique shift is supported."""
    first = author_from_row(
        {
            "author_id": "1",
            SURNAME_PREFERRED: "Farnvick",
            GIVEN_NAME_PREFERRED: first_given,
            RESEARCHER_SURNAME: "Dravell Farnvick",
            RESEARCHER_GIVEN_NAME: "Tavian",
        }
    )
    second = author_from_row(
        {
            "author_id": "2",
            SURNAME_PREFERRED: "Dravell",
            GIVEN_NAME_PREFERRED: second_given,
        }
    )
    if reverse:
        first, second = second, first
    result = score_pair(first, second)
    weights = {c.label: c.weight for c in result.components}
    assert weights[conflict_label] == conflict_weight
    assert (_ALIGNMENT in weights) is aligned
    if conflict_label == _FULL_CONFLICT:
        assert not any(c.weight > 0 for c in result.components)
