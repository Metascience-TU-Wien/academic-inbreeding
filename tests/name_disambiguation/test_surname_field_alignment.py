# Copyright © 2026 TU Wien

"""Check the scoring contract for a corroborated surname field shift."""

import pytest

from acib.constants import GIVEN_NAME_PREFERRED, RESEARCHER_ID, SURNAME_PREFERRED
from acib.name_disambiguation.parsing import author_from_row
from acib.name_disambiguation.scoring import score_pair
from acib.name_matching.constants import RESEARCHER_GIVEN_NAME, RESEARCHER_SURNAME

_ALIGNMENT = "preferred_surname_field_alignment"
_INITIALS_CONFLICT = "initials_conflict"
_FULL_CONFLICT = "preferred_given_name_conflict"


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
