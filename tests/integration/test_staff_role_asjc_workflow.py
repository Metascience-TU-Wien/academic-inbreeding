# Copyright © 2026 TU Wien

"""Exercise Staff role evidence through the existing scoring-input mapper."""

import pandas as pd

from acib.name_disambiguation.workflow import prepare_scoring_author_frame


def test_staff_role_codes_are_added_without_changing_original_staff_metadata() -> None:
    """Pass the role evidence to scoring and retain unrelated source fields."""
    staff = pd.DataFrame(
        {
            "organization": ["[]", "Unbenannte Einheit", "Institut für Geschichte"],
            "person_title": ["Prof.", "Mag.", "Prof."],
            "person_role": ["Professor of Computer Science"] * 3,
            "inferred_asjc_codes": ["9999"] * 3,
        }
    )
    result = prepare_scoring_author_frame(staff)
    assert result["inferred_asjc_codes"].tolist() == ["1700", "1700", "1200,1202,1700"]
    assert result["inferred_asjc_labels"].tolist() == [
        "Computer Science",
        "Computer Science",
        "Arts and Humanities;Computer Science",
    ]
    assert staff["inferred_asjc_codes"].tolist() == ["9999"] * 3
    pd.testing.assert_frame_equal(
        result[["organization", "person_title", "person_role"]],
        staff[["organization", "person_title", "person_role"]],
    )


def test_staff_role_evidence_does_not_require_title_or_organization_columns() -> None:
    """Classify a directly supplied Staff role without other metadata columns."""
    staff = pd.DataFrame({"person_role": ["Professor of Computer Science"]})
    result = prepare_scoring_author_frame(staff)
    assert result["inferred_asjc_codes"].tolist() == ["1700"]
