# Copyright © 2026 TU Wien

"""Scientific evidence preparation at the disambiguation boundary."""

import pandas as pd

from acib.name_disambiguation.service import extract_inferred_parent_asjc_codes
from acib.name_disambiguation.workflow import prepare_scoring_author_frame


def test_scoring_projection_matches_source_without_mutating_matcher_metadata() -> None:
    """Keep preserved metadata out of scoring unless the source used it."""
    matching = pd.DataFrame(
        [
            {
                "sc_id": 1,
                "priority": 1,
                "person_email": "matched@example.org",
                "orcid": "0000-0001-2345-6789",
                "inferred_asjc_codes": "[]",
                "organization": "Wirtschaft",
            },
            {
                "sc_id": 2,
                "priority": 0,
                "person_email": "known@example.org",
                "orcid": "0000-0002-3456-7890",
                "inferred_asjc_codes": "1700",
                "inferred_asjc_labels": "Computer Science",
                "inferred_asjc_parent_codes": "1700",
                "inferred_asjc_parent_codes_json": "[1700]",
                "organization": "Wirtschaft",
            },
        ]
    )
    original = matching.copy(deep=True)

    evidence = prepare_scoring_author_frame(matching)

    assert evidence["person_email"].tolist() == ["", "known@example.org"]
    assert evidence["orcid"].tolist() == ["", ""]
    assert evidence["inferred_asjc_codes"].tolist() == ["1400", "1400"]
    assert evidence.loc[1, "inferred_asjc_labels"] == "Business, Management and Accounting"
    assert extract_inferred_parent_asjc_codes(evidence) == {1400}
    pd.testing.assert_frame_equal(matching, original)


def test_no_organization_does_not_restore_imported_asjc_evidence() -> None:
    """Keep Scopus evidence but discard researcher ASJC values without a source label."""
    matching = pd.DataFrame(
        {
            "inferred_asjc_codes": ["1700"],
            "inferred_asjc_codes_json": ["[1700]"],
            "inferred_asjc_parent_codes": ["1700"],
            "has_inferred_asjc": [True],
            "subject_areas": ['[{"code": 1700}]'],
        }
    )

    evidence = prepare_scoring_author_frame(matching)

    assert evidence["inferred_asjc_codes"].tolist() == [""]
    assert evidence["inferred_asjc_labels"].tolist() == [""]
    assert extract_inferred_parent_asjc_codes(evidence) == set()
    assert "inferred_asjc_codes_json" not in evidence
    assert "has_inferred_asjc" not in evidence
    assert evidence["subject_areas"].tolist() == matching["subject_areas"].tolist()


def test_single_cluster_audit_codes_enter_disambiguation_without_replacing_scopus_codes() -> None:
    """Recompute scoped staff codes while retaining candidate publication evidence."""
    matching = pd.DataFrame(
        {
            "sc_id": [101, 102],
            "university_name": ["TU Wien", "Example University"],
            "organization": ["Research Unit of Building Materials"] * 2,
            "inferred_asjc_codes": ["3200", "3200"],
            "subject_areas": ['[{"code": 2215}]', '[{"code": 1600}]'],
        }
    )
    original = matching.copy(deep=True)

    evidence = prepare_scoring_author_frame(matching)

    assert evidence["inferred_asjc_codes"].tolist() == ["2215,2500", ""]
    assert extract_inferred_parent_asjc_codes(evidence) == {2200, 2500}
    assert evidence["subject_areas"].tolist() == matching["subject_areas"].tolist()
    pd.testing.assert_frame_equal(matching, original)
