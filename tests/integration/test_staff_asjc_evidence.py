# Copyright © 2026 TU Wien

"""Verify current staff subject evidence at the disambiguation input boundary."""

import json

import pandas as pd
import pytest

from acib.name_disambiguation.workflow import prepare_scoring_author_frame


@pytest.mark.parametrize(
    ("institution", "kind", "labels", "expected"),
    [
        (
            "Uni Klagenfurt",
            "ordered",
            [["Fakultät für Technische Wissenschaften", "Institut für Informatikdidaktik"]],
            "1700,3304",
        ),
        (
            "Uni Innsbruck",
            "ordered",
            [["Fakultät für Betriebswirtschaft", "Institut für Banken und Finanzen"]],
            "2003",
        ),
        (
            "TU Wien",
            "ordered",
            [
                ["Service Unit of ENROL DP"],
                ["Faculty of Technical Chemistry", "Research Group for Bioprocess Technology"],
                [
                    "Faculty of Technical Chemistry",
                    "Research Group for Integrated Bioprocess Development",
                ],
            ],
            "1305,1502",
        ),
        (
            "TU Graz",
            "unordered",
            [["Senat", "Field of Expertise : Mobility & Production", "Institut für Mechanik"]],
            "2206,2210,2611",
        ),
        (
            "FH Sankt Poelten",
            "ordered",
            [
                [
                    "Fakultät für Gesundheit und Soziales",
                    "Ilse Arlt Institut für Soziale Inklusionsforschung",
                ],
                ["Fakultät für Gesundheit und Soziales", "Department Soziales"],
                [
                    "Fakultät für Gesundheit und Soziales",
                    "Center for Digital Health and Social Innovation",
                ],
                ["Fakultät für Technik und Wirtschaft", "Center for Sustainable Mobility"],
            ],
            "1706,1803,2718,3300,3306,3312,3313",
        ),
        (
            "Campus02",
            "unordered",
            [["Zentrum für Hochschuldidaktik", "Department Innovationsmanagement"]],
            "1405,1408,3304",
        ),
        (
            "FH Technikum Wien",
            "ordered",
            [["Life Science Engineering", "Chemical Engineering & Ecotoxicology"]],
            "1300,1500,2307",
        ),
        (
            "Example University",
            "ordered",
            [["Life Science Engineering", "Chemical Engineering and Ecotoxicology"]],
            "1500,2307",
        ),
        (
            "FH Technikum Wien",
            "ordered",
            [["Life Science Engineering", "Chemical Engineering & Ecotoxicology", "Dean's Office"]],
            "",
        ),
        (
            "Example University",
            "ordered",
            [
                ["Faculty of Informatics", "Studium Generale"],
                ["Faculty of Informatics"],
                ["Faculty of Informatics", "Health Economics"],
            ],
            "1700,2000,2002,2719",
        ),
    ],
)
def test_scoring_input_recomputes_codes_from_all_staff_branch_leaves(
    institution: str, kind: str, labels: list[list[str]], expected: str
) -> None:
    """Recompute evidence without mutating the matching artifact or honoring cached codes."""
    affiliation = json.dumps([{"type": kind, "value": path} for path in labels])
    matching = pd.DataFrame(
        {
            "organization": [affiliation],
            "university_name": [institution],
            "inferred_asjc_codes": ["9999"],
        }
    )
    scoring = prepare_scoring_author_frame(matching)
    assert scoring["inferred_asjc_codes"].tolist() == [expected]
    assert matching["inferred_asjc_codes"].tolist() == ["9999"]
    assert scoring["organization"].tolist() == [affiliation]
