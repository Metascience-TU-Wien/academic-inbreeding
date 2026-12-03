# Copyright © 2026 TU Wien

"""Verify organization evidence added by the professor single-cluster audit."""

import pytest

from acib.common.subjects import map_organization_to_asjc_codes


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Department of Neurophysiology", [1314, 2800]),
        ("Research Group for Thermochemical Process Engineering", [1508]),
        ("Arbeitsgruppe für Ingenieurgeologie", [1909]),
        ("Department of Cardiovascular and Thoracic Surgery", [2705, 2746]),
        ("Klinische Abteilung für Zahnerhaltung, Parodontologie und Zahnersatzkunde", [3500, 3506]),
        ("Universitätsklinik für Zahnerhaltung und Parodontologie", [3506]),
    ],
)
def test_explicit_discipline_adds_supported_codes(label: str, expected: list[int]) -> None:
    """Classify explicit disciplines without depending on institution metadata."""
    assert map_organization_to_asjc_codes(label) == expected


@pytest.mark.parametrize(
    ("university", "unit", "expected"),
    [
        ("TU Wien", "Research Unit of Autonomous Systems", [1702, 2207]),
        ("TU Wien", "Research Unit of Building Materials", [2215, 2500]),
        ("BOKU Wien", "Alpine Naturgefahren", [1904, 2213]),
        ("Uni Innsbruck", "Forschungsinstitut Brenner-Archiv", [1208]),
        (
            "University of Vienna",
            "Institut für Sport- und Bewegungswissenschaft",
            [1314, 2916, 3304, 3312],
        ),
    ],
)
def test_reviewed_unit_evidence_does_not_transfer_to_namesakes(
    university: str, unit: str, expected: list[int]
) -> None:
    """Require the documented institution and the exact observed unit."""
    assert map_organization_to_asjc_codes(unit, university_name=university) == expected
    assert map_organization_to_asjc_codes(unit, university_name="Example University") == []


def test_local_evidence_is_not_inherited_and_independent_affiliations_remain() -> None:
    """Keep local evidence on its own branch and retain other independent evidence."""
    unit = "Research Unit of Building Materials"
    unknown_child = {"type": "ordered", "value": [unit, "Project Coordination"]}
    assert map_organization_to_asjc_codes(unknown_child, university_name="TU Wien") == []

    branches = [
        {"type": "ordered", "value": ["Faculty of Psychology", unit]},
        {"type": "unordered", "value": ["Senat", "Institut für Neurophysiologie"]},
    ]
    assert map_organization_to_asjc_codes(branches, university_name="TU Wien") == [
        1314,
        2215,
        2500,
        2800,
    ]


@pytest.mark.parametrize("organization", [None, "[]", "Rektorat", "Max Perutz Labs 1"])
def test_missing_administrative_and_unverified_organizations_remain_uncoded(
    organization: object,
) -> None:
    """Avoid inventing evidence for unclassified staff affiliations."""
    assert map_organization_to_asjc_codes(organization, university_name="MEDUNI Wien") == []
