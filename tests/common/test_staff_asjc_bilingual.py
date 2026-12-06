# Copyright © 2026 TU Wien

"""Verify the bounded bilingual Staff ASJC follow-up."""

import pytest

from acib.common.subjects import map_staff_to_asjc_codes


@pytest.mark.parametrize(
    ("university", "path", "expected"),
    [
        (None, ["Institut für Architektur und Landschaft"], [2216, 3305]),
        (None, ["Institute of Architecture and Landscape"], [2216, 3305]),
        (None, ["Research Unit of Landscape Architecture and Landscape Planning"], [2216]),
        (None, ["Institute of Urban Design and Landscape Architecture"], [2216, 3305]),
        (None, ["Research Unit of Urban Design"], [2216, 3305, 3322]),
        (None, ["Institute of Urban Design and Landscape Architecture", "Senat"], []),
        (None, ["Institute for Business Education", "Unbenannte Einheit"], [1400]),
        (None, ["Institut für Wirtschaftspädagogik"], [1400, 3300, 3304]),
        ("TU Graz", ["Institute of Human-Centred Computing"], [1709, 3312]),
        ("Fictional University", ["Institute of Human-Centred Computing"], [1709]),
        (
            "Universität Wien",
            ["Department für Pharmazeutische Wissenschaften"],
            [3000, 3002, 3003, 3004, 3005],
        ),
        ("Karl Franzens Uni Graz", ["Institut für Ethik und Gesellschaftslehre"], [1211, 1212]),
    ],
)
def test_organization_phrases_respect_leaf_and_institution(
    university: str | None, path: list[str], expected: list[int]
) -> None:
    """Apply the discipline at the observed unit without broadening unrelated units.

    :param university: Institution used to resolve local evidence.
    :param path: Ordered Staff organization hierarchy.
    :param expected: Codes supported by the path.
    """
    assert (
        map_staff_to_asjc_codes(
            {"type": "ordered", "value": path}, person_role="", university_name=university
        )
        == expected
    )


@pytest.mark.parametrize(
    ("organization", "role", "expected"),
    [
        (None, "Professor für Wirtschaftsrecht", [3308]),
        (None, "Studiengangsleitung Umweltmanagement", [2308]),
        (None, "Lead for Business Law | Programme Director Occupational Therapy", [3308, 3609]),
        (None, "Professorin für Bioethik und Medizinethik", [1211]),
        (None, "Professor für Betriebsumweltmanagement", []),
        ("Institut für Geschichte", "Studiengangsleitung Umweltmanagement", [1200, 1202, 2308]),
        # An audited organization code cannot override established role-only evidence.
        ("Urban Design", "Professor für Wirtschaftsrecht", [3308]),
    ],
)
def test_bounded_role_subjects_combine_with_established_organization_evidence(
    organization: str | None, role: str, expected: list[int]
) -> None:
    """Combine explicit subjects with established organizations and retain the role safeguard.

    :param organization: Staff organization evidence, if available.
    :param role: Staff role label to classify.
    :param expected: Codes supported by the applicable evidence.
    """
    assert map_staff_to_asjc_codes(organization, person_role=role) == expected


def test_new_leaf_fields_preserve_independent_branches() -> None:
    """Combine independent scientific paths while excluding administrative leaves."""
    organization = [
        {"type": "ordered", "value": ["Fakultät", "Institut für Architektur und Landschaft"]},
        {"type": "ordered", "value": ["Fakultät", "Institut für Geschichte"]},
        {"type": "ordered", "value": ["Research Unit of Urban Design", "Senat"]},
    ]
    assert map_staff_to_asjc_codes(organization, person_role="") == [1200, 1202, 2216, 3305]
