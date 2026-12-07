# Copyright © 2026 TU Wien

"""Regression coverage for the third organization-to-ASJC review."""

import pytest

from acib.common.subjects import map_organization_to_asjc_codes


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Research Group for RF Systems", [2208]),
        ("Forschungsgruppe für Mikroelektronik", [2208]),
        ("Laboratory for Optoelectronic Devices", [2208]),
        ("Research Unit for Smart Automation and Robotics", [2207]),
        ("Laboratory for Control Technology and Integrated Systems", [2207]),
        ("Laboratory for Polymer Product Engineering", [2507]),
        ("Forschungsgruppe für Prüfung der Kunststoffe", [2507]),
        ("Research Group for Cognitive Neurobiology", [2805]),
        ("Research Unit for Molecular Plant Biology", [1100, 1110, 1312]),
        ("Labor für Zell- und Gewebekulturtechnologien", [1307]),
        ("Comprehensive Cancer Centre – Research Group", [1306]),
        ("Laboratory for Parasitology", [2405]),
    ],
)
def test_round3_explicit_discipline_labels(label: str, expected: list[int]) -> None:
    assert map_organization_to_asjc_codes(label) == expected


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Zentrum für Psychotherapie", [3203]),
        ("Centre for Psychotherapy", [3203]),
        ("Department of Psychiatry", [2738]),
        ("Labor für Atemgasanalytik", [1602]),
        ("Laboratory for Mass Spectrometric Bio and Polymer Analytics", [1607]),
        ("Bachelorstudiengang Biomedizinische Analytik", [3607]),
    ],
)
def test_round3_labels_distinguish_neighboring_disciplines(label: str, expected: list[int]) -> None:
    assert map_organization_to_asjc_codes(label) == expected


@pytest.mark.parametrize(
    "label",
    [
        "Research Group for RF",
        "Research Group for Systems",
        "Laboratory for Quality Control",
        "Research Group for Analytics",
        "Labor für Analytik",
        "Research Group for Polymer Analytics",
        "Cancer Awareness Network",
        "Psychotherapy Appointments",
        "Neural Engineering Forum",
        "ASIC",
    ],
)
def test_round3_ambiguous_labels_do_not_supply_discipline_codes(label: str) -> None:
    assert map_organization_to_asjc_codes(label, university_name="Example University") == []


@pytest.mark.parametrize(
    ("hierarchy_type", "expected"),
    [("ordered", [2208]), ("unordered", [2208, 3200])],
)
def test_round3_explicit_leaf_takes_precedence_only_in_ordered_hierarchy(
    hierarchy_type: str, expected: list[int]
) -> None:
    units = {
        "type": hierarchy_type,
        "value": ["Faculty of Psychology", "Research Group for RF Systems"],
    }
    assert map_organization_to_asjc_codes(units) == expected


@pytest.mark.parametrize(
    ("hierarchy_type", "expected"),
    [("ordered", [2200]), ("unordered", [2208])],
)
def test_round3_ambiguous_leaf_can_inherit_only_a_broad_ordered_parent(
    hierarchy_type: str, expected: list[int]
) -> None:
    units = {
        "type": hierarchy_type,
        "value": ["Research Group for RF Systems", "Analytics"],
    }
    assert map_organization_to_asjc_codes(units) == expected


@pytest.mark.parametrize("hierarchy_type", ["ordered", "unordered"])
def test_round3_units_do_not_form_a_discipline_across_labels(
    hierarchy_type: str,
) -> None:
    units = {"type": hierarchy_type, "value": ["RF", "Systems"]}
    assert map_organization_to_asjc_codes(units) == []


@pytest.mark.parametrize(
    "branch",
    [
        ["Faculty of Engineering", "RF Systems Secretariat"],
        ["Faculty of Engineering", "Faculty Office for RF Systems", "Research Group"],
        ["Faculty of Engineering", "Studienkommission für Mikroelektronik"],
    ],
)
def test_round3_administrative_branches_do_not_emit_or_inherit_codes(
    branch: list[str],
) -> None:
    units = [
        {"type": "ordered", "value": branch},
        "Laboratory for Parasitology",
    ]
    assert map_organization_to_asjc_codes(units) == [2405]


@pytest.mark.parametrize(
    ("university", "organization", "expected", "outside"),
    [
        ("FH Oberösterreich", "ASiC", [2102, 2105], []),
        ("FH Oberösterreich", "D-Farm", [1100, 1706], []),
        (
            "TU Graz",
            "Institut für Betriebsfestigkeit und Schienenfahrzeugtechnik",
            [2210, 2211],
            [2211],
        ),
        ("University of Vienna", "Institut für Afrikawissenschaften", [1202, 1203, 1208, 3316], []),
        ("MEDUNI Wien", "Max Perutz Labs", [1307, 1312], []),
        ("MEDUNI Wien", "Max Perutz Labs 1", [1300, 1303, 1307, 1312], []),
        ("MEDUNI Wien", "Max Perutz Labs 2", [1300, 1303, 1307, 1312], []),
        ("Johannes Kepler Uni Linz", "Institute of Process Engineering", [1500], []),
    ],
)
def test_round3_local_evidence_is_not_transferred_to_namesakes(
    university: str, organization: str, expected: list[int], outside: list[int]
) -> None:
    assert map_organization_to_asjc_codes(organization, university_name=university) == expected
    assert (
        map_organization_to_asjc_codes(organization, university_name="Example University")
        == outside
    )


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Institute for Tumor Biology", [1306]),
        ("Institute of Medical Systems Biology", [1300]),
        ("Research Group for Molecular Chemistry and Chemical Biology", [1303, 1600, 1605]),
        ("Institute of Biology", [1100]),
    ],
)
def test_round3_biology_context_preserves_only_the_supported_field(
    label: str, expected: list[int]
) -> None:
    assert map_organization_to_asjc_codes(label) == expected
