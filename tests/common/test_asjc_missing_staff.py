# Copyright © 2026 TU Wien

"""Verify exact organization mappings from the missing Staff-ASJC audit."""

import pytest

from acib.common.subjects import map_organization_to_asjc_codes, map_staff_to_asjc_codes


@pytest.mark.parametrize(
    ("institution", "unit", "codes"),
    [
        ("Johannes Kepler Uni Linz", "Institute of Technical Mechanics", [2200, 2211]),
        ("University of Vienna", "Institut für Finanzrecht", [3308]),
        ("Karl Franzens Uni Graz", "Institut für Finanzrecht", [3308]),
        ("BOKU Wien", "Molekulare Modellierung und Simulation", [1304, 1606, 2611]),
        ("TU Graz", "Institut für Mechanik", [2206, 2210, 2611]),
        (
            "Uni Salzburg",
            "FB Sport- und Bewegungswissenschaft",
            [1314, 2732, 2739, 3202, 3304, 3312, 3612],
        ),
        ("Montanuni Leoben", "Lehrstuhl für Gesteinshüttenkunde", [2503, 2505]),
        ("FH Kufstein", "E-Learning Center", [3304]),
        ("CAMPUS02", "Department Innovationsmanagement", [1405, 1408]),
        ("CAMPUS02", "Zentrum für Hochschuldidaktik", [3304]),
        ("Vet meduni Wien", "VetFarm", [1103, 3403]),
        (
            "FH Technikum Wien",
            "Life Science Engineering",
            [1305, 1502, 2204, 2305, 2502, 2718, 3005],
        ),
    ],
)
def test_exact_staff_unit_codes(institution: str, unit: str, codes: list[int]) -> None:
    """Keep approved codes local to the documented institution."""
    assert map_organization_to_asjc_codes(unit, university_name=institution) == codes
    assert map_organization_to_asjc_codes(unit, university_name="Example University") == []


def test_social_innovation_keeps_more_specific_local_evidence() -> None:
    """Keep approved local codes alongside the new general social-innovation code."""
    unit = "Center for Digital Health and Social Innovation"
    assert map_organization_to_asjc_codes(unit, university_name="FH Sankt Poelten") == [
        1706,
        2718,
        3300,
        3306,
    ]
    assert map_organization_to_asjc_codes(unit, university_name="Example University") == [3300]


def test_ordered_diagnostic_unit_does_not_code_the_parent_or_an_unrelated_leaf() -> None:
    """Classify the imaging unit without turning its hierarchy into a default."""
    parents = [
        "Klinisches Department für Kleintiere und Pferde",
        "Klinisches Zentrum für Kleintiere",
    ]
    institution = "Vet meduni Wien"
    assert map_organization_to_asjc_codes(
        {"type": "ordered", "value": [*parents, "Bildgebende Diagnostik"]},
        university_name=institution,
    ) == [2741, 3404]
    assert (
        map_organization_to_asjc_codes(
            {"type": "ordered", "value": parents}, university_name=institution
        )
        == []
    )
    assert (
        map_organization_to_asjc_codes(
            {"type": "ordered", "value": [*parents, "Bildgebende Diagnostik", "Example Office"]},
            university_name=institution,
        )
        == []
    )


def test_unordered_affiliations_keep_existing_codes_without_coding_service_units() -> None:
    """Assign only unit-specific codes and deduplicate repeated independent evidence."""
    institution = "TU Graz"
    services = [
        "Dekan",
        "Field of Expertise : Advanced Materials Science",
        "Freiwillige Feuerwehr TU Graz",
    ]
    units = [
        "Institut für Ingenieurgeodäsie und Messsysteme",
        "Institut für Hochspannungstechnik und Systemmanagement",
    ]
    assert map_organization_to_asjc_codes(services, university_name=institution) == []
    assert map_organization_to_asjc_codes(
        {"type": "unordered", "value": [*services, *units, units[0]]},
        university_name=institution,
    ) == [1903, 2102, 2208, 3105]


@pytest.mark.parametrize(
    ("institution", "unit"),
    [
        ("Johannes Kepler Uni Linz", "Linz Institute for Transformative Change (LIFT C)"),
        ("Uni Salzburg", "Universität Mozarteum Salzburg"),
        ("MEDUNI Wien", "Core Facility Labortierzucht und -haltung"),
        ("MEDUNI Innsbruck", "Kompetenzzentrum für Klinische Studien (KKS)"),
        ("Vet meduni Wien", "VetCore"),
    ],
)
def test_unsupported_umbrella_or_service_stays_uncoded(institution: str, unit: str) -> None:
    """Do not infer a subject from an institutional umbrella or support label."""
    assert map_organization_to_asjc_codes(unit, university_name=institution) == []


@pytest.mark.parametrize("unit", ["Core Facilities", "Kollegium", "Fields of Expertise: Physics"])
def test_administrative_leaf_cannot_inherit_an_academic_parent(unit: str) -> None:
    """Keep ordered administrative affiliations uncoded without suppressing a separate unit."""
    affiliation = {"type": "ordered", "value": ["Physics", unit]}
    assert map_organization_to_asjc_codes(affiliation) == []
    assert map_organization_to_asjc_codes([affiliation, "Mathematics"]) == [2600]


def test_medical_education_does_not_transfer_to_the_support_branch() -> None:
    """Classify the center's own research and protect the distinct support affiliation."""
    institution = "MEDUNI Wien"
    affiliation = {
        "type": "ordered",
        "value": ["Teaching Center", "Research Unit für Curriculumentwicklung"],
    }
    assert map_organization_to_asjc_codes(affiliation, university_name=institution) == [3304]
    assert map_organization_to_asjc_codes("Teaching Center", university_name=institution) == [3304]
    assert (
        map_organization_to_asjc_codes("Teaching Center", university_name="Example University")
        == []
    )
    support = {"type": "ordered", "value": ["Teaching Center", "Ressourcen-Management"]}
    assert map_organization_to_asjc_codes(support, university_name=institution) == []


def test_nanostructure_center_uses_specific_research_not_its_equipment_portfolio() -> None:
    """Restrict the code to Vienna's documented condensed matter research."""
    center = "Fakultätszentrum für Nanostrukturforschung"
    assert map_organization_to_asjc_codes(center, university_name="University of Vienna") == [3104]
    assert map_organization_to_asjc_codes(center, university_name="Example University") == []


@pytest.mark.parametrize(
    ("label", "codes"),
    [
        ("Faculty of Informatics", [1700]),
        ("Fakultät für Informatik", [1700]),
        ("Institut für Management und Ökonomie im Gesundheitswesen", [1408, 2002, 2719]),
        ("Research Group for Management and Economics in Health Care", [1408, 2000, 2002, 2719]),
        ("Gesundheitsökonomie", [2002, 2719]),
        ("Health Economics", [2000, 2002, 2719]),
        ("Rechts- und Wirtschaftswissenschaften", [1400, 2000, 3308]),
        ("Rechts- und Wirtschaftswissenschaftliche Fakultät", [1400, 2000, 3308]),
        ("Research Group for Law and Economics", [2000, 3308]),
    ],
)
def test_followup_field_phrases_on_unordered_and_single_level_ordered_paths(
    label: str, codes: list[int]
) -> None:
    """Classify bounded German and English fields regardless of singleton encoding.

    :param label: Academic unit bearing the field phrase.
    :param codes: Exact expected organization codes.
    """
    assert map_organization_to_asjc_codes({"type": "ordered", "value": [label]}) == codes
    assert map_organization_to_asjc_codes({"type": "unordered", "value": [label]}) == codes


@pytest.mark.parametrize(
    "label",
    [
        "Service Unit of CEE Computer Laboratory",
        "Linz Institute for Transformative Change (LIFT C)",
        "Coding Lab",
        "Data-Arts-Forum",
        "Videostudio",
        "Werkstätte Siebdruck",
        "VetCore",
        "Core Facility Labortierzucht und -haltung",
        "Kompetenzzentrum für Klinische Studien (KKS)",
        "Sprachen, Schlüsselkompetenzen und Interne Weiterbildung",
        "NAWI Graz Koordinationsbüro",
        "Lehrinfrastruktur und Studienangebote",
        "Tirol Kliniken GmbH",
        "Vinzenz Gruppe Wien",
        "Medical University of Vienna International GmbH",
        "UNI for LIFE Weiterbildungs GmbH",
        "Studium Generale",
        "Auswahlkommission für Gesundheitsökonomie",
    ],
)
def test_followup_exclusions_do_not_inherit_or_block_separate_branches(label: str) -> None:
    """Keep excluded leaves uncoded and preserve an independent academic path.

    :param label: Support, umbrella, or administrative unit.
    """
    excluded = {"type": "ordered", "value": ["Fakultät für Informatik", label]}
    independent = {"type": "ordered", "value": ["Faculty of Informatics"]}
    assert map_organization_to_asjc_codes(excluded) == []
    assert map_organization_to_asjc_codes([excluded, independent]) == [1700]


def test_informatics_faculty_does_not_override_a_specific_leaf() -> None:
    """Keep an audited parent code out of the more specific academic branch."""
    affiliation = {
        "type": "ordered",
        "value": ["Faculty of Informatics", "Research Group for Law and Economics"],
    }
    assert map_organization_to_asjc_codes(affiliation) == [2000, 3308]


def test_classified_leaf_replaces_inherited_evidence() -> None:
    """Use a verified leaf code instead of the earlier inherited code."""
    affiliation = {
        "type": "ordered",
        "value": ["Fakultät für Mathematik", "Faculty of Informatics"],
    }
    assert map_organization_to_asjc_codes(affiliation) == [1700]


def test_role_only_evidence_remains_protected() -> None:
    """Keep the independently approved safeguard for previously role-only cases."""
    assert map_staff_to_asjc_codes(
        "Faculty of Informatics", person_role="Professor of History"
    ) == [1202]
