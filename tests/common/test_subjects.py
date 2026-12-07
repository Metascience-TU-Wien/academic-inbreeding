# Copyright © 2026 TU Wien

import json

import pytest

from acib.common.subjects import map_organization_to_asjc_codes


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("Institut für Informatik", [1700]),
        ("Institut für Mathematik", [2600]),
        ("Institut für Experimentalphysik", [3100]),
        ("Institut für Theoretische Physik", [3100]),
        ("Institut für Ionenphysik u. Angewandte Physik", [3100]),
    ],
)
def test_ordered_hierarchy_uses_the_discipline_of_the_institute(
    unit: str, expected: list[int]
) -> None:
    hierarchy = {
        "type": "ordered",
        "value": ["Fakultät für Mathematik, Informatik und Physik", unit],
    }

    assert map_organization_to_asjc_codes([json.dumps([hierarchy])]) == expected


@pytest.mark.parametrize(
    ("units", "expected"),
    [
        (
            [
                "Departments",
                "Department of Socioeconomics",
                "Institute for Sociology and Social Research",
            ],
            [3300, 3312],
        ),
        (
            [
                "Faculty of Architecture and Planning",
                "Institute of Architectural Sciences",
            ],
            [2200, 2216],
        ),
        (
            [
                "Faculty of Informatics",
                "Institute of Information Systems Engineering",
                "Research Unit of Business Informatics",
            ],
            [1710],
        ),
        (
            [
                "Fakultät für Sozialwissenschaften",
                "Institut für Psychologie",
                "Abteilung für Allgemeine Psychologie und Kognitionsforschung",
            ],
            [3200, 3205],
        ),
        (
            [
                "Fakultät für Chemie und Pharmazie",
                "Arbeitsbereich Pharmazeutische Technologie",
            ],
            [3003],
        ),
        (
            [
                "Sozial- und Wirtschaftswissenschaftliche Fakultät",
                "Institut für Wirtschaftspädagogik",
            ],
            [1400, 3300, 3304],  # Business is now supported by the leaf itself.
        ),
    ],
)
def test_narrow_units_override_misleading_ancestor_subjects(
    units: list[str], expected: list[int]
) -> None:
    assert map_organization_to_asjc_codes({"type": "ordered", "value": units}) == expected


@pytest.mark.parametrize(
    ("ancestor", "expected"),
    [
        ("Institute for Algebra", [2600]),
        ("Fakultät für Mathematik, Informatik und Physik", []),
    ],
)
def test_unknown_leaf_only_inherits_an_unambiguous_parent(
    ancestor: str, expected: list[int]
) -> None:
    hierarchy = {"type": "ordered", "value": [ancestor, "Research Unit"]}

    assert map_organization_to_asjc_codes(hierarchy) == expected


@pytest.mark.parametrize(
    ("organization", "expected"),
    [
        ("Universitätszahnklinik", [3500]),
        ("Universitätsklinik für zahnärztliche Prothetik", [3500]),
        ("Universitätsklinik für Zahnerhaltung und Parodontologie", [3506]),
        ("Universitätsklinik für Mund-, Kiefer- und Gesichtschirurgie", [3504]),
        ("Bachelorstudiengang Radiologietechnologie (BA, VZ)", [3614]),
        ("Abteilung für Umwelthygiene und Umweltmedizin", [2700, 2739]),
        ("Institut für das künstlerische Lehramt", [3304]),
        ("Angewandte Pflegewissenschaft", [2900]),
        ("Department Angewandte Sozialwissenschaften", [3300]),
        ("Sozialwissenschaften", [3300]),
        ("Technik", [2200]),
        ("Landtechnik", [1100, 2200]),
        (
            "Lehrstuhl für Verfahrenstechnik des industriellen Umweltschutzes",
            [2300, 2305],
        ),
        ("Siedlungswasserbau, Industriewasserwirtschaft und Gewässerschutz", [2312]),
        ("Abfall- und Kreislaufwirtschaft", [2311]),
        ("Department Automatisierungstechnik", [2200, 2207]),
    ],
)
def test_corrected_organization_codes(organization: str, expected: list[int]) -> None:
    assert map_organization_to_asjc_codes(organization) == expected


@pytest.mark.parametrize(
    ("units", "expected"),
    [
        (["Universitätszahnklinik Wien GmbH", "Universitätszahnklinik"], [3500]),
        (
            [
                "Weiterbildung Automatisierungstechnik (WB AT DP)",
                "Department Automatisierungstechnik",
            ],
            [2200, 2207],
        ),
        (
            ["Universitätszahnklinik", "Department Automatisierungstechnik"],
            [2200, 2207, 3500],
        ),
    ],
)
def test_unordered_units_contribute_distinct_sorted_codes(
    units: list[str], expected: list[int]
) -> None:
    assert map_organization_to_asjc_codes({"type": "unordered", "value": units}) == expected


def test_an_existing_specific_code_does_not_hide_an_independent_subject() -> None:
    codes = map_organization_to_asjc_codes(
        ["Center for Artificial Intelligence", "Institut für Gerichtliche Medizin"]
    )

    assert {1702, 2734}.issubset(codes)


@pytest.mark.parametrize(
    ("code", "organization", "nearby_organization"),
    [
        (2733, "Klinische Abteilung für allgemeine HNO", "HNO-Sekretariat"),
        (2406, "Zentrum für Virologie", "Universitätsklinik für Innere Medizin"),
        (2716, "Institut für Medizinische Genetik", "Institut für Pflanzengenetik"),
        (
            2702,
            "Institut für Klinisch-Funktionelle Anatomie",
            "Institut für Anatomie der Pflanzen",
        ),
        (
            2734,
            "Institut für Gerichtliche Medizin",
            "Institut für Forensische Psychologie",
        ),
        (2735, "Klinische Abteilung für Neonatologie", "Institut für Pädagogik"),
        (
            2714,
            "Abteilung für Primary Care Medicine",
            "Abteilung für Primary Care Management",
        ),
        (
            2741,
            "Klinische Abteilung für allgemeine radiologische Diagnostik",
            "Radiologietechnologie",
        ),
        (
            3614,
            "Bachelorstudiengang Radiologietechnologie (BA, VZ)",
            "Klinik für Radiologie",
        ),
        (
            3612,
            "ULG Sports Physiotherapy MSc (CE)",
            "Institut für Sport- und Bewegungswissenschaft",
        ),
        (2916, "Bachelorstudiengang Diätologie (BA, VZ)", "Institut für Tierernährung"),
        (
            3506,
            "Universitätsklinik für Zahnerhaltung und Parodontologie",
            "Universitätszahnklinik",
        ),
        (3500, "Universitätszahnklinik", "Klinik für Innere Medizin"),
        (
            3312,
            "Institute for Sociology and Social Research",
            "Department of Social Sciences",
        ),
        (3304, "Institut für LehrerInnenbildung und Schulforschung", "Teaching Center"),
        (
            1208,
            "Institut für Vergleichende Literaturwissenschaft",
            "Institut für Sprachwissenschaft",
        ),
        (2208, "Research Unit of Microelectronics", "Electronic Materials"),
        (
            1711,
            "Institut für Signalverarbeitung und Sprachkommunikation",
            "Sprachkommunikation",
        ),
        (2207, "Department Automatisierungstechnik", "Verwaltungsautomatisierung"),
        (1909, "Institute of Geotechnics", "Institut für Geodäsie"),
        (
            2312,
            "Siedlungswasserbau, Industriewasserwirtschaft und Gewässerschutz",
            "Wasserrecht",
        ),
        (2311, "Abfall- und Kreislaufwirtschaft", "Kreislaufwirtschaft"),
        (2506, "Lehrstuhl für Metallkunde", "Metallkunst"),
        (2507, "Institute of Polymer Chemistry", "Polymeranalytik"),
        (2602, "Institute for Algebra", "Institut für Mathematik"),
        (
            2603,
            "Research Group for Analysis of Nonlinear PDEs",
            "Institute of Chemical Analysis",
        ),
        (
            2612,
            "Research Group for Numerics of PDEs",
            "Research Group for Numerical Simulation",
        ),
        (
            3003,
            "Arbeitsbereich Pharmazeutische Technologie",
            "Institut für Pharmakologie",
        ),
        (
            1700,
            "Department Information Technologies and Digitalisation",
            "Digital Transformation",
        ),
        (2600, "Institute of Mathematics", "Institute of Computer Science"),
        (2900, "Institute Nursing Science", "Pflegemanagement"),
    ],
)
def test_subject_rules_distinguish_named_disciplines_from_nearby_labels(
    code: int, organization: str, nearby_organization: str
) -> None:
    assert code in map_organization_to_asjc_codes(organization.upper())
    assert code not in map_organization_to_asjc_codes(nearby_organization)


def test_cultural_heritage_conservation_is_distinct_from_nature_conservation() -> None:
    assert 1206 in map_organization_to_asjc_codes(
        "Institut für Konservierung-Restaurierung", university_name="AKB Wien"
    )
    nature_codes = map_organization_to_asjc_codes("Institute for Nature Conservation")
    assert 1206 not in nature_codes


@pytest.mark.parametrize("university_name", [None, "FH Salzburg"])
def test_ambiguous_human_genetics_requires_verified_clinical_context(
    university_name: str | None,
) -> None:
    organization = "Institut für Humangenetik"

    assert 2716 in map_organization_to_asjc_codes(organization, university_name="MEDUNI Innsbruck")
    assert 2716 not in map_organization_to_asjc_codes(organization, university_name=university_name)


@pytest.mark.parametrize(
    "administrative_label",
    [
        "Auswahlkommission für das Masterstudium Computer Science",
        "Field of Expertise: Artificial Intelligence",
        "AG Studienkommission für die Studienrichtung Bauingenieurwissenschaften",
    ],
)
def test_administrative_labels_do_not_contribute_subject_evidence(
    administrative_label: str,
) -> None:
    assert map_organization_to_asjc_codes(administrative_label) == []
    assert map_organization_to_asjc_codes([administrative_label, "Institut für Mathematik"]) == [
        2600
    ]


@pytest.mark.parametrize("university_name", [None, "FH Salzburg"])
def test_campus_wien_profile_requires_the_named_institution(
    university_name: str | None,
) -> None:
    organization = "Applied Life Sciences"

    assert map_organization_to_asjc_codes(organization, university_name="FH Campus Wien") == [
        1300,
        1500,
        1700,
        2300,
        2400,
        2500,
    ]
    unrelated_codes = map_organization_to_asjc_codes(organization, university_name=university_name)
    assert unrelated_codes == []
