# Copyright © 2026 TU Wien

"""Regression coverage for the second organization-to-ASJC review."""

import json

import pytest

from acib.common.subjects import map_organization_to_asjc_codes

# Round 2 candidate rows, in audit order. Nearby labels can legitimately carry
# other codes; only the row's proposed codes are tested here.
_ROUND2_CANDIDATES = pytest.mark.parametrize(
    ("targets", "subject_labels", "nearby_labels"),
    [
        pytest.param(
            (2208,),
            (
                "Institut für Hochfrequenztechnik",
                "Department of Radio Frequency Engineering",
                "Research Unit of Microwave Engineering",
            ),
            ("Hochfrequenz-Handel", "Technik"),
            id="radio-frequency-engineering",
        ),
        pytest.param(
            (2208,),
            (
                "Institut für Elektrische Antriebe und Leistungselektronische Systeme",
                "Forschungsgruppe Leistungselektronik",
                "Research Group for Power Electronics",
            ),
            ("Energie", "Research Group for Power Systems"),
            id="power-electronics",
        ),
        pytest.param(
            (2208,),
            (
                "Forschungsgruppe für Nanoelektronische Bauelemente",
                "Research Unit of Nanoelectronic Devices",
            ),
            ("Institut für Nanomaterialien", "Center for Nanomaterials"),
            id="nanoelectronic-devices",
        ),
        pytest.param(
            (2207,),
            (
                "Institut für Regelungs- und Automatisierungstechnik",
                "Research Unit of Control and Process Automation",
                "Control Systems Engineering",
            ),
            ("Automatisierte Studienverwaltung", "Automated Student Administration"),
            id="control-and-automation",
        ),
        pytest.param(
            (2205,),
            (
                "Institut für Tragwerksentwurf und Stahlbau",
                "Research Unit of Steel Structures",
                "Department of Structural Engineering",
                "Research Group for Structural Concrete",
            ),
            ("Structural Biology", "Strukturelle Transformation"),
            id="structural-engineering",
        ),
        pytest.param(
            (2215,),
            (
                "Institut für Gebäudebau und Hochbau",
                "Department of Building and Construction",
                "Research Unit of Integrated Planning and Industrial Building",
            ),
            ("Gebäudeverwaltung", "Building Services"),
            id="building-and-construction",
        ),
        pytest.param(
            (2203,),
            (
                "Institut für Fahrzeugsicherheit",
                "Research Group for Vehicle Safety",
                "Research Group for Vehicle System Dynamics",
            ),
            ("Verkehrssicherheit", "Mobility Policy"),
            id="vehicle-engineering",
        ),
        pytest.param(
            (2202,),
            (
                "Institut für Luftfahrttechnik",
                "Department of Aerospace Engineering",
                "Research Group for Aircraft Systems",
            ),
            ("Luftverkehrsmanagement", "Air Traffic Management"),
            id="aerospace-engineering",
        ),
        pytest.param(
            (2204,),
            (
                "Institut für Medizintechnik",
                "Institut für Biomedizinische Technologie",
                "Department of Biomedical Engineering",
                "Institute of Health Care Engineering",
            ),
            ("Gesundheitswissenschaften", "Health Care Management"),
            id="biomedical-engineering",
        ),
        pytest.param(
            (2506,),
            (
                "Institut für Metalle und Legierungen",
                "Institute for Engineering Materials - Metals and Alloys",
                "Department of Metallurgical Process Engineering",
            ),
            ("Metallmusik", "Department of Materials Science"),
            id="metallurgy",
        ),
        pytest.param(
            (2507,),
            (
                "Lehrstuhl für Kunststoffverarbeitung",
                "Research Group for Polymer Processing",
                "Research Group for Polymeric Materials",
                "Research Group for Structural Polymers",
            ),
            ("Kunst und Gestaltung", "Institut für Verbundwerkstoffe"),
            id="polymer-processing",
        ),
        pytest.param(
            (2503,),
            (
                "Lehrstuhl für Verarbeitung von Verbundwerkstoffen und Design für Recycling",
                "Research Group for Composite Materials",
            ),
            ("Unternehmensverbund", "Research Group for Composite Indicators"),
            id="composite-materials",
        ),
        pytest.param(
            (1708,),
            (
                "Institut für Eingebettete Systeme",
                "Research Unit of Embedded Systems",
                "Research Unit of Embedded Computing Systems",
            ),
            ("Technische Informatik", "Embedded Finance"),
            id="embedded-systems",
        ),
        pytest.param(
            (1702,),
            (
                "Institut für Wissensbasierte Systeme",
                "Research Unit of Knowledge Based Systems",
                "Research Unit of Natural Language Processing",
            ),
            ("Sprachunterricht", "Knowledge Management"),
            id="knowledge-based-systems",
        ),
        pytest.param(
            (1712,),
            (
                "Institut für Systemsoftware",
                "Research Unit of Systems Software",
                "Institute of Software Systems Engineering",
                "Research Unit of Software-intensive Systems",
            ),
            ("Software-Lizenzverwaltung", "Software Licensing"),
            id="software-engineering",
        ),
        pytest.param(
            (2603,),
            (
                "Institut für Mathematische Analysis",
                "Arbeitsgruppe Analysis partieller Differentialgleichungen",
                "Institute of Mathematical Analysis",
            ),
            ("Business Analysis", "Chemical Analysis"),
            id="mathematical-analysis",
        ),
        pytest.param(
            (2604,),
            (
                "Institut für Angewandte Mathematik",
                "Institut für Technische Mathematik",
                "Institute of Applied Mathematics",
            ),
            ("Institut für Mathematik", "Angewandte Physik"),
            id="applied-mathematics",
        ),
        pytest.param(
            (2608,),
            ("Institut für Mathematische Geometrie", "Institute of Applied Geometry"),
            ("Geometrie und Vermessung", "Geometry and Surveying"),
            id="mathematical-geometry",
        ),
        pytest.param(
            (2613,),
            (
                "Institut für Stochastik",
                "Institut für Wahrscheinlichkeitstheorie",
                "Institute of Stochastics",
                "Research Unit of Probability",
            ),
            ("Risikoanalyse", "Probability of Equipment Failure"),
            id="probability-and-stochastics",
        ),
        pytest.param(
            (2612,),
            (
                "Institut für Numerische Mathematik",
                "Institute of Numerical Mathematics",
                "Department of Numerical Analysis",
            ),
            ("Numerische Simulation", "Research Group for Numerical Simulation"),
            id="numerical-mathematics",
        ),
        pytest.param(
            (2704,),
            (
                "Institut für Medizinische Chemie und Pathobiochemie",
                "Institut für Medizinische Biochemie",
                "Department of Medical Biochemistry",
            ),
            ("Medizinische Chemie", "Institute of Biochemistry"),
            id="medical-biochemistry",
        ),
        pytest.param(
            (3003,),
            (
                "Institut für Pharmazeutische Chemie",
                "Department of Pharmaceutical Chemistry",
                "Institut für Pharmakognosie",
                "Institute of Pharmacognosy",
            ),
            (
                "Klinische Chemie",
                "Department of Chemistry",
                "Arbeitsbereich Klinische Pharmazie",
            ),
            id="pharmaceutical-chemistry-and-pharmacognosy",
        ),
        pytest.param(
            (2746,),
            (
                "Klinische Abteilung für Gefäßchirurgie",
                "Abteilung für Unfallchirurgie",
                "Abteilung für Viszeralchirurgie",
                "Department of Vascular Surgery",
                "Department of Trauma Surgery",
            ),
            (
                "Kleintierchirurgie",
                "Chirurgie-Sekretariat",
                "Department of Veterinary Surgery",
            ),
            id="human-surgery",
        ),
        pytest.param(
            (2720,),
            (
                "Universitätsklinik für Blutgruppenserologie und Transfusionsmedizin",
                "Department of Transfusion Medicine",
            ),
            ("Blutspendedienst Verwaltung", "Blood Donation Services"),
            id="transfusion-medicine",
        ),
        pytest.param(
            (2710, 2722),
            (
                "Institut für Histologie und Embryologie",
                "Department of Histology and Embryology",
            ),
            ("Histologische Färbemethoden", "Developmental Biology"),
            id="histology-and-embryology",
        ),
        pytest.param(
            (2718,),
            (
                "Bachelorstudiengang Gesundheitsinformatik/eHealth",
                "Department of Health Informatics",
                "Department of Biomedical Informatics",
            ),
            ("Gesundheitsmanagement", "Department of Informatics"),
            id="health-informatics",
        ),
        pytest.param(
            (3304,),
            (
                "Institut für Informatikdidaktik",
                "Institut für Fachdidaktik",
                "Institut für Wirtschaftspädagogik",
                "Center for Subject Didactics",
                "Research Unit of STEM Education",
                "Institute for Business and Vocational Education",
            ),
            ("Studienkommission Informatik", "Institut für Informatik"),
            id="subject-didactics",
        ),
        pytest.param(
            (3304,),
            (
                "Department für Hochschulforschung",
                "Center for Higher Education Research",
            ),
            ("Hochschulleitung", "Hochschulmarketing"),
            id="higher-education-research",
        ),
        pytest.param(
            (3312,),
            (
                "Umwelt- und Agrarsoziologie",
                "Institut für Wirtschaftssoziologie",
                "Forschungsgruppe Betriebssoziologie",
                "Department of Economic Sociology",
                "Department of Rural Sociology",
            ),
            ("Wirtschaft", "Department of Environmental Science"),
            id="economic-and-rural-sociology",
        ),
        pytest.param(
            (3317,),
            ("Institut für Demografie", "Department of Demography"),
            (
                "Demografische Merkmale als Kontrollvariable",
                "Demographic Control Variables",
            ),
            id="demography",
        ),
        pytest.param(
            (1210,),
            (
                "Institut 13 Ethnomusikologie",
                "Forschungsgruppe für Musikästhetik",
                "Department of Ethnomusicology",
                "Department of Music Aesthetics",
            ),
            ("Musikverwaltung", "Institut für Ästhetik"),
            id="music-aesthetics-and-ethnomusicology",
        ),
        pytest.param(
            (1202,),
            (
                "Institut für Numismatik und Geldgeschichte",
                "Institut für Wirtschafts- und Sozialgeschichte",
                "Department of Economic History",
                "Department of Social History",
            ),
            ("Wirtschaftswissenschaften", "Department of Sociology"),
            id="economic-and-social-history",
        ),
        pytest.param(
            (1106,),
            (
                "Hygiene und Technologie von Lebensmitteln",
                "Institut für Lebensmitteltechnologie",
                "Department of Food Technology",
            ),
            ("Humanernährung", "Lebensmittelrecht"),
            id="food-technology",
        ),
        pytest.param(
            (1311, 1312),
            (
                "Institut für RNA-Biologie und Genomik",
                "Department of RNA Biology and Genomics",
            ),
            ("RNA-Analytik als Methode", "Department of Biology"),
            id="rna-biology-and-genomics",
        ),
    ],
)


@_ROUND2_CANDIDATES
def test_round2_candidates_distinguish_subjects_from_nearby_labels(
    targets: tuple[int, ...],
    subject_labels: tuple[str, ...],
    nearby_labels: tuple[str, ...],
) -> None:
    target_codes = set(targets)
    for label in subject_labels:
        missing_codes = target_codes.difference(map_organization_to_asjc_codes(label))
        assert not missing_codes, label
    for label in nearby_labels:
        extra_codes = target_codes.intersection(map_organization_to_asjc_codes(label))
        assert not extra_codes, label


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("Institute of Histology", [2722]),
        ("Institut für Embryologie", [2710]),
        ("Institut für Genomik", [1311]),
        ("Department of RNA Biology", [1312]),
        ("Department of RNA Biology and Genomics", [1311, 1312]),
        ("Arbeitsbereich Klinische Pharmazie", [3611]),
        ("Department of Clinical Pharmacy", [3611]),
        ("Institute of Pharmaceutical Chemistry", [3003]),
        ("Institut für Pharmakognosie", [3003]),
        ("Institut für Informatikdidaktik", [3304]),
        ("Institute for Business and Vocational Education", [3304]),
        ("Umwelt- und Agrarsoziologie", [3312]),
        ("Department of Economic History", [1202]),
    ],
)
def test_round2_units_exclude_codes_not_supported_by_their_label(
    unit: str, expected: list[int]
) -> None:
    assert map_organization_to_asjc_codes(unit) == expected


@pytest.mark.parametrize(
    ("code", "specialized", "nearby"),
    [
        (1103, "Department of Animal Science", "Institute of Livestock Economics"),
        (1104, "Research Lab Aquatic Ecosystem Research and Health", "Faculty of Health"),
        (1213, "Institute of Contemporary Art", "Art Administration"),
        (1302, "Institute of Biomedical Aging Research", "Developmental Biology"),
        (1500, "Institut für Chemieingenieurwissenschaften", "Institut für Chemie"),
        (1700, "Research Unit of Cyber-Physical Systems", "Cyber-Physical Systems Secretariat"),
        (1700, "Institut für Bioinformatik", "Institut für Biologie"),
        (1900, "Institut für Geodäsie", "Institut für Aktuarwissenschaften"),
        (1903, "Research Unit of Photogrammetry", "Research Unit of Higher Geodesy"),
        (2002, "Research Group for Energy Economics", "Center of Excellence Energy"),
        (2002, "Agrar-, Umwelt- und Regionalökonomie", "Umweltwissenschaften"),
        (2102, "Institute of Thermal Engineering", "Solar Policy Office"),
        (2204, "Institute of Medical Engineering", "Medical Administration"),
        (2205, "Institut für Baumechanik", "Gebäudeverwaltung"),
        (2207, "Research Unit of Automation Systems", "Automatisierte Studienverwaltung"),
        (2208, "Institut für Elektrische Messtechnik und Sensorik", "Sozialwissenschaften"),
        (2209, "Lehrstuhl für Umformtechnik", "Verwaltungsorganisation"),
        (2215, "Research Unit of Digital Building Process", "Digital Transformation"),
        (2216, "Institut für Architekturtechnologie", "Gebäudeverwaltung"),
        (2309, "Institut für Naturschutzplanung", "Institut für Städtebau"),
        (2500, "Lehrstuhl für Materialphysik", "Institut für Physik"),
        (2800, "Department of Neuroimmunology", "Institute of Immunology"),
        (3304, "Institut für Hochschulgovernance", "Hochschulleitung"),
        (3304, "Arbeitsbereich Medizindidaktik", "Institut für Medizin"),
        (3305, "Landschaftsentwicklung, Erholungs- und Naturschutzplanung", "Naturschutz"),
        (3315, "Department of Media Theory", "Software-Lizenzverwaltung"),
    ],
)
def test_supplementary_audit_terms_remain_domain_specific(
    code: int, specialized: str, nearby: str
) -> None:
    assert code in map_organization_to_asjc_codes(specialized)
    assert code not in map_organization_to_asjc_codes(nearby)


@pytest.mark.parametrize("university_name", [None, "TU Graz", "Other University"])
def test_radio_frequency_engineering_is_not_institution_specific(
    university_name: str | None,
) -> None:
    assert map_organization_to_asjc_codes(
        "Institut für Hochfrequenztechnik", university_name=university_name
    ) == [2208]


@pytest.mark.parametrize(
    ("university", "unit", "expected", "general_codes"),
    [
        ("TU Graz", "Institute of Neural Engineering", [2204, 2800], []),
        ("FH Oberösterreich", "HEAL", [1803, 2606], []),
        ("FH Oberösterreich", "AIST", [1702], []),
        ("FH Oberösterreich", "PEEC", [1709], []),
        ("FH Oberösterreich", "Computed Tomography", [2213, 2500], []),
        (
            "Vienna University of Economics and Business",
            "Institute for Language and Discourse in Business",
            [1203, 3315],
            [],
        ),
        ("TU Wien", "Research Unit of Higher Geodesy", [1900, 1908], [1900]),
    ],
)
def test_round2_institution_rules_require_the_named_university_and_observed_unit(
    university: str, unit: str, expected: list[int], general_codes: list[int]
) -> None:
    assert map_organization_to_asjc_codes(unit, university_name=university) == expected

    for university_name in (None, "Other University", f"{university} Partner"):
        codes = map_organization_to_asjc_codes(unit, university_name=university_name)
        assert codes == general_codes, university_name
    namesake = map_organization_to_asjc_codes(f"{unit} Annex", university_name=university)
    assert namesake == general_codes

    descendant = {"type": "ordered", "value": [unit, "Research Group"]}
    inherited = map_organization_to_asjc_codes(descendant, university_name=university)
    assert inherited == general_codes


def test_visual_computing_is_shared_but_does_not_leak_into_a_descendant() -> None:
    """Apply the approved general phrase only where it directly names the unit."""
    unit = "Institute of Visual Computing"
    assert map_organization_to_asjc_codes(unit, university_name="TU Graz") == [1704, 1707]
    assert map_organization_to_asjc_codes(f"{unit} Annex") == [1704, 1707]
    assert (
        map_organization_to_asjc_codes({"type": "ordered", "value": [unit, "Research Group"]}) == []
    )


def test_wels_computed_tomography_is_not_medical_radiology() -> None:
    path = {"type": "ordered", "value": ["Research Center Wels", "Computed Tomography"]}
    codes = map_organization_to_asjc_codes(path, university_name="FH Oberösterreich")
    assert codes == [2213, 2500]
    assert map_organization_to_asjc_codes("Department of Radiology") == [2741]


def test_institution_codes_do_not_leak_into_sibling_branches() -> None:
    explicit = {
        "type": "ordered",
        "value": ["Research Center Hagenberg", "AIST"],
    }
    unclassified = {
        "type": "ordered",
        "value": ["Research Center Hagenberg", "Research Group"],
    }
    codes = map_organization_to_asjc_codes(
        [explicit, unclassified], university_name="FH Oberösterreich"
    )
    assert codes == [1702]


@pytest.mark.parametrize(
    ("university_name", "unit", "expected"),
    [
        ("Uni Innsbruck", "Institut für Sportwissenschaft", [2732, 3200]),
        ("Other University", "Institut für Sportwissenschaft", []),
        (None, "Institut für Sportwissenschaft", []),
        ("Uni Innsbruck", "Institut für Sport- und Bewegungswissenschaften", []),
        ("Uni Innsbruck", "Department of Sport and Exercise Science", []),
    ],
)
def test_sport_science_uses_only_the_verified_institute_profile(
    university_name: str | None, unit: str, expected: list[int]
) -> None:
    units = {"type": "ordered", "value": ["Fakultät für Medizin", unit]}
    codes = map_organization_to_asjc_codes(units, university_name=university_name)
    assert codes == expected


@pytest.mark.parametrize(
    ("hierarchy_type", "expected"),
    [("ordered", [2603]), ("unordered", [2600])],
)
def test_analysis_uses_mathematics_context_only_in_ordered_hierarchy(
    hierarchy_type: str, expected: list[int]
) -> None:
    units = {
        "type": hierarchy_type,
        "value": ["Faculty of Mathematics", "Research Unit of Analysis"],
    }
    assert map_organization_to_asjc_codes(json.dumps([units])) == expected


def test_independent_paths_keep_all_leaf_codes_without_sharing_context() -> None:
    units = [
        {
            "type": "ordered",
            "value": ["Fakultät für Mathematik", "Arbeitsgruppe Stochastik"],
        },
        {
            "type": "ordered",
            "value": ["Faculty of Engineering", "Research Unit of Analysis"],
        },
        {
            "type": "ordered",
            "value": [
                "Faculty of Chemistry",
                "Institut für Histologie und Embryologie",
            ],
        },
        {
            "type": "unordered",
            "value": ["Department of Food Technology", "Arbeitsgruppe Stochastik"],
        },
    ]
    assert map_organization_to_asjc_codes(units) == [1106, 2200, 2613, 2710, 2722]


@pytest.mark.parametrize(
    ("leaf", "expected"),
    [
        ("Research Unit", [2600]),
        ("Sekretariat", []),
        ("Prüfungskommission für Numerische Mathematik", []),
    ],
)
def test_only_nonadministrative_undetermined_leaves_inherit_parent(
    leaf: str, expected: list[int]
) -> None:
    units = {"type": "ordered", "value": ["Institut für Numerische Mathematik", leaf]}
    assert map_organization_to_asjc_codes(units) == expected


def test_admin_ancestor_blocks_fallback_but_not_other_branches() -> None:
    units = [
        {
            "type": "ordered",
            "value": [
                "Fakultät für Mathematik",
                "Studienkommission für Numerische Mathematik",
                "Arbeitsgruppe",
            ],
        },
        "Institute of Applied Geometry",
    ]
    assert map_organization_to_asjc_codes(units) == [2608]


def test_unordered_branches_do_not_assemble_a_discipline_phrase() -> None:
    units = {
        "type": "unordered",
        "value": ["Natural Language", "Processing", "Department of Clinical Pharmacy"],
    }
    assert map_organization_to_asjc_codes(units) == [3611]
