# Copyright © 2026 TU Wien

"""Infer ASJC subject evidence from staff organizations and academic roles."""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from collections.abc import Iterable
from typing import Any

from acib.common.asjc_refinements import (
    is_administrative_unit,
    lacks_general_asjc_equivalent,
    match_organization_asjc,
)

ASJC_PARENT_LABELS = {
    1100: "Agricultural and Biological Sciences",
    1200: "Arts and Humanities",
    1300: "Biochemistry, Genetics and Molecular Biology",
    1400: "Business, Management and Accounting",
    1500: "Chemical Engineering",
    1600: "Chemistry",
    1700: "Computer Science",
    1800: "Decision Sciences",
    1900: "Earth and Planetary Sciences",
    2000: "Economics, Econometrics and Finance",
    2100: "Energy",
    2200: "Engineering",
    2300: "Environmental Science",
    2400: "Immunology and Microbiology",
    2500: "Materials Science",
    2600: "Mathematics",
    2700: "Medicine",
    2800: "Neuroscience",
    2900: "Nursing",
    3000: "Pharmacology, Toxicology and Pharmaceutics",
    3100: "Physics and Astronomy",
    3200: "Psychology",
    3300: "Social Sciences",
    3400: "Veterinary",
    3500: "Dentistry",
    3600: "Health Professions",
}

_ACADEMIC_ROLE_PREFIX = re.compile(
    r"^(?:(?:(?:associate|assistant|fellow) )?(?:professor(?:in)?|prof)(?: fh)? (?:fur|of)"
    r"|hochschullehrer(?:in)?(?: fur)?|wissenschaftlich(?:e|er) mitarbeiter(?:in)?) "
)
_ROLE_SUBJECT_CODES: dict[str, tuple[int, ...]] = {
    "architectural theory": (2216,),
    "architekturtheorie": (2216,),
    "bauphysik": (2215,),
    "bodenforschung": (1111,),
    "building physics": (2215,),
    "bauwirtschaft and baumanagement": (2000, 2215),
    "bauwirtschaft und baumanagement": (2000, 2215),
    "computer science": (1700,),
    "conservation and restoration": (1206,),
    "construction economics and management": (2000, 2215),
    "corporate social responsibility": (1400,),
    "digital marketing": (1406,),
    "drone programming": (1712, 2202),
    "elektrotechnik": (2208,),
    "ernahrungswissenschaften": (2916,),
    "erp technologien": (1404, 1710),
    "finanzierung rechnungswesen und wirtschaftsprufung": (1402, 2003),
    "geodasie und geoinformation": (1903,),
    "geodesy and geoinformation": (1903,),
    "geschichte": (1202,),
    "history": (1202,),
    "immobilienokonomie": (2000,),
    "informatik": (1700,),
    "informationssysteme fur energie and immobilienmanagement": (1710,),
    "intelligent transport systems": (3313,),
    "intelligent transportation systems": (3313,),
    "intelligente verkehrssysteme": (3313,),
    "internationale wirtschaft": (2000,),
    "it law and standardisation": (3308,),
    "it law and standardization": (3308,),
    "kommunikationsmanagement": (3315,),
    "konservierung and restaurierung": (1206,),
    "konservierung und restaurierung": (1206,),
    "konstruktion additive fertigung laborleiter": (2209, 2210),
    "kulturmanagement and kulturwissenschaften": (1400, 3316),
    "marketing": (1406,),
    "marketing and customer experience": (1406,),
    "maschinenbau": (2210,),
    "maschinenbau and digitalisierung": (1706, 2210),
    "mathematik und statistik": (2600, 2613),
    "mechanical engineering": (2210,),
    "medizin": (2700,),
    "molekularbiologie": (1312,),
    "nachhaltigkeitsmanagement": (1400,),
    "neurologie": (2728,),
    "nutrition science": (2916,),
    "nutrition sciences": (2916,),
    "signal processing": (1711,),
    "signalverarbeitung": (1711,),
    "soil science": (1111,),
    "strategische unternehmensfuhrung": (1408,),
    "strategisches management": (1408,),
    "systematic theology and ethics": (1212,),
    "systematische theologie und ethik": (1212,),
    "unternehmerische gesellschaftsverantwortung": (1400,),
    "visual communication": (1213, 3315),
    "visuelle kommunikation": (1213, 3315),
    "wirtschaftsinformatik": (1404, 1710),
    "wirtschaftsrecht": (3308,),
    (
        "bachelor and master sport kultur and veranstaltungsmanagement sports culture and "
        "event management"
    ): (1400, 1409),
    "bachelorstudiengang agrartechnologie und digital farming": (1100, 1706),
    "bachelorstudiengang allgemeine gesundheits and krankenpflege": (2900,),
    "bachelorstudiengang gesundheits and krankenpflege": (2900,),
    "bachelorstudiengang industrielle kreislaufwirtschaft": (2209, 2311),
    "bachelorstudiengang robotik": (2207,),
    "bachelorstudiengang wirtschaftsberatung": (1400,),
    "betriebswirtschaftslehre": (1400,),
    "business process management": (1803,),
    "coding and digital design": (1712,),
    "coding and digital design projekt ai4green": (1702, 1712, 2105),
    "complex systems and network science": (2607, 2613, 3109),
    "computational educational psychology": (3204,),
    "data science and intelligent analytics": (1700,),
    "design intelligences": (1702, 1709),
    ("digital and social media marketing and of data driven marketing analysis"): (1406,),
    "economic transformation and complexity": (2002,),
    "embedded systems and edge ai": (1702, 1708),
    "energie and nachhaltigkeitsmanagement": (2105,),
    "energiemanagement": (2100,),
    ("energy and sustainability management energie and nachhaltigkeitsmanagement"): (2105,),
    "englisch": (3310,),
    "erp systeme and geschaftsprozessmanagement": (1404, 1710),
    "esg and its applications in business": (1400,),
    "esg reporting sustainable finance": (1402, 2003),
    "facility and immobilienmanagement": (1400,),
    "facility and real estate management": (1400,),
    "fakultat sicherheit": (3311,),
    "game theory and evolutionary dynamics": (2604,),
    "hr management in practice": (1407,),
    "human rights and technology": (3308,),
    "information retrieval and data science": (1702, 1710),
    "institut fur accounting and real estate": (1400, 1402),
    "institut fur sicherheitsforschung": (3311,),
    "institut fur sprachen": (3310,),
    "institut fur sustain and estate": (1400, 2105),
    "institut sport and sustainable development": (3303,),
    "intelligent systems and sustainable industries": (1702,),
    "international and diversity marketing": (1406,),
    "leadership and business management": (1408,),
    "leadership capabilities": (1407,),
    "management consulting": (1408,),
    "masterstudiengang health care informatics": (2718,),
    "masterstudiengang strategisches sicherheitsmanagement": (3311,),
    "mathematik and technische informatik": (1700, 2600),
    "medien and kommunikationsmanagement": (3315,),
    "more than human design and regenerative ai": (1702, 1709),
    "project management and the agile approach": (1408,),
    "quantum information": (3100,),
    "regulatory technology": (1802, 3308),
    "sap": (1404,),
    "smart products and ai driven development": (1702, 2209),
    "spanisch": (3310,),
    "supply chains and processes": (1803,),
    "unternehmensfuhrung entrepreneurship and controlling": (1402, 1408),
    "wirtschaftsingenieurwesen": (2209,),
    "wirtschaftsingenieurwesen smart products and ai driven development": (1702, 2209),
    "wirtschaftspsychologie": (3202,),
    "wirtschaftspsychologie and management": (1400, 3202),
}
_EXPLICIT_ROLE_CODES: dict[str, tuple[int, ...]] = {
    (
        "leiter bachelorstudiengang business consultancy international "
        "leiter masterstudiengang business consultancy international"
    ): (1400,),
    (
        "leiter bachelorstudiengang mechatronik and mikrosystemtechnik "
        "leiter masterstudiengang mechatronik"
    ): (2200,),
    (
        "leiter bachelorstudiengang wirtschaftsberatung "
        "leiter bachelorstudiengang journalismus and unternehmenskommunikation"
    ): (1400, 3315),
    (
        "stv studiengangsleiterin bachelor and master sport kultur and veranstaltungsmanagement "
        "sports culture and event management"
    ): (1400, 1409),
    (
        "stv studiengangsleiterin bachelor marketing and kommunikationsmanagement "
        "master digital marketing"
    ): (1406, 3315),
    ("academic head head of institute physiotherapy programme director physiotherapy"): (3612,),
    (
        "akademischer produktentwickler hochschullehrer fur betriebswirtschaftslehre and "
        "datenbasierte unternehmensfuhrung datenschutzbeauftragter"
    ): (1400,),
    "bildungsmanagerin bachelorstudiengang gesundheits and krankenpflege": (2900,),
    (
        "experte hochschullehreservice und kompetenzzentrum fur lehr lernentwicklung und "
        "bildungsangebote learn"
    ): (3304,),
    (
        "expertin hochschullehreservice und kompetenzzentrum fur lehr lernentwicklung und "
        "bildungsangebote learn"
    ): (3304,),
    "ext lehre lehre kpj": (2700,),
    "ext lehre lehrender in lehrkrankenhaus lehre kpj": (2700,),
    "externe betreuerin von abschlussarbeiten lehre kpj": (2700,),
    (
        "fachbereichsleiterin gestaltung studiengangsleiterin ba intermedia und "
        "studiengangsleiterin ma design und creative leadership"
    ): (1213, 3315),
    "fachkoordinaton social skills senior lecturer researcher": (3304,),
    (
        "fachverantwortlicher hochschuldidaktik service und kompetenzzentrum fur lehr "
        "lernentwicklung und bildungsangebote learn"
    ): (3304,),
    "hauptlehroffizier and forscher fuhrungslehre": (1407,),
    "hauptlehroffizier and forscher logistik": (1803,),
    "hauptlehroffizier fremdsprachen hlo frspra": (3310,),
    "hauptlehroffizier taktik and versorgung hlo taktik and vers": (1803,),
    (
        "head josef ressel centre recovery strategies for textiles restex josef ressel "
        "zentrum verwertungsstrategien fur textilien restex"
    ): (1506, 2311),
    "head of center for production robotics and automation": (2207, 2209),
    "hlo doz it grundlagen": (1700,),
    "hochschuldidaktikerin": (3304,),
    "hochschuldidaktikerin tell center": (3304,),
    "informationstechnik projektmanagement fachbereichsleiter": (1700,),
    "josef ressel zentrum verwertungsstrategien fur textilien restex": (1506, 2311),
    "junior researcher leadership and business management": (1408,),
    "junior researchercenter for digital health and social innovation": (2718, 3306),
    (
        "klinische und gesundheitspsychologin und psychotherapeutin beauftragte fur "
        "studentische frauenfragen"
    ): (3202, 3203),
    "kompetenzfeldleiter cloud service and security": (1705,),
    "kompetenzfeldleiter social skills and communication": (3315,),
    "kompetenzfeldleiter sports engineering biomechanics and ergonomics": (2204, 3307),
    "koordinator pflegeforschung": (2922,),
    "lehrb lehre kpj": (2700,),
    "lehre kpj": (2700,),
    "lehre und forschung pflegewissenschaft hochschulentwicklung": (2900,),
    (
        "lehre und forschung pflegewissenschaft wissenschaftliches mitglied des "
        "institutionellen ethikboards hochschulentwicklung"
    ): (2900,),
    "lehrende institut fur sprachen": (3310,),
    "lehrender in lehrkrankenhaus lehre kpj": (2700,),
    "lehrender institut fur sprachen": (3310,),
    "lehrgangsleiter app web development senior lecturer researcher": (1712,),
    (
        "lehrgangsleiter cancer nursing notfallpflege wundmanagement sowie kontinenz und "
        "stomaberatung leiter itz"
    ): (2902, 2907, 2917),
    (
        "lehrgangsleiterin anasthesiepflege intensivpflege kinderintensivpflege pflege bei "
        "nierenersatztherapie upgrade akademische pflegelehrgange"
    ): (2902, 2906, 2919),
    "lehrunteroffizier ikt and leitbediener luo ikt and lb": (1700,),
    "leiter bachelor softwaretechnik and digitaler systembau": (1712,),
    "leiter bachelorstudiengang industrielle kreislaufwirtschaft": (2209, 2311),
    "leiter bachelorstudiengang produktmarketing and projektmanagement": (1400, 1406),
    "leiter bachelorstudiengang robotik": (2207,),
    "leiter des bachelorstudiengangs film tv und streaming": (1400,),
    "leiter des forschungszentrums human centred technologies": (1709,),
    "leiter doz ikt sicherheit": (1700,),
    "leiter doz it grundlagen": (1700,),
    (
        "leiter fakultat sicherheit bachelorstudiengang polizeiliche fuhrung leiter "
        "lehrgang padagogisch didaktischer lehrgang fur lehrende des exekutivdienstes"
    ): (3304,),
    "leiter forschungszentrum mikrotechnik": (2200,),
    "leiter institut fur sicherheitsforschung": (3311,),
    "leiter masterstudiengang eco design": (2305,),
    "leiter masterstudiengang produktmarketing and innovationsmanagement": (1405, 1406),
    "leiter teaching and learning center hochschuldidaktiker lektor": (3304,),
    (
        "leiterin bachelorstudiengang allgemeine gesundheits and krankenpflege leiterin "
        "lehrgang basales and mittleres pflegemanagement leiterin lehrgang praxisanleitung"
    ): (2900, 2911),
    "leiterin bachelorstudiengang gesundheits and krankenpflege": (2900,),
    (
        "leiterin fachbereich soziales and gesundheit joint leadership and kompetenzfeld "
        "gesundheits und krankenpflege"
    ): (2900,),
    (
        "leiterin fachbereich soziales and gesundheit joint leadership and kompetenzfeld "
        "soziale arbeit studiengangsleiterin masterstudiengang soziale arbeit"
    ): (3300,),
    ("leiterin institut fur sprachen leiterin vorbereitungslehrgang bachelor"): (3310,),
    "leiterin language center": (3310,),
    (
        "leiterin masterstudiengang health care informatics leitung arbeitsausschuss fur "
        "internationales"
    ): (2718,),
    (
        "leitung forschung und entwicklung wissenschaftliches und biometrisches mitglied "
        "des institutionellen ethikboards hochschulentwicklung"
    ): (2613,),
    "leitung institut fur accounting and real estate": (1400, 1402),
    "leitung masterstudiengang strategisches sicherheitsmanagement": (3311,),
    (
        "leitung masterstudiengang wirtschaftsingenieur leitung bachelorstudiengang "
        "wirtschaftsingeneur"
    ): (1400, 2200),
    ("lektor fachbereichsleiter fur informationstechnik vertiefung methodenkompetenz"): (1700,),
    "lektor fachbereichsleiter projektmanagement projektmanagement und it": (1408,),
    "lektorin universitatssprachlehrerin": (3310,),
    "lektorin universitatssprachlehrerin senior lecturer": (3310,),
    "mitarbeiterin lehre kpj": (2700,),
    (
        "professor fh fur sportmanagement and sportsoziologie leiter institut sport and "
        "sustainable development"
    ): (1400, 3312),
    "projekt hausliche gewalt": (2913,),
    ("projektmitarbeiter bachelorstudiengang agrartechnologie und digital farming"): (1100, 1706),
    "referatsleiter and forscher and hauptlehroffizier fuhrungslehre": (1407,),
    "referatsleiter and forscher and hauptlehroffizier logistik": (1803,),
    ("referentin und wissenschaftliche mitarbeiterin qualitatsentwicklung studium und " "lehre"): (
        3304,
    ),
    "senior lecturer universitatssprachlehrerin": (3310,),
    (
        "stadt wien stiftungsprofessur fur kreislaufwirtschaft und transformative "
        "geschaftsmodelle"
    ): (1408, 2308),
    (
        "studiengangsleiter bachelor and master energy and sustainability management "
        "energie and nachhaltigkeitsmanagement facility and real estate management "
        "facility management and immobilienwirtschaft institut fur sustain and estate"
    ): (1400, 2000, 2105, 2215),
    ("studiengangsleiter bachelor and master international business management"): (1403,),
    (
        "studiengangsleiter bachelor drone engineering wirtschaftsingenieurwesen master "
        "erp systeme and geschaftsprozessmanagement smart products and ai driven "
        "development"
    ): (1404, 1702, 1710, 2202, 2209),
    (
        "studiengangsleiter bachelor leadership and business management "
        "wirtschaftspsychologie and management master corporate transformation management"
    ): (1408, 3202),
    (
        "studiengangsleiter bachelor marketing and kommunikationsmanagement master digital "
        "marketing"
    ): (1406, 3315),
    (
        "studiengangsleiter bachelor sports engineering and ergonomics studiengangsleiter "
        "master sports technology"
    ): (2210, 3307),
    "studiengangsleiter bachelorstudiengang gesundheits und krankenpflege": (2900,),
    ("studiengangsleiter und institutsleiter ltg fh mastg militarische fuhrung"): (3300,),
    (
        "studiengangsleiterin bachelor and master sport kultur and "
        "veranstaltungsmanagement sports culture and event management"
    ): (1400, 1409),
    "studiengangsleiterin bachelorstudiengang soziale arbeit": (3300,),
    ("studiengangsleitung bachelorstudiengang agrartechnologie und digital farming"): (1100, 1706),
    ("stv leiterin des kollegiums studiengangsleiterin projektmanagement und it"): (1408, 1700),
    (
        "stv leitung international office koordinator fur eu projekte lektor fur "
        "politikwissenschaft"
    ): (3320,),
    (
        "stv studiengangsleiter bachelor and master energy and sustainability management "
        "energie and nachhaltigkeitsmanagement facility and real estate management "
        "facility management and immobilienwirtschaft institut fur sustain and estate"
    ): (1400, 2000, 2105, 2215),
    ("stv studiengangsleiter bachelor and master international business management"): (1403,),
    (
        "stv studiengangsleiterin leadership and business management "
        "wirtschaftspsychologie and management"
    ): (1408, 3202),
    ("teaching and research assistantcenter for digital health and social innovation"): (
        2718,
        3306,
    ),
    "universitatssprachlehrerin": (3310,),
    (
        "vizerektorin stv studiengangsleiterin wirtschaftsingenieurwesen professorin fh "
        "fur wirtschaftsingenieurwesen"
    ): (2209,),
    (
        "wissenschaftliche mitarbeiter innen junior researcher team junior researcher "
        "junior researcherjosef ressel zentrum fur wissensunterstutzte visuelle "
        "datenanalyse in der industriellen produktion"
    ): (1706, 1709, 2209),
    (
        "wissenschaftliche mitarbeiter innen teaching and research assistant team teaching "
        "and research assistant teaching and research assistantjosef ressel zentrum fur "
        "wissensunterstutzte visuelle datenanalyse in der industriellen produktion"
    ): (1706, 1709, 2209),
    (
        "wissenschaftliche mitarbeiterin hochschuldidaktikerin arbeitsausschuss fur "
        "didaktik stellvertretende vorsitzende betriebsrat"
    ): (3304,),
    (
        "wissenschaftliche mitarbeiterin institut fur accounting and real estate "
        "ersatzmitglied betriebsrat"
    ): (1400, 1402),
    "wissenschaftlicher mitarbeiter projekt ai4green": (1702, 2105),
}
_CONTEXTUAL_ROLE_CODES: dict[tuple[str, str], tuple[int, ...]] = {
    ("fh kufstein", "produktentwicklung"): (2210,),
    ("fh kufstein", "leiter institut fur grenzuberschreitende restrukturierung"): (1408,),
    ("fh kufstein", "professor fh fur kommunikationsmanagement"): (1406, 3315),
    ("it u interdisciplinary transformation university austria", "security"): (1705, 2213),
}
_ROLE_SUBJECT_PHRASES = (
    ((3308,), re.compile(r"\b(?:wirtschaftsrecht|business law)\b")),
    ((3306,), re.compile(r"\b(?:klinische soziale arbeit|clinical social work)\b")),
    ((3304,), re.compile(r"\b(?:weiterbildungsforschung|continuing education research)\b")),
    (
        (1708, 2208),
        re.compile(
            r"\b(?:angewandte elektronik (?:und|and) technische informatik"
            r"|applied electronics and technical informatics)\b"
        ),
    ),
    ((2204,), re.compile(r"\bclinical engineering\b")),
    (
        (1408,),
        re.compile(
            r"\b(?:(?:studiengangsleiter(?:in)?|progra(?:m|mm) director) "
            r"digital transformation management)\b"
        ),
    ),
    (
        (1403,),
        re.compile(
            r"\b(?:programmleiter(?:in)?|progra(?:m|mm) director) "
            r"(?:intercultural management|interkulturelles management)\b"
        ),
    ),
    ((3320,), re.compile(r"\b(?:politikwissenschaft(?:en)?|political science)\b")),
    ((2308,), re.compile(r"\b(?:umweltmanagement|environmental management)\b")),
    ((3603,), re.compile(r"\b(?:musiktherapie|music therapy)\b")),
    ((3609,), re.compile(r"\b(?:ergotherapie|occupational therapy)\b")),
    ((1211,), re.compile(r"\b(?:medizinethik|medical ethics|bioethik|bioethics)\b")),
    ((1400, 3304), re.compile(r"\b(?:wirtschaftspadagogik|business education)\b")),
    ((1408, 3321), re.compile(r"\b(?:public management|offentliches management)\b")),
    (
        (2002,),
        re.compile(
            r"\b(?:corporate management and economics"
            r"|unternehmensfuhrung (?:und|and) wirtschaftswissenschaften)\b"
        ),
    ),
    ((3315,), re.compile(r"\b(?:kommunikationsmanagement|communications? management)\b")),
    ((1404, 1710), re.compile(r"\b(?:digital business|digitale geschaftsmodelle)\b")),
    ((1400, 1408), re.compile(r"\b(?:entrepreneurship|unternehmensgrundung)\b")),
    ((1709,), re.compile(r"\b(?:user experience design|gestaltung der nutzererfahrung)\b")),
    ((2718,), re.compile(r"\b(?:telemedizin|telemedicine|e ?health)\b")),
    (
        (1106,),
        re.compile(r"\b(?:lebensmittelqualitatsmanagement|food quality management)\b"),
    ),
    (
        (2600, 3304),
        re.compile(r"\b(?:mathematikdidaktik|didaktik der mathematik|mathematics education)\b"),
    ),
)


def map_institute_to_subjects(inst_name: Any) -> list[str]:
    """Return broad Scopus subject labels for an organization value.

    :param inst_name: Structured or serialized organization information.
    :return: Sorted labels for the inferred ASJC parents.
    """
    codes = map_organization_to_asjc_codes(inst_name)
    labels = {ASJC_PARENT_LABELS.get(parent_code(code)) for code in codes}
    return sorted(label for label in labels if label)


def map_organization_to_asjc_codes(
    value: object, *, university_name: str | None = None
) -> list[int]:
    """Classify independent units and use the most informative level of each hierarchy.

    :param value: Structured or serialized organization information.
    :param university_name: Institution for verified institution-specific units.
    :return: Sorted, distinct ASJC codes supported by the organization evidence.
    """
    university = normalize_organization_name(university_name or "")
    codes, _ = _organization_code_sets(value, university)
    return sorted(codes)


def _organization_code_sets(value: object, university: str) -> tuple[set[int], bool]:
    """Classify each independent path and detect pre-audit organization evidence.

    :param value: Structured or serialized organization information.
    :param university: Normalized institution name.
    :return: Current organization codes and whether a path had pre-audit codes.
    """
    current: set[int] = set()
    had_organization_evidence = False
    for path in _organization_paths(value):
        if is_administrative_unit(path[-1], university=university):
            continue
        current.update(_classify_path(path, university))
        if not had_organization_evidence:
            had_organization_evidence = bool(_classify_path(path, university, include_audit=False))
    return current, had_organization_evidence


def map_staff_to_asjc_codes(
    organization_evidence: object,
    *,
    person_role: object,
    university_name: str | None = None,
) -> list[int]:
    """Combine established organization evidence with explicit role evidence.

    :param organization_evidence: The existing organization and faculty input values.
    :param person_role: Unmodified Staff role.
    :param university_name: Institution for verified context-dependent evidence.
    :return: Sorted unique subject codes, preserving the safeguard for role-only evidence.
    """
    university = normalize_organization_name(university_name or "")
    organization_codes, had_organization_evidence = _organization_code_sets(
        organization_evidence, university
    )
    role_codes = _explicit_staff_role_codes(person_role, university)
    if organization_codes and had_organization_evidence:
        return sorted(organization_codes | role_codes)
    # Keep the separate safeguard for previously role-only classifications.
    if organization_codes.issuperset(role_codes):
        return sorted(organization_codes)
    return sorted(role_codes)


def _explicit_staff_role_codes(person_role: object, university: str) -> set[int]:
    """Resolve explicit roles first, then match bounded subjects in role segments.

    :param person_role: Unmodified Staff role.
    :param university: Normalized institution name.
    :return: Specific evidence reported in the role.
    """
    if not isinstance(person_role, str):
        return set()
    role = normalize_organization_name(person_role)
    if contextual := _CONTEXTUAL_ROLE_CODES.get((university, role)):
        return set(contextual)
    if explicit := _EXPLICIT_ROLE_CODES.get(role):
        return set(explicit)
    codes: set[int] = set()
    for segment in person_role.split("|"):
        normalized = normalize_organization_name(segment)
        subject, count = _ACADEMIC_ROLE_PREFIX.subn("", normalized, count=1)
        if count:
            codes.update(
                _CONTEXTUAL_ROLE_CODES.get(
                    (university, subject), _ROLE_SUBJECT_CODES.get(subject, ())
                )
            )
        for phrase_codes, pattern in _ROLE_SUBJECT_PHRASES:
            if pattern.search(normalized):
                codes.update(phrase_codes)
    return codes


def _organization_paths(value: object) -> Iterable[tuple[str, ...]]:
    """Retain ordered paths while treating other organization labels as separate units.

    :param value: A label, hierarchy, collection, or serialized organization cell.
    :return: Normalized paths in broad-to-specific order.
    """
    parsed = parse_literal(value)
    if isinstance(parsed, dict) and parsed.get("type") == "ordered":
        if path := tuple(filter(None, map(normalize_organization_name, extract_names(parsed)))):
            yield path
    elif isinstance(parsed, dict) and "value" in parsed:
        yield from _organization_paths(parsed["value"])
    elif isinstance(parsed, (list, tuple, set)):
        for item in parsed:
            yield from _organization_paths(item)
    else:
        for name in extract_names(parsed):
            if label := normalize_organization_name(name):
                yield (label,)


def _classify_path(
    path: tuple[str, ...], university: str, *, include_audit: bool = True
) -> set[int]:
    """Use direct evidence first and inherit only an unambiguous general field.

    :param path: Normalized path ending in the observed unit.
    :param university: Normalized institution name.
    :param include_audit: Enable audited additions and exclusions.
    :return: Supported codes, or no codes for an administrative or ambiguous unit.
    """
    leaf = path[-1]
    if is_administrative_unit(leaf, university=university, include_audit=include_audit):
        return set()
    if codes := match_organization_asjc(
        leaf, university, ancestors=path[:-1], include_audit=include_audit
    ):
        return set(codes)
    if lacks_general_asjc_equivalent(leaf):
        return set()
    for label in reversed(path[:-1]):
        if is_administrative_unit(
            label, university=university, include_audit=include_audit
        ) or lacks_general_asjc_equivalent(label):
            return set()
        if codes := match_organization_asjc(label, university, allow_institution_rule=False):
            parents = {parent_code(code) for code in codes}
            return parents if len(parents) == 1 else set()
    return set()


def organization_names(value: Any) -> list[str]:
    """Extract unique organization names from structured or serialized labels.

    :param value: Organization labels or paths.
    :return: Unique names in input order.
    """
    return list(dict.fromkeys(extract_names(parse_literal(value))))


def parse_literal(value: Any) -> Any:
    """Parse a JSON or Python-literal cell without executing expressions.

    :param value: Structured or serialized cell value.
    :return: Parsed value, original text, or ``None`` for missing data.
    """
    if value is None or isinstance(value, (dict, list, tuple, set)):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>"}:
        return None
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(text)
        except (TypeError, ValueError, SyntaxError):
            continue
    return text


def extract_names(value: Any) -> Iterable[str]:
    """Walk a parsed organization value and yield its nonempty names.

    :param value: Parsed organization data.
    :return: The names in the supplied structure.
    """
    if isinstance(value, dict):
        if "value" in value:
            yield from extract_names(value["value"])
        elif "name" in value:
            yield from extract_names(value["name"])
        else:
            for item in value.values():
                yield from extract_names(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from extract_names(item)
    elif isinstance(value, str) and (text := value.strip()):
        yield text


def normalize_organization_name(value: str) -> str:
    """Normalize accents, case, and separators for organization word matches.

    :param value: An organization or institution name.
    :return: Normalized name with single-space token boundaries.
    """
    normalized = unicodedata.normalize("NFKD", value)
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    normalized = normalized.lower().replace("&", " and ").replace("ß", "ss")
    return re.sub(r"[^a-z0-9]+", " ", normalized).strip()


def parent_code(code: int) -> int:
    """Return the general ASJC category represented by a code.

    :param code: An ASJC category code.
    :return: Its hundred-level parent, or the input if it has no such parent.
    """
    return (code // 100) * 100 if code >= 1000 else code
