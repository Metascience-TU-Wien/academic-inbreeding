# Copyright © 2026 TU Wien

"""Infer ASJC subject evidence from organization and faculty names."""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

ASJC_PARENT_LABELS = {
    1100: "Agricultural and Biological Sciences",
    1200: "Arts and Humanities",
    1300: "Biochemistry, Genetics and Molecular Biology",
    1400: "Business, Management and Accounting",
    1500: "Chemical Engineering",
    1600: "Chemistry",
    1700: "Computer Science",
    1800: "Decision Sciences",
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
    3600: "Health Professions",
}


@dataclass(frozen=True, slots=True)
class OrganizationRule:
    """Associate organization keywords with ASJC codes.

    :param keywords: Label fragments or, for whole-word rules, individual words.
    :param codes: ASJC codes contributed by this rule.
    :param require_all: Require every keyword to match instead of any one.
    :param whole_words: Match individual normalized words without fuzzy matching.
    """

    keywords: tuple[str, ...]
    codes: tuple[int, ...]
    require_all: bool = False
    whole_words: bool = False


_SPECIFIC_ORGANIZATION_CODES: dict[str, tuple[int, ...]] = {
    "universitatsklinik fur kinder und jugendheilkunde": (2735,),
    "universitatsklinik fur neurologie": (2728,),
    "universitatsklinik fur anasthesie allgemeine intensivmedizin und schmerztherapie": (
        2703,
        2706,
    ),
    "universitatsklinik fur dermatologie": (2708,),
    "klinisches institut fur pathologie": (2734,),
    "universitatsklinik fur psychiatrie und psychotherapie": (2738,),
    "institut fur slawistik": (1200, 1203, 1208),
    "fb slawistik": (1200, 1203, 1208),
    "institut fur romanistik": (1200, 1203, 1208),
    "institut fur pharmazeutische wissenschaften": (3000, 3003),
    "department fur pharmazeutische wissenschaften": (3000, 3003),
    # Exact staff organization labels; do not extend these codes to parent units.
    "universitatsklinik fur frauenheilkunde": (2729,),
    "universitatsklinik fur frauenheilkunde und geburtshilfe": (2729,),
    "universitatsklinik fur urologie": (2748,),
    "universitatsklinik fur augenheilkunde und optometrie": (2731, 3610),
    "universitatsklinik fur hals nasen und ohrenheilkunde kopf und halschirurgie": (2733,),
    "universitatsklinik fur hals nasen und ohrenheilkunde": (2733,),
    "universitatsklinik fur dermatologie und venerologie": (2708,),
    "abteilung fur anatomie": (2702,),
    "klinische abteilung fur endokrinologie und diabetologie": (2712,),
    "klinische abteilung fur onkologie": (2730,),
    "klinische abteilung fur allgemein viszeral und transplantationschirurgie": (2746, 2747),
    "klinische abteilung fur anasthesiologie und intensivmedizin 1": (2703, 2706),
    "institut fur philosophie": (1211,),
    "institut fur geschichte": (1202,),
    "institut fur archaologien": (1204, 3302),
    "institut fur bildungswissenschaft": (3304,),
    "institute of discrete mathematics and geometry": (2607, 2608),
    "institut fur diskrete mathematik": (2607,),
    "institute of energy systems and electrical drives": (2208,),
    "institute of powertrain and automotive technology": (2203,),
    "research unit of powertrains and automotive technology": (2203,),
    "research unit of technical electrochemistry": (1603,),
    "institut fur molekularbiologie": (1312,),
    "lehrstuhl fur molekularbiologie und biochemie": (1303, 1312),
    "atomic and subatomic physics": (3106, 3107),
    "institut fur artificial intelligence und cybersecurity": (1702,),
    "institute of software engineering and artificial intelligence": (1702, 1712),
    "center for artificial intelligence": (1702,),
}

_BIOPHYSICS_TERMS = frozenset({"biophysik", "biophysics"})
_BIOPHYSICS_ASJC_CODE = 1304
_PHYSICS_ASJC_CODE = 3100

# These labels describe management of a specific domain or administrative work,
# not strategy and management as a research subject.
_NON_BUSINESS_MANAGEMENT_CODES: dict[str, tuple[int, ...]] = {
    "hydrobiologie und gewassermanagement": (1104, 2300, 2312),
    "universitatsbibliothek medien lizenz und datenmanagement": (3300, 3309),
    "oe studienmanagement": (),
    "veranstaltungsmanagement": (),
}


ORGANIZATION_RULES: tuple[OrganizationRule, ...] = (
    # Hochschule Campus Wien department-level evidence. These four-digit
    # general-category codes follow the existing organization inference model.
    OrganizationRule(
        ("applied life sciences",),
        (1300, 1500, 1600, 1700, 2300, 2400, 2500),
        require_all=True,
    ),
    OrganizationRule(("bauen und gestalten",), (2100, 2200, 2300), require_all=True),
    OrganizationRule(("gesundheitswissenschaften",), (2700, 2900, 3600), require_all=True),
    OrganizationRule(
        ("angewandte pflegewissenschaft",),
        (2700, 2900, 3600),
        require_all=True,
    ),
    OrganizationRule(("sozialwissenschaften",), (1400, 3200, 3300), require_all=True),
    OrganizationRule(("technik",), (1700, 2100, 2200, 2500), require_all=True),
    OrganizationRule(
        ("verwaltung wirtschaft sicherheit politik",),
        (1400, 1800, 2000, 3300),
        require_all=True,
    ),
    # FH Salzburg, Kuchl Campus: sustainability-focused design/engineering
    # department covering renewable materials, construction/renovation,
    # circular design, and circular economy. This is not generic visual design.
    OrganizationRule(
        ("design", "green", "engineering"),
        (1107, 2105, 2205, 2215, 2305, 2311, 2500),
        require_all=True,
    ),
    OrganizationRule(
        ("kuchl", "sustainability"),
        (1107, 2105, 2205, 2215, 2305, 2311, 2500),
        require_all=True,
    ),
    # Broad business faculty context. Do not infer economics/finance from the
    # faculty label alone, because that weakens downstream disambiguation by
    # making too many candidate clusters ASJC-compatible.
    OrganizationRule(("fakultat", "wirtschaft"), (1400,), require_all=True),
    OrganizationRule(("faculty", "business"), (1400, 2000), require_all=True),
    OrganizationRule(("school", "business"), (1400, 2000), require_all=True),
    OrganizationRule(("wirtschaft",), (1400,)),
    OrganizationRule(("business",), (1400,)),
    OrganizationRule(("betriebswirtschaft",), (1400,)),
    OrganizationRule(("volkswirtschaft",), (2000,)),
    OrganizationRule(("economics",), (2000,)),
    OrganizationRule(("econometrics",), (2002,)),
    OrganizationRule(("finance",), (2000, 2003)),
    OrganizationRule(("finanz",), (2000, 2003)),
    OrganizationRule(
        ("bank", "banking", "banken", "bankwesen", "bankwirtschaft", "bankmanagement"),
        (2000, 2003),
        whole_words=True,
    ),
    OrganizationRule(("accounting",), (1402,)),
    OrganizationRule(("rechnungswesen",), (1402,)),
    OrganizationRule(("unternehmensrechnung",), (1402,)),
    OrganizationRule(("controlling",), (1402,)),
    OrganizationRule(("leadership",), (1400, 1407, 1408)),
    OrganizationRule(("human", "resource"), (1407,), require_all=True),
    OrganizationRule(("marketing",), (1406,)),
    OrganizationRule(("marktforschung",), (1406,)),
    OrganizationRule(("e commerce",), (1400, 1406)),
    OrganizationRule(("entrepreneurship",), (1400,)),
    OrganizationRule(("innovation",), (1400, 1405)),
    OrganizationRule(("recht",), (3308,)),
    OrganizationRule(("law",), (3308,), whole_words=True),
    OrganizationRule(("steuerrecht",), (3308,)),
    OrganizationRule(("tax",), (2000, 3308)),
    OrganizationRule(("nachhaltigkeit",), (2300,)),
    OrganizationRule(("sustainability",), (2300,)),
    OrganizationRule(("lebensmittelwissenschaft",), (1100,)),
    OrganizationRule(("food", "science"), (1100,), require_all=True),
    OrganizationRule(("personliche", "kompetenzentwicklung"), (1400, 1407), require_all=True),
    OrganizationRule(("personal", "development"), (1400, 1407), require_all=True),
    # Existing broad rules retained from the original mapping.
    OrganizationRule(("theologie",), (1200,)),
    OrganizationRule(("religion",), (1200,)),
    OrganizationRule(("philosophie",), (1200,)),
    OrganizationRule(("geschichte",), (1200,)),
    OrganizationRule(("institut fur osteuropaische geschichte",), (1202,)),
    OrganizationRule(("germanistik",), (1200,)),
    OrganizationRule(("anglistik",), (1200,)),
    OrganizationRule(("musik",), (1200,)),
    OrganizationRule(("kunst",), (1200,)),
    OrganizationRule(("architektur",), (1200, 2200)),
    OrganizationRule(("soziologie",), (3300,)),
    OrganizationRule(("politikwissenschaft",), (3300,)),
    OrganizationRule(("institut fur politikwissenschaft",), (3312, 3320)),
    OrganizationRule(("institut fur staatswissenschaft",), (3312, 3320)),
    OrganizationRule(("kommunikationswissenschaft",), (3300,)),
    OrganizationRule(("padagog",), (3300,)),
    OrganizationRule(("psychologie",), (3200,)),
    OrganizationRule(("institut fur physiologie",), (1314, 2737)),
    OrganizationRule(("medizin",), (2700,)),
    OrganizationRule(("klinik",), (2700,)),
    OrganizationRule(("chirurgie",), (2700,)),
    OrganizationRule(("radiologie",), (2700,)),
    OrganizationRule(("pathologie",), (2700,)),
    OrganizationRule(("biologie",), (1100,)),
    OrganizationRule(("biotechnologie",), (1300,)),
    OrganizationRule(("mikrobiologie",), (1100,)),
    OrganizationRule(("chemie",), (1600,)),
    OrganizationRule(("mathematik",), (2600,)),
    OrganizationRule(("statistik",), (2600,)),
    OrganizationRule(("informatik",), (1700,)),
    OrganizationRule(("software",), (1700,)),
    OrganizationRule(("artificial", "intelligence"), (1700,), require_all=True),
    OrganizationRule(("maschinenbau",), (2200,)),
    OrganizationRule(("mechatronik",), (2200,)),
    OrganizationRule(("elektrotechnik",), (2200,)),
    OrganizationRule(("werkstoff",), (2500,)),
    OrganizationRule(("verfahrenstechnik",), (2200,)),
    OrganizationRule(("erdwissenschaft",), (1900,)),
    OrganizationRule(("geographie",), (1900,)),
    OrganizationRule(("klima",), (1900,)),
    OrganizationRule(("umwelt",), (2300,)),
    OrganizationRule(("waldbau",), (1100,)),
    OrganizationRule(("pflanzenbau",), (1100,)),
    OrganizationRule(("landtechnik",), (1100, 2200)),
    OrganizationRule(("nutztier",), (1100,)),
)


def map_institute_to_subjects(inst_name: Any) -> list[str]:
    """Return broad Scopus subject labels for an organization value.

    Kept for compatibility with older exploratory code. Newer code should use
    `map_organization_to_asjc_codes` when numeric ASJC evidence is needed.
    """
    codes = map_organization_to_asjc_codes(inst_name)
    labels = {ASJC_PARENT_LABELS.get(parent_code(code)) for code in codes}
    return sorted(label for label in labels if label)


def map_organization_to_asjc_codes(value: Any) -> list[int]:
    """Map organization and faculty labels to ASJC codes.

    :param value: Structured or serialized organization information.
    :return: Sorted, distinct ASJC codes inferred from the labels.
    """
    names = organization_names(value)
    codes: set[int] = set()
    normalized_names = [normalize_organization_name(name) for name in names]
    combined = " | ".join(normalized_names)

    for rule in ORGANIZATION_RULES:
        if rule_matches(rule, combined):
            codes.update(rule.codes)

    words = combined.split()
    has_biophysics = not _BIOPHYSICS_TERMS.isdisjoint(words)
    if has_biophysics:
        codes.add(_BIOPHYSICS_ASJC_CODE)
    # Do not let the substring "physik" in "biophysik" imply a second field.
    # Keep explicit Physics labels in bilingual biophysics hierarchies.
    general_physics_text = (
        " ".join(word for word in words if word not in _BIOPHYSICS_TERMS)
        if has_biophysics
        else combined
    )
    if keyword_matches("physik", general_physics_text) or (has_biophysics and "physics" in words):
        codes.add(_PHYSICS_ASJC_CODE)

    # Workflow inputs can wrap serialized organization cells in a list of
    # source columns. Parse those cells before comparing complete labels.
    exact_labels = {
        normalize_organization_name(label)
        for source in names
        for label in organization_names(source)
    }
    for name in exact_labels:
        codes.update(_SPECIFIC_ORGANIZATION_CODES.get(name, ()))
        if name in _NON_BUSINESS_MANAGEMENT_CODES:
            codes.update(_NON_BUSINESS_MANAGEMENT_CODES[name])
        elif keyword_matches("management", name):
            codes.update((1400, 1408))

    # Use ordered hierarchy context: if a row has a business faculty plus a
    # narrower institute, keep the broad business faculty evidence as well.
    if has_wirtschaft_faculty(normalized_names):
        codes.add(1400)

    return sorted(codes)


def organization_names(value: Any) -> list[str]:
    """Extract organization names from JSON, Python literals, lists, or strings."""
    parsed = parse_literal(value)
    names = list(extract_names(parsed))
    if names:
        return deduplicate(names)
    if value is None:
        return []
    text = str(value).strip()
    return [text] if text and text.lower() not in {"nan", "none", "null"} else []


def parse_literal(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list, tuple, set)):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(text)
        except (TypeError, ValueError, SyntaxError, json.JSONDecodeError):
            continue
    return text


def extract_names(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        if "value" in value:
            yield from extract_names(value["value"])
        elif "name" in value:
            yield str(value["name"])
        else:
            for item in value.values():
                yield from extract_names(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from extract_names(item)
    elif isinstance(value, str):
        text = value.strip()
        if text:
            yield text


def normalize_organization_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    normalized = normalized.lower().replace("&", " and ")
    normalized = normalized.replace("ß", "ss")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def rule_matches(rule: OrganizationRule, normalized_text: str) -> bool:
    """Evaluate one rule against normalized organization text.

    :param rule: Organization rule to evaluate.
    :param normalized_text: Normalized text of available organization labels.
    :return: Whether the required keywords match.
    """
    combine = all if rule.require_all else any
    if rule.whole_words:
        words = set(normalized_text.split())
        return combine(keyword in words for keyword in rule.keywords)
    return combine(keyword_matches(keyword, normalized_text) for keyword in rule.keywords)


def keyword_matches(keyword: str, normalized_text: str) -> bool:
    normalized_keyword = normalize_organization_name(keyword)
    if not normalized_keyword:
        return False
    if normalized_keyword in normalized_text:
        return True
    keyword_tokens = normalized_keyword.split()
    text_tokens = normalized_text.split()
    if len(keyword_tokens) != 1:
        return False
    return any(similar_token(keyword_tokens[0], token) for token in text_tokens)


def similar_token(expected: str, actual: str) -> bool:
    if abs(len(expected) - len(actual)) > 2:
        return False
    return SequenceMatcher(a=expected, b=actual).ratio() >= 0.86


def has_wirtschaft_faculty(normalized_names: list[str]) -> bool:
    return any(
        keyword_matches("fakultat", name) and keyword_matches("wirtschaft", name)
        for name in normalized_names
    )


def parent_code(code: int) -> int:
    return (code // 100) * 100 if code >= 1000 else code


def deduplicate(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
    return result
