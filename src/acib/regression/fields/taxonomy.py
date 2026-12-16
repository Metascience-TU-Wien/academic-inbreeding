# Copyright © 2026 TU Wien

"""Define regression fields, domain groups, and ASJC code conversion."""

from __future__ import annotations

from typing import Any

ASJC_MAJOR_FIELDS: dict[int, str] = {
    1000: "Multidisciplinary",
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
ASJC_FIELD_NAMES: dict[int, str] = {
    1000: "multi",
    1100: "agri_bio",
    1200: "arts_hum",
    1300: "biochem",
    1400: "business",
    1500: "chem_eng",
    1600: "chem",
    1700: "comp_sci",
    1800: "decision",
    1900: "earth",
    2000: "econ",
    2100: "energy",
    2200: "eng",
    2300: "env_sci",
    2400: "immuno",
    2500: "materials",
    2600: "math",
    2700: "med",
    2800: "neuro",
    2900: "nursing",
    3000: "pharma",
    3100: "physics",
    3200: "psych",
    3300: "soc_sci",
    3400: "vet",
    3500: "dentistry",
    3600: "health",
}
ASJC_DOMAIN_NAMES: dict[str, str] = {
    "life_sci": "Life Sciences",
    "health_sci": "Health Sciences",
    "phys_sci": "Physical Sciences",
    "soc_hum": "Social Sciences & Humanities",
    "multi_area": "Multidisciplinary",
}
ASJC_DOMAIN_CODES: dict[str, tuple[int, ...]] = {
    "life_sci": (1100, 1300, 2400, 2800, 3000),
    "health_sci": (2700, 2900, 3400, 3500, 3600),
    "phys_sci": (1500, 1600, 1700, 1900, 2100, 2200, 2300, 2500, 2600, 3100),
    "soc_hum": (1200, 1400, 1800, 2000, 3200, 3300),
    "multi_area": (1000,),
}
ASJC_CODE_DOMAIN: dict[int, str] = {
    code: domain for domain, codes in ASJC_DOMAIN_CODES.items() for code in codes
}


def major_asjc_code(value: Any) -> int | None:
    """Normalize an ASJC code to its hundred-level major-field code.

    :param value: Numeric or string ASJC code.
    :return: Major-field code, or ``None`` when the value is invalid.
    """
    try:
        code = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None
    if 10 <= code <= 36:
        return code * 100
    if code >= 1000:
        return (code // 100) * 100
    return None
