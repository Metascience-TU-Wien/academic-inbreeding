# Copyright © 2026 TU Wien

"""Check additive, institution-scoped Staff subject evidence."""

import pytest

from acib.common.subjects import map_staff_to_asjc_codes


@pytest.mark.parametrize(
    ("institution", "kind", "units", "expected"),
    [
        (
            "Uni Klagenfurt",
            "ordered",
            ["Fakultät für Technische Wissenschaften", "Institut für Informatikdidaktik"],
            [1700, 3304],
        ),
        ("Example University", "unordered", ["Institut für Informatikdidaktik"], [3304]),
        (
            "Uni Klagenfurt",
            "ordered",
            ["Institut für Informatikdidaktik", "Senat"],
            [],
        ),
        (
            "FH Technikum Wien",
            "ordered",
            ["Life Science Engineering", "Cell Technologies and Biomaterials"],
            [1307, 2502],
        ),
        (
            "BOKU Wien",
            "unordered",
            ["Wald-, Umwelt- und Ressourcenpolitik", "Geschichte", "Senat"],
            [1200, 1202, 2300, 2308, 3320],
        ),
        (
            "Karl Franzens Uni Graz",
            "unordered",
            ["Institut für Geographie und Raumforschung"],
            [1902, 1903, 3305],
        ),
        (
            "TU Graz",
            "unordered",
            ["Institute of Biomedical Imaging", "Senat"],
            [2204, 2741],
        ),
        ("Other University", "unordered", ["Institute of Biomedical Imaging"], [2204]),
        (
            "Uni Salzburg",
            "unordered",
            ["FB Völkerrecht, Europarecht und Grundlagen des Rechts"],
            [1211, 3308],
        ),
    ],
)
def test_reviewed_staff_units_preserve_scope_and_prior_evidence(
    institution: str, kind: str, units: list[str], expected: list[int]
) -> None:
    """Keep approved additions local and do not inherit them from a service branch."""
    assert (
        map_staff_to_asjc_codes(
            [{"type": kind, "value": units}], person_role="", university_name=institution
        )
        == expected
    )


@pytest.mark.parametrize(
    ("institution", "expected"),
    [
        ("TU Wien", [1305, 1500, 1502, 2305]),
        ("Other University", [1500, 1502, 2305]),
    ],
)
def test_biotechnology_is_scoped_to_the_verified_institute(
    institution: str, expected: list[int]
) -> None:
    """Keep the original direct codes and add only verified local evidence.

    :param institution: Institution providing context for the named unit.
    :param expected: Codes supported in that context.
    """
    unit = "Institute of Chemical, Environmental and Bioscience Engineering"
    assert map_staff_to_asjc_codes(unit, person_role="", university_name=institution) == expected


@pytest.mark.parametrize(
    ("additional_unit", "expected"),
    [(None, [2003]), ("Fakultät Wirtschaft", [1400, 2003])],
)
def test_specific_leaf_replaces_inheritance_but_keeps_independent_evidence(
    additional_unit: str | None, expected: list[int]
) -> None:
    """Do not carry an inherited code unless an independent unit supports it.

    :param additional_unit: Optional independent organization.
    :param expected: Staff codes after applying the hierarchy rule.
    """
    path = {
        "type": "ordered",
        "value": ["Fakultät für Betriebswirtschaft", "Institut für Banken und Finanzen"],
    }
    assert (
        map_staff_to_asjc_codes(
            [path, additional_unit], person_role="", university_name="Uni Innsbruck"
        )
        == expected
    )
