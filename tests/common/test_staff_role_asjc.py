# Copyright © 2026 TU Wien

"""Check role-based ASJC evidence and organization precedence."""

import pytest

from acib.common.subjects import map_staff_to_asjc_codes


@pytest.mark.parametrize(
    ("role", "university", "expected"),
    [
        ("Professor für Geschichte", None, [1202]),
        ("Professor of History", None, [1202]),
        ("PROF. (FH) FÜR INFORMATIK", None, [1700]),
        ("Professor of Computer Science", None, [1700]),
        ("Professorin für Mathematik und Statistik", None, [2600, 2613]),
        ("Professor (FH) für ERP-Technologien", None, [1404, 1710]),
        ("Laborleiter | Professor für Mechanical Engineering", None, [2210]),
        ("Professor für Geschichte | Professor of History", None, [1202]),
        ("Professor (FH) für Produktentwicklung", "FH Kufstein", [2210]),
        ("Professor (FH) für Produktentwicklung", "Other fictional university", []),
        ("Professor (FH) für Produktentwicklung", None, []),
        ("Hochschullehrer für Wirtschaftspsychologie", None, [3202]),
        ("Wissenschaftliche Mitarbeiterin Coding & Digital Design", None, [1712]),
        ("Lehre KPJ", None, [2700]),
        ("Mitarbeiterin", None, []),
        ("Professor of Security", "Other fictional university", []),
        (
            "Professor of Security",
            "IT:U Interdisciplinary Transformation University Austria",
            [1705, 2213],
        ),
        ("Universitätsprofessor", None, []),
        ("Professor of Research and Development", None, []),
        ("Head of the Academic Council", None, []),
        ("Vizerektorin für Forschung und Entwicklung", None, []),
        ("Administrator für Geschichte", None, []),
        ("Professor für Geschichte der Medizin", None, []),
        (None, None, []),
        ("", None, []),
        ("  ", None, []),
    ],
)
def test_staff_role_evidence_is_explicit(
    role: str | None, university: str | None, expected: list[int]
) -> None:
    """Verify exact disciplines, aliases, context and refusals to infer a field.

    :param role: Role wording without personal metadata.
    :param university: Institution used to resolve context.
    :param expected: Codes supported by the role.
    """
    assert (
        map_staff_to_asjc_codes(
            ["[]"],
            person_role=role,
            university_name=university,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("organization", "other_evidence", "expected"),
    [
        ("[]", None, [1700]),
        ("[ ]", None, [1700]),
        (None, None, [1700]),
        ("", None, [1700]),
        ("Unbenannte Einheit", None, [1700]),
        ("Institut für Geschichte", None, [1200, 1202]),
        ("[]", "Institut für Geschichte", [1200, 1202]),
    ],
)
def test_role_never_replaces_organization_or_faculty_evidence(
    organization: str | None, other_evidence: str | None, expected: list[int]
) -> None:
    """Use a role if and only if there are no organization or faculty codes.

    :param organization: Source Staff organization value.
    :param other_evidence: Existing optional institution or faculty input.
    :param expected: Expected final subject codes without blending sources.
    """
    assert (
        map_staff_to_asjc_codes(
            [organization, other_evidence],
            person_role="Professor of Computer Science",
        )
        == expected
    )
