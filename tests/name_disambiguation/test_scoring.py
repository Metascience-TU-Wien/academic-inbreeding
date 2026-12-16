# Copyright © 2026 TU Wien

from dataclasses import replace

import pandas as pd
import pytest

from acib.common.geography import CityCountry
from acib.common.names import compound_match
from acib.constants import GIVEN_NAME_PREFERRED, SURNAME_PREFERRED
from acib.name_disambiguation.affiliations.current import CurrentAffiliations
from acib.name_disambiguation.constants import (
    EXACT_TRANSPOSED_NAME_MATCH_LABEL,
    PREFERRED_GIVEN_NAME_CONFLICT_LABEL,
    SHORTENED_PRIMARY_SURNAME_LABEL,
    SUBJECT_AREA_OVERLAP_LABEL,
    TRANSPOSED_NAME_FIELDS_LABEL,
)
from acib.name_disambiguation.models import (
    AuthorRecord,
    PairwiseDecision,
    PublicationRange,
    StructuredProfileName,
)
from acib.name_disambiguation.parsing import author_from_row, parse_subject_areas
from acib.name_disambiguation.scoring.common import surname_compatible
from acib.name_disambiguation.scoring.context import build_scoring_context
from acib.name_disambiguation.scoring.pairs import score_pair
from acib.name_disambiguation.scoring_config import PairScoringWeights


def make_author(
    author_id: str,
    given_name: str,
    initials: str,
    *,
    orcid: str = "",
    publication_range: PublicationRange | None = None,
    affiliation: str = "",
) -> AuthorRecord:
    """Create a compact parsed profile for pair-scoring tests.

    :param author_id: Synthetic Scopus author ID.
    :param given_name: Given-name form.
    :param initials: Initials form.
    :param orcid: Optional ORCID anchor.
    :param publication_range: Optional temporal evidence.
    :param affiliation: Optional current affiliation value.
    :return: Parsed author record.
    """
    return author_from_row(
        {
            "_id": author_id,
            "author_id": author_id,
            "name": f"Müller, {given_name}",
            "surname": "Müller",
            "given_name": given_name,
            "indexed_name": "Müller T",
            "initials": initials,
            "orcid": orcid,
            "publication_range": (
                f"{{{publication_range.start},{publication_range.end}}}"
                if publication_range and publication_range.start and publication_range.end
                else ""
            ),
            "affiliation_id_current": affiliation,
            "name_variants": "[]",
            "subject_areas": "[]",
        }
    )


@pytest.mark.parametrize(
    ("bonus_override", "require_anchor", "expected_score", "expected_label"),
    [
        (None, False, 6.0, "same_author"),
        (0.0, False, 5.0, "possible_same_author"),
        (2.5, False, 7.5, "same_author"),
        (None, True, 6.0, "possible_same_author"),
    ],
)
def test_single_initial_bonus_and_anchor_at_merge_boundary(
    bonus_override: float | None,
    require_anchor: bool,
    expected_score: float,
    expected_label: str,
) -> None:
    """Vary the initial bonus and verify that it cannot bypass the anchor rule."""
    left = make_author("101", "T.", "T", affiliation="901")
    right = make_author("102", "Tavian", "T", affiliation="901")
    weights = PairScoringWeights(current_affiliation_id_match=5.0)
    if bonus_override is not None:
        weights = replace(weights, shared_initials_one_exact_surname=bonus_override)
    context = build_scoring_context(
        scoring_weights=weights, require_initial_only_anchor=require_anchor
    )

    decision = score_pair(left, right, context=context)

    assert decision.raw_score == expected_score
    assert decision.label == expected_label


def component_labels(decision: PairwiseDecision) -> set[str]:
    """Return evidence labels emitted for one scored pair.

    :param decision: Pairwise scoring result.
    :return: Set of evidence labels.
    """
    return {component.label for component in decision.components}


@pytest.mark.parametrize(
    ("left_given", "right_given", "right_surname", "expected"),
    [
        ("A.", "a", "muller", 1.0),
        ("A.", "B.", "muller", None),
        ("A.", "A. B.", "muller", None),
        ("A.", "A.", "muller reylin", None),
        ("A.", "A.", "", None),
        ("A.", "Ava", "muller", 1.0),
        ("Ava", "A.", "muller", 1.0),
        ("A.", "Ava Belyn", "muller", None),
        ("A.", "Belyn Ava", "muller", None),
        ("A.", "Ava", "muller reylin", None),
        ("Ava", "Ava", "muller", None),
    ],
)
def test_exact_single_initial_requires_same_normalized_surname(
    left_given: str, right_given: str, right_surname: str, expected: float | None
) -> None:
    """Reward one matching abbreviated name, not a shared fragment or full name."""
    left = make_author("11", left_given, "")
    right = replace(make_author("22", right_given, ""), canonical_surname=right_surname)
    decision = score_pair(left, right)

    weights = [
        c.weight for c in decision.components if c.label == "shared_initials_1_exact_surname"
    ]
    assert weights == ([] if expected is None else [expected])


@pytest.mark.parametrize(
    ("left_preferred", "right_preferred", "name_label", "weight"),
    [
        ("Bernhard", "Bernd", "given_name_variant_match", 0.0),
        ("Bernd", "Bernhard", "given_name_variant_match", 0.0),
        ("Tavian Edrin", "Tavian Orel", PREFERRED_GIVEN_NAME_CONFLICT_LABEL, -15.0),
        ("Tavian Edrin", "Tavian Elric", "preferred_given_name_initial_overlap", 0.0),
        ("Távian", "Tavien", "preferred_given_name_initial_overlap", 0.0),
        ("Tavian", "Terenovian", "preferred_given_name_initial_overlap", 0.0),
        ("Tavian Edrin Orel", "Orel Tavian Edrin", "shared_first_name_general", 3.0),
        ("Tavian Edrin Orel", "Tavian Orel", "shared_first_name_general", 3.0),
        ("Tavian Edrin Orel", "Tavian Elric Osven", "preferred_given_name_initial_overlap", 0.0),
        ("Tavian Edrin", "Tavian E.", "shared_first_name_general", 3.0),
        ("Tavian Edrin", "Tavian", "shared_first_name_general", 3.0),
        ("Tavian Bernd", "Tavian Bernhard", "shared_first_name_general", 3.0),
        ("Tavian Edrin", None, "shared_first_name_general", 3.0),
    ],
)
def test_preferred_given_names_distinguish_variants_from_conflicts(
    left_preferred: str,
    right_preferred: str | None,
    name_label: str,
    weight: float,
) -> None:
    """Prefer full source names without turning variants into exact matches."""
    left = author_from_row(
        {**make_author("1", "Tavian", "T").raw, GIVEN_NAME_PREFERRED: left_preferred}
    )
    right = author_from_row(
        {**make_author("2", "Tavian", "T").raw, GIVEN_NAME_PREFERRED: right_preferred}
    )

    decision = score_pair(left, right)

    given = [
        (item.label, item.weight)
        for item in decision.components
        if item.label.startswith(("given_", "shared_first_name_", "preferred_given_name_"))
    ]
    assert given == [(name_label, weight)]
    if weight <= 0.0:
        assert decision.label == "distinct"


@pytest.mark.parametrize(
    ("left_name", "right_name", "left_initials", "right_initials", "expected"),
    [
        ("Tavian Edrin", "Tavian O.", "TE", "TO", {"initials_conflict": -10.0}),
        ("Tavian Edrin Elric", "Tavian E. E.", "TEE", "TEE", {"shared_initials_2": 5.0}),
        (
            "Tavian Edrin Elric",
            "Tavian E. Osven",
            "TEE",
            "TEO",
            {PREFERRED_GIVEN_NAME_CONFLICT_LABEL: -15.0},
        ),
        ("Edrin", "Osven", "E", "O", {PREFERRED_GIVEN_NAME_CONFLICT_LABEL: -15.0}),
        ("Tavian Edrin", "Tavian Elric", "TE", "TE", {}),
        (
            "Tavian Edrin Elric",
            "Tavian Eldor Osven",
            "TEE",
            "TEO",
            {PREFERRED_GIVEN_NAME_CONFLICT_LABEL: -15.0},
        ),
        ("Tavian Edrin J.", "Tavian Elric K.", "TEJ", "TEK", {"initials_conflict": -10.0}),
    ],
)
def test_preferred_alignment_scores_conflicting_initials_only_once(
    left_name: str,
    right_name: str,
    left_initials: str,
    right_initials: str,
    expected: dict[str, float],
) -> None:
    """Keep initial evidence separate without reusing repeated initial tokens."""
    left = author_from_row(
        {**make_author("1", "Tavian", left_initials).raw, GIVEN_NAME_PREFERRED: left_name}
    )
    right = author_from_row(
        {**make_author("2", "Tavian", right_initials).raw, GIVEN_NAME_PREFERRED: right_name}
    )
    decision = score_pair(left, right)
    evidence = [
        (item.label, item.weight)
        for item in decision.components
        if "initials" in item.label or item.label == PREFERRED_GIVEN_NAME_CONFLICT_LABEL
    ]
    assert evidence == list(expected.items())


@pytest.mark.parametrize("preferred_swap", [True, False])
def test_only_preferred_fields_can_resolve_a_preferred_name_swap(preferred_swap: bool) -> None:
    """Do not let a swapped search form or variant hide a preferred conflict."""
    left = author_from_row(
        {
            **make_author("1", "Tavian", "T").raw,
            "surname": "Farnvick",
            SURNAME_PREFERRED: "Farnvick",
            GIVEN_NAME_PREFERRED: "Tavian Edrin",
        }
    )
    right = author_from_row(
        {
            **make_author("2", "Farnvick", "F").raw,
            "surname": "Tavian",
            SURNAME_PREFERRED: "Edrin Tavian" if preferred_swap else "Other",
            GIVEN_NAME_PREFERRED: "Farnvick",
        }
    )
    labels = component_labels(score_pair(left, right))
    assert TRANSPOSED_NAME_FIELDS_LABEL in labels
    assert (PREFERRED_GIVEN_NAME_CONFLICT_LABEL not in labels) == preferred_swap


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("left_given", "right_crossed_given", "expected"),
    [
        ("T.", "Tavian", []),
        ("T.", "Tavian Edrin", []),
        ("T. E.", "Tavian Orel", [("initials_conflict", -10.0)]),
        ("Tavian E.", "Tavian", []),
        ("Tavian Edrin", "Tavian", []),
        ("Tavian", "Tavian Edrin", []),
        ("Tavian Edrin", "Tavian Orel", [(PREFERRED_GIVEN_NAME_CONFLICT_LABEL, -15.0)]),
        ("Tavian Edrin", "Tavian O.", [("initials_conflict", -10.0)]),
        ("Tavian Edrin", "Tavian Elric", [("preferred_given_name_initial_overlap", 0.0)]),
    ],
)
def test_preferred_swap_scores_only_residual_crossed_given_names(
    reverse: bool,
    left_given: str,
    right_crossed_given: str,
    expected: list[tuple[str, float]],
) -> None:
    """Keep one-sided additions neutral and score real disagreements after the swap."""
    left = author_from_row(
        {
            **make_author("1", "Tavian", "T").raw,
            "surname": "Farnvick",
            SURNAME_PREFERRED: "Farnvick",
            GIVEN_NAME_PREFERRED: left_given,
        }
    )
    right = author_from_row(
        {
            **make_author("2", "Farnvick", "F").raw,
            "surname": "Tavian",
            SURNAME_PREFERRED: right_crossed_given,
            GIVEN_NAME_PREFERRED: "Farnvick",
        }
    )

    decision = score_pair(right, left) if reverse else score_pair(left, right)

    assert TRANSPOSED_NAME_FIELDS_LABEL in component_labels(decision)
    evidence = [
        (item.label, item.weight)
        for item in decision.components
        if item.label.startswith(("preferred_given_name_", "shared_initials", "shared_first_name"))
        or item.label == "initials_conflict"
    ]
    assert evidence == expected


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("left_given", "right_surname", "right_given", "variants", "expected_bonus"),
    [
        ("Tavian", "Tavian", "Farnvick", "[]", True),
        ("T.", "T.", "Farnvick", "[]", False),
        ("Tavian", "Tavian", "Farnvick-Keldrin", "[]", False),
        ("Tavian", "Orel", "Farnvick", '[{"surname":"Tavian","given_name":"Farnvick"}]', False),
        ("Tavian", "Tavian", "Farnvick", '[{"surname":"Farnvick","given_name":"Tavian"}]', False),
        ("Farnvick", "Farnvick", "Farnvick", "[]", False),
    ],
)
def test_exact_name_swap_bonus_rewards_only_distinct_full_fields_without_duplicate_credit(
    reverse: bool,
    left_given: str,
    right_surname: str,
    right_given: str,
    variants: str,
    expected_bonus: bool,
) -> None:
    """Compare exact swaps with partial, variant-only, and already scored names."""
    first = author_from_row({"author_id": "71", "surname": "Farnvick", "given_name": left_given})
    second = author_from_row(
        {
            "author_id": "72",
            "surname": right_surname,
            "given_name": right_given,
            "name_variants": variants,
        }
    )
    left, right = (second, first) if reverse else (first, second)
    baseline = score_pair(left, right)
    scored = score_pair(
        left,
        right,
        context=build_scoring_context(
            scoring_weights=PairScoringWeights(exact_transposed_name_match=3.0)
        ),
    )
    assert baseline.raw_score + (3.0 if expected_bonus else 0.0) == scored.raw_score
    bonus = [c for c in scored.components if c.label == EXACT_TRANSPOSED_NAME_MATCH_LABEL]
    assert [c.weight for c in bonus] == ([3.0] if expected_bonus else [])
    assert [c for c in scored.components if c not in bonus] == baseline.components


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("initial", "expected_score"), [("T", 1.5), ("O", -8.5)])
def test_swapped_compound_surname_only_aligns_a_corroborating_initial(
    reverse: bool, initial: str, expected_score: float
) -> None:
    """Keep broad subject evidence without mistaking surname tokens for initials."""
    subjects = '[{"area": "Medicine", "code": 2700}]'
    swapped = author_from_row(
        {
            "author_id": "71",
            "surname": "Tavian",
            "given_name": "Farnvick-Keldrin",
            "initials": "FK",
            SURNAME_PREFERRED: "Tavian",
            GIVEN_NAME_PREFERRED: "Farnvick-Keldrin",
            "subject_areas": subjects,
        }
    )
    abbreviated = author_from_row(
        {
            "author_id": "72",
            "surname": "Farnvick",
            "given_name": f"{initial}.",
            "initials": initial,
            SURNAME_PREFERRED: "Farnvick",
            GIVEN_NAME_PREFERRED: f"{initial}.",
            "subject_areas": subjects,
        }
    )

    decision = score_pair(abbreviated, swapped) if reverse else score_pair(swapped, abbreviated)

    assert decision.raw_score == expected_score
    assert decision.label == "distinct"
    labels = component_labels(decision)
    if initial == "T":
        assert TRANSPOSED_NAME_FIELDS_LABEL in labels
        assert "initials_conflict" not in labels
    else:
        assert "initials_conflict" in labels


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("crossed_given", "expected_label", "expected_weight"),
    [
        ("Tavien Elric", "preferred_given_name_initial_overlap", 0.0),
        ("Tavien Osven", PREFERRED_GIVEN_NAME_CONFLICT_LABEL, -15.0),
    ],
)
def test_preferred_swap_checks_spelled_initials_in_both_orientations(
    reverse: bool, crossed_given: str, expected_label: str, expected_weight: float
) -> None:
    """Keep the exact crossed surname anchor and compare all crossed given tokens."""
    left = author_from_row(
        {
            **make_author("1", "Tavian", "TE").raw,
            SURNAME_PREFERRED: "Farnvick",
            GIVEN_NAME_PREFERRED: "Tavian Edrin",
        }
    )
    right = author_from_row(
        {
            **make_author("2", "Farnvick", "F").raw,
            SURNAME_PREFERRED: crossed_given,
            GIVEN_NAME_PREFERRED: "Farnvick",
        }
    )

    decision = score_pair(right, left) if reverse else score_pair(left, right)

    preferred = [
        (item.label, item.weight)
        for item in decision.components
        if item.label.startswith("preferred_given_name_")
    ]
    assert preferred == [(expected_label, expected_weight)]
    assert not {"shared_initials_2", "shared_initials_gt2"} & component_labels(decision)


@pytest.mark.parametrize(
    ("left_name", "right_name", "left_initials", "right_initials", "source", "relief"),
    [
        ("Hans", "Johann", "H", "J", ("hans", "johann"), 25.0),
        ("Johann", "Hans", "J", "H", ("johann", "hans"), 25.0),
        ("Hans", "Johann", "HK", "J", ("hans", "johann"), 15.0),
        ("Hans", "Johann", "H", "J", ("", "johann"), 0.0),
        ("Hans", "Johann", "H", "J", ("hans otto", "johann"), 0.0),
        ("Chris", "Christopher", "C", "C", ("chris", "christopher"), 0.0),
        ("Hans", "Hans", "H", "H", ("hans", "johann"), 0.0),
    ],
)
def test_listed_given_name_variants_change_only_explained_conflicts(
    left_name: str,
    right_name: str,
    left_initials: str,
    right_initials: str,
    source: tuple[str, str],
    relief: float,
) -> None:
    """Keep other scoring evidence and preserve stronger exact matches."""
    left = make_author("1", left_name, left_initials)
    right = make_author("2", right_name, right_initials)
    baseline = score_pair(left, right)
    structured = {
        "1": StructuredProfileName("muller", source[0]),
        "2": StructuredProfileName("muller", source[1]),
    }

    scored = score_pair(
        left, right, context=build_scoring_context(structured_profile_names=structured)
    )

    assert scored.raw_score == baseline.raw_score + relief
    if not relief:
        assert scored.components == baseline.components
        assert scored.label == baseline.label
    else:
        variant = next(c for c in scored.components if c.label == "given_name_variant_match")
        assert variant.weight == 0.0
        assert "given_conflict_with_initials_conflict" not in component_labels(scored)
        assert ("initials_conflict" in component_labels(scored)) == (relief == 15.0)
        assert scored.label == "distinct"  # Name compatibility alone is not a merge.


@pytest.mark.parametrize(
    ("primary_names", "right_orcid"),
    [
        (("tervon", "nora"), ""),
        (None, ""),
        (("tervon", ""), ""),
        (("tervon", "nora elin"), ""),
        (("nora", "tervon"), ""),
        (("tervon", "nora"), "0000-0000-0000-001X"),
    ],
)
def test_transposition_is_diagnostic_and_does_not_override_other_evidence(
    primary_names: tuple[str, str] | None,
    right_orcid: str,
) -> None:
    """Keep the swap diagnostic without requiring a structured-name waiver."""
    common = {
        "name": "Tervon, Nora",
        "surname": "Tervon",
        "given_name": "Nora",
        "affiliation_ids_current": "[123]",
    }
    left = author_from_row(
        {
            **common,
            "author_id": "1",
            "orcid": "0000-0000-0000-0001",
            "name_variants": '[{"surname":"Nora","given_name":"Tervon"}]',
        }
    )
    right = author_from_row({**common, "author_id": "2", "orcid": right_orcid})
    baseline = score_pair(left, right)
    structured = {"1": StructuredProfileName("tervon", "nora")}
    if primary_names is not None:
        structured["2"] = StructuredProfileName(*primary_names)

    decision = score_pair(
        left, right, context=build_scoring_context(structured_profile_names=structured)
    )

    diagnostic = next(c for c in baseline.components if c.label == TRANSPOSED_NAME_FIELDS_LABEL)
    assert diagnostic.weight == 0.0
    expected = "distinct" if right_orcid else "same_author"
    if right_orcid:
        assert "orcid_conflict" in component_labels(baseline)
    assert baseline.label == expected
    assert decision.components == baseline.components
    assert decision.raw_score == baseline.raw_score
    assert decision.confidence == baseline.confidence
    assert decision.label == expected


@pytest.mark.parametrize(
    ("left_surname", "left_given", "right_surname", "right_given", "penalized"),
    [
        ("Pfüren-Nelvark", "Tobias", "Pfüren", "Tobias Emil", True),
        ("Pfüren-Nelvark", "Tobias", "Nelvark", "Tobias", True),
        ("Pfüren-Nelvark", "Tobias", "Pfueren-Nelvark", "Tobias", False),
        ("Pfüren-Nelvark", "Tobias", "Nelvark Pfüren", "Tobias", False),
        ("Pfüren-Nelvark", "Tobias", "PfurenNelvark", "Tobias", False),
        ("Pfüren-Nelvark", "Tobias", "Pfür", "Tobias", False),
        ("Pfüren-Nelvark", "Tobias", "Pfüren-Vasken", "Tobias", False),
        ("Pfüren-Nelvark", "Tobias", "", "Tobias", False),
        ("Pfüren-Nelvark", "Tobias", "Tobias", "Pfueren-Nelvark", False),
        ("Pfüren-Nelvark", "Pfüren", "Pfüren", "Pfueren-Nelvark", False),
        ("Pfüren-Nelvark", "P.", "Pfüren", "Pfueren-Nelvark", True),
    ],
)
def test_shortened_primary_surname_penalty_is_symmetric(
    left_surname: str,
    left_given: str,
    right_surname: str,
    right_given: str,
    penalized: bool,
) -> None:
    """Apply the same single penalty in both comparison orders."""
    left = author_from_row({"author_id": "1", "surname": left_surname, "given_name": left_given})
    right = author_from_row({"author_id": "2", "surname": right_surname, "given_name": right_given})

    forward = [
        c for c in score_pair(left, right).components if c.label == SHORTENED_PRIMARY_SURNAME_LABEL
    ]
    reverse = [
        c for c in score_pair(right, left).components if c.label == SHORTENED_PRIMARY_SURNAME_LABEL
    ]

    assert forward == reverse
    assert [c.weight for c in forward] == ([-3.0] if penalized else [])


@pytest.mark.parametrize(
    ("longer", "right_given", "expected"),
    [
        ("VoN Pfüren-Nelvark", "Távian", 0.0),
        ("von Pfüren-Nelvark", "T.", 0.0),
        ("von Pfüren-Nelvark", "", 0.0),
        ("von Pfüren-Nelvark", "Tavian Elric", 0.0),
        ("von Nelvark Pfüren", "Tavian", -3.0),
        ("von Pfüren-Nelvark Vasken", "Tavian", -3.0),
        ("van Pfüren-Nelvark", "Tavian", -3.0),
    ],
)
def test_leading_von_waives_penalty_only_when_remaining_surname_matches(
    longer: str, right_given: str, expected: float
) -> None:
    """Compare the remaining surname in order, independently of given-name evidence."""
    left = author_from_row({"author_id": "11", "surname": "Pfüren-Nelvark", "given_name": "Tavian"})
    right = author_from_row({"author_id": "22", "surname": longer, "given_name": right_given})

    for a, b in ((left, right), (right, left)):
        penalty = [
            c for c in score_pair(a, b).components if c.label == SHORTENED_PRIMARY_SURNAME_LABEL
        ]
        assert [c.weight for c in penalty] == [expected]
        if expected == 0:
            assert "only a leading 'von' differs" in penalty[0].reason


@pytest.mark.parametrize(
    ("left_surname", "right_surname", "given", "direct_affiliation", "right_asjc", "waived"),
    [
        ("Pfüren-Nelvark", "VoN Pfüren-Nelvark", "T.", "901", 1107, True),
        ("Pfüren-Nelvark", "von Pfüren-Nelvark", "T.", "", 1107, True),
        ("Pfüren-Nelvark", "von Pfüren-Nelvark", "T.", "902", 1107, True),
        ("Pfüren-Nelvark", "von Pfüren-Nelvark", "T.", "901", 1100, True),
        ("Pfüren-Nelvark", "von Pfüren-Nelvark", "T.", "901", 1109, True),
        ("Pfüren-Nelvark", "von Pfüren-Nelvark", "R.", "901", 1107, True),
        ("Pfüren-Nelvark", "von Pfüren-Nelvark", "T. V.", "901", 1107, True),
        ("Pfüren", "von Pfüren-Nelvark", "T.", "901", 1107, False),
        ("Pfüren-Nelvark", "von Nelvark Pfüren", "T.", "901", 1107, False),
        ("Pfüren-Nelvark", "van Pfüren-Nelvark", "T.", "901", 1107, False),
    ],
)
def test_leading_von_penalty_is_independent_of_affiliation_and_asjc(
    left_surname: str,
    right_surname: str,
    given: str,
    direct_affiliation: str,
    right_asjc: int,
    waived: bool,
) -> None:
    """Ignore the particle without requiring corroborating metadata."""
    left = author_from_row(
        {
            "author_id": "11",
            "surname": left_surname,
            "given_name": "Tavian",
            "affiliation_id_current": "901",
            "affiliation_ids_current_parent": "[900]",
            "subject_areas": [{"code": 1107}],
        }
    )
    right = author_from_row(
        {
            "author_id": "22",
            "surname": right_surname,
            "given_name": given,
            "affiliation_id_current": direct_affiliation,
            "affiliation_ids_current_parent": "[900]",
            "subject_areas": [{"code": right_asjc}],
        }
    )

    for first, second in ((left, right), (right, left)):
        decision = score_pair(first, second)
        penalty = [c for c in decision.components if c.label == SHORTENED_PRIMARY_SURNAME_LABEL]
        assert [c.weight for c in penalty] == ([0.0] if waived else [-3.0])
        if waived:
            assert "only a leading 'von' differs" in penalty[0].reason


def test_leading_von_initial_waiver_does_not_override_orcid_conflict() -> None:
    """Keep distinct identities separate after ignoring the particle."""
    left = author_from_row(
        {
            "author_id": "11",
            "surname": "Pfüren",
            "given_name": "Tavian",
            "affiliation_id_current": "901",
            "subject_areas": [{"code": 1107}],
            "orcid": "0000-0000-0000-001X",
        }
    )
    right = author_from_row(
        {
            "author_id": "22",
            "surname": "von Pfüren",
            "given_name": "T.",
            "affiliation_id_current": "901",
            "subject_areas": [{"code": 1107}],
            "orcid": "0000-0000-0000-0028",
        }
    )

    decision = score_pair(left, right)

    assert decision.label == "distinct"
    assert "orcid_conflict" in component_labels(decision)
    assert [
        c.weight for c in decision.components if c.label == SHORTENED_PRIMARY_SURNAME_LABEL
    ] == [0.0]


@pytest.mark.parametrize(
    ("left_surname", "right_surname", "given", "direct", "original_links", "penalty"),
    [
        ("Nelvark", "De Nelvark", "Tavian", "901", True, 0.0),
        ("Nelvark", "de Nelvark", "Távian", "901", True, 0.0),
        ("Nelvark", "de Nelvark", "T.", "901", True, -3.0),
        ("Nelvark", "de Nelvark", "Terian", "901", True, -3.0),
        ("Nelvark", "de Nelvark", "Tavian", "902", True, -3.0),
        ("Nelvark", "de Nelvark", "Tavian", "901", False, -3.0),
        ("Nelvark", "de Nelvark", "Tavian", "", True, -3.0),
        ("Nelvark", "del Nelvark", "Tavian", "901", True, -3.0),
        ("Nelvark", "de Nelvark Farnvick", "Tavian", "901", True, -3.0),
        ("Nelvark Farnvick", "de Farnvick Nelvark", "Tavian", "901", True, -3.0),
        ("de Nelvark", "de de Nelvark", "Tavian", "901", True, None),
        ("Nelvark", "Denelvark", "Tavian", "901", True, None),
    ],
)
def test_leading_de_requires_spelled_names_and_original_direct_affiliation(
    left_surname: str,
    right_surname: str,
    given: str,
    direct: str,
    original_links: bool,
    penalty: float | None,
) -> None:
    """Keep the original penalty unless the standalone particle is independently supported."""
    left = author_from_row(
        {
            "author_id": "11",
            "surname": left_surname,
            "given_name": "Tavian",
            "affiliation_ids_current": "[901]",
        }
    )
    right = author_from_row(
        {
            "author_id": "22",
            "surname": right_surname,
            "given_name": given,
            "affiliation_ids_current": "[901]",
        }
    )
    context = build_scoring_context(
        current_affiliations=(
            {
                "11": CurrentAffiliations(frozenset({"901"}), frozenset({"950"})),
                "22": CurrentAffiliations(
                    frozenset({direct} if direct else ()), frozenset({"950"})
                ),
            }
            if original_links
            else None
        )
    )

    for first, second in ((left, right), (right, left)):
        decision = score_pair(first, second, context=context)
        components = [c for c in decision.components if c.label == SHORTENED_PRIMARY_SURNAME_LABEL]
        assert [c.weight for c in components] == ([] if penalty is None else [penalty])
        if penalty == 0.0:
            assert "only a leading 'de' differs" in components[0].reason
        assert decision.left.surname == first.surname
        assert decision.right.surname == second.surname


def test_leading_de_waiver_preserves_orcid_conflicts() -> None:
    """Do not let a corroborated particle match override independent identity conflicts."""
    context = build_scoring_context(
        current_affiliations={
            key: CurrentAffiliations(frozenset({"901"}), frozenset()) for key in ("11", "22")
        }
    )
    left = author_from_row(
        {
            "author_id": "11",
            "surname": "Nelvark",
            "given_name": "Tavian",
            "orcid": "0000-0000-0000-001X",
        }
    )
    right = author_from_row(
        {
            "author_id": "22",
            "surname": "de Nelvark",
            "given_name": "Tavian",
            "orcid": "0000-0000-0000-0028",
        }
    )

    decision = score_pair(left, right, context=context)

    assert decision.label == "distinct"
    assert "orcid_conflict" in component_labels(decision)
    assert [
        c.weight for c in decision.components if c.label == SHORTENED_PRIMARY_SURNAME_LABEL
    ] == [0.0]


@pytest.mark.parametrize(
    "preferred",
    [{GIVEN_NAME_PREFERRED: "Terian"}, {SURNAME_PREFERRED: "de Nelvark Farnvick"}],
)
def test_leading_de_does_not_ignore_one_sided_preferred_name(
    preferred: dict[str, str],
) -> None:
    """Do not waive the penalty if the preferred field contradicts the fallback comparison."""
    context = build_scoring_context(
        current_affiliations={
            key: CurrentAffiliations(frozenset({"901"}), frozenset()) for key in ("11", "22")
        }
    )
    left = author_from_row({"author_id": "11", "surname": "Nelvark", "given_name": "Tavian"})
    right = author_from_row(
        {"author_id": "22", "surname": "de Nelvark", "given_name": "Tavian", **preferred}
    )

    decision = score_pair(left, right, context=context)

    assert [
        c.weight for c in decision.components if c.label == SHORTENED_PRIMARY_SURNAME_LABEL
    ] == [-3.0]


@pytest.mark.parametrize(
    (
        "title",
        "full_name",
        "has_staff",
        "witness_id",
        "witness_batch",
        "reverse_split",
        "corrected",
    ),
    [
        ("Prof", "Tavian Nelvark", True, "", "", False, True),
        ("pRoF.", "Nelvark Tavian", True, "", "", False, True),
        ("Prof.", "Tavian Nelvark", False, "33", "1", False, True),
        ("Prof.", "Tavian Nelvark", False, "33", "2", False, False),
        ("Prof.", "Tavian Nelvark", False, "11", "1", False, False),
        ("Prof.", "Tavian Nelvark", False, "", "", False, False),
        ("Prof.", "T. Nelvark", True, "33", "1", False, False),
        ("Prof Nelvark", "Tavian Nelvark", True, "", "", False, False),
        ("Proff", "Tavian Nelvark", True, "", "", False, False),
        ("Prof.", "Tavian Nelvark", True, "33", "1", True, False),
    ],
)
def test_title_only_surname_requires_a_unique_same_batch_name_split(
    title: str,
    full_name: str,
    has_staff: bool,
    witness_id: str,
    witness_batch: str,
    reverse_split: bool,
    corrected: bool,
) -> None:
    """Repair only a uniquely corroborated title shape and leave returned records intact."""
    staff = {"person_surname": "Nelvark", "person_name": "Tavian"} if has_staff else {}
    left = author_from_row(
        {
            "sc_id": "1",
            "author_id": "11",
            "surname": title,
            "given_name": full_name,
            SURNAME_PREFERRED: title,
            GIVEN_NAME_PREFERRED: full_name,
            **staff,
        }
    )
    initial_profile = author_from_row(
        {
            "sc_id": "1",
            "author_id": "22",
            "surname": "Nelvark",
            "given_name": "T.",
            SURNAME_PREFERRED: "Nelvark",
            GIVEN_NAME_PREFERRED: "T.",
        }
    )
    witness = author_from_row(
        {
            "sc_id": witness_batch,
            "author_id": witness_id,
            "surname": "Tavian" if reverse_split else "Nelvark",
            "given_name": "Nelvark" if reverse_split else "Tavian",
        }
    )

    for first, second in ((left, initial_profile), (initial_profile, left)):
        decision = score_pair(first, second, surname_witnesses=(witness,))
        diagnostics = [c for c in decision.components if c.label == "title_polluted_name_fields"]
        assert [c.weight for c in diagnostics] == ([0.0] if corrected else [])
        if corrected:
            assert {"surname_exact", "given_compatible"} <= component_labels(decision)
        assert decision.left is first
        assert decision.right is second
        assert left.surname == title
        assert left.given_name == full_name


def test_title_split_preserves_conflicting_orcids() -> None:
    """Correct name fields without overriding an unrelated identity conflict."""
    profiles = [
        author_from_row(
            {
                "sc_id": "1",
                "author_id": author_id,
                "surname": surname,
                "given_name": given_name,
                "person_surname": "Nelvark",
                "person_name": "Tavian",
                "orcid": orcid,
            }
        )
        for author_id, surname, given_name, orcid in (
            ("11", "Prof.", "Tavian Nelvark", "0000-0000-0000-001X"),
            ("22", "Nelvark", "Tavian", "0000-0000-0000-0028"),
        )
    ]

    decision = score_pair(*profiles)

    assert {"title_polluted_name_fields", "orcid_conflict"} <= component_labels(decision)
    assert decision.label == "distinct"


def test_shortened_primary_surname_is_soft_even_with_a_shared_alias() -> None:
    """Keep the penalty with a shared alias, but allow strong identity evidence."""
    left_row = {
        "author_id": "1",
        "surname": "Pfüren-Nelvark",
        "given_name": "Tobias",
        "name_variants": '[{"surname":"Pfüren","given_name":"Tobias"}]',
    }
    right_row = {"author_id": "2", "surname": "Pfüren", "given_name": "Tobias"}
    unanchored = score_pair(author_from_row(left_row), author_from_row(right_row))
    anchored = score_pair(
        author_from_row({**left_row, "orcid": "0000-0001-2345-6789"}),
        author_from_row({**right_row, "orcid": "0000-0001-2345-6789"}),
    )

    assert {"surname_exact", SHORTENED_PRIMARY_SURNAME_LABEL} <= component_labels(unanchored)
    assert anchored.raw_score == unanchored.raw_score + 100.0
    assert anchored.label == "same_author"


def test_preferred_surnames_separate_primary_and_variant_matches() -> None:
    """Reduce only the surname score when a shared search name masks a compound."""
    search = {"surname": "Farnvick", "given_name": "Tavian", "affiliation_ids_current": "[901]"}
    left = {"author_id": "101", **search}
    right = {"author_id": "102", **search}
    legacy = score_pair(author_from_row(left), author_from_row(right))
    first = author_from_row({**left, SURNAME_PREFERRED: "Farnvick-Merrow"})
    second = author_from_row({**right, SURNAME_PREFERRED: "Farnvick"})
    scored = score_pair(first, second)
    reversed_pair = score_pair(second, first)

    assert legacy.label == "same_author"
    assert scored.label == reversed_pair.label == "possible_same_author"
    assert scored.raw_score == reversed_pair.raw_score == legacy.raw_score - 3.0
    before = {item.label: item for item in legacy.components}
    after = {item.label: item for item in scored.components}
    assert "surname_exact" in before and "surname_exact" not in after
    assert after["surname_variant_exact"].weight == 0.0
    assert "farnvick merrow <-> farnvick" in after["surname_variant_exact"].reason
    assert after[SHORTENED_PRIMARY_SURNAME_LABEL].weight == -3.0
    assert "preferred Scopus surnames" in after[SHORTENED_PRIMARY_SURNAME_LABEL].reason
    assert {key: item for key, item in before.items() if not key.startswith("surname_")} == {
        key: item
        for key, item in after.items()
        if not key.startswith("surname_") and key != SHORTENED_PRIMARY_SURNAME_LABEL
    }


@pytest.mark.parametrize("unusable", [None, "", " ", "! - !"])
def test_one_missing_preferred_surname_keeps_the_legacy_pair(unusable: str | None) -> None:
    """Do not combine a preferred surname on one side with a search name on the other."""
    left = {"author_id": "101", "surname": "Farnvick-Merrow", "given_name": "Tavian"}
    right = {"author_id": "102", "surname": "Farnvick", "given_name": "Tavian"}
    context = build_scoring_context(
        structured_profile_names={
            "101": StructuredProfileName("farnvick", "tavian"),
            "102": StructuredProfileName("farnvick", "tavian"),
        }
    )
    legacy = score_pair(author_from_row(left), author_from_row(right), context=context)
    partial = score_pair(
        author_from_row({**left, SURNAME_PREFERRED: "Farnvick-Merrow"}),
        author_from_row({**right, SURNAME_PREFERRED: unusable}),
        context=context,
    )
    assert partial.components == legacy.components
    assert (partial.raw_score, partial.confidence, partial.label) == (
        legacy.raw_score,
        legacy.confidence,
        legacy.label,
    )


def test_equal_preferred_surnames_replace_the_search_name_penalty() -> None:
    """Treat equivalent preferred forms as exact even when the search names differ."""
    left = {"author_id": "101", "surname": "Färnvick-Merrow", "given_name": "Tavian"}
    right = {"author_id": "102", "surname": "Färnvick", "given_name": "Tavian"}
    legacy = score_pair(author_from_row(left), author_from_row(right))
    preferred = score_pair(
        author_from_row({**left, SURNAME_PREFERRED: "Färnvick-Merrow"}),
        author_from_row({**right, SURNAME_PREFERRED: "Faernvick Merrow"}),
    )
    assert SHORTENED_PRIMARY_SURNAME_LABEL in component_labels(legacy)
    assert SHORTENED_PRIMARY_SURNAME_LABEL not in component_labels(preferred)
    exact = next(item for item in preferred.components if item.label == "surname_exact")
    assert "preferred surnames: farnvick merrow" in exact.reason
    assert preferred.raw_score == legacy.raw_score + 3.0


@pytest.mark.parametrize(
    ("structured", "weight"),
    [
        (
            {
                "1": StructuredProfileName("tervon", ""),
                "2": StructuredProfileName("tervon", "other"),
            },
            0.0,
        ),
        (
            {
                "1": StructuredProfileName("tervon vasnek", "tervon"),
                "2": StructuredProfileName("tervon", "tervon vasnek"),
            },
            -3.0,
        ),
        (
            {
                "1": StructuredProfileName("vasnek", "nora"),
                "2": StructuredProfileName("tervon", "nora"),
            },
            -3.0,
        ),
        ({"1": StructuredProfileName("tervon", "nora")}, -3.0),
    ],
)
def test_shortened_surname_penalty_is_waived_only_for_identical_source_surnames(
    structured: dict[str, StructuredProfileName], weight: float
) -> None:
    """An original surname match can only waive, not redefine, a baseline penalty."""
    left = author_from_row({"author_id": "1", "surname": "Tervon-Vasnek", "given_name": "Nora"})
    right = author_from_row({"author_id": "2", "surname": "Tervon", "given_name": "Nora"})
    context = build_scoring_context(structured_profile_names=structured)
    forward = score_pair(left, right, context=context)
    reverse = score_pair(right, left, context=context)
    penalty = next(c for c in forward.components if c.label == SHORTENED_PRIMARY_SURNAME_LABEL)
    assert penalty == next(c for c in reverse.components if c.label == penalty.label)
    assert penalty.weight == weight
    if weight == 0.0:
        assert "identical original structured Scopus surname 'tervon'" in penalty.reason
    else:
        assert "matcher-derived names" in penalty.reason

    baseline = score_pair(left, right)
    assert forward.raw_score == baseline.raw_score + 3.0 + weight
    assert [c for c in forward.components if c.label != penalty.label] == [
        c for c in baseline.components if c.label != penalty.label
    ]


def test_structured_source_cannot_create_a_surname_penalty() -> None:
    """Keep the original score even when the structured fields form a strict subset."""
    left = author_from_row({"author_id": "1", "surname": "Drelvik", "given_name": "Clara"})
    right = author_from_row({"author_id": "2", "surname": "Volnert", "given_name": "Clara"})
    context = build_scoring_context(
        structured_profile_names={
            "1": StructuredProfileName("volnert drelvik", "clara"),
            "2": StructuredProfileName("volnert", "clara"),
        }
    )

    decision = score_pair(left, right, context=context)

    assert SHORTENED_PRIMARY_SURNAME_LABEL not in component_labels(decision)
    assert decision.raw_score == score_pair(left, right).raw_score


@pytest.mark.parametrize(
    ("left_slots", "right_slots", "direct", "expected"),
    [
        (";;10", ";;11", (), "vienna / AUT"),
        (";;10", ";;13", (), None),
        (";;10", ";;999", (), None),
        ("10;;", ";;11", (), None),  # Own position.
        ("10;12", ";;12", (), None),  # Unaligned source row.
        (None, ";;11", (), None),
        (";;10", ";;11", (("vienna", "AUT"),), None),
        (";;10-12", ";;11-12", (("vienna", "AUT"),), "berlin / DEU"),
        (";;10-12", ";;11-12", (("vienna", "AUT"), ("berlin", "DEU")), None),
        (";;10-12", ";;11-12", (), "berlin / DEU, vienna / AUT"),
    ],
)
def test_publication_address_requires_additional_coauthor_pairs(
    left_slots: str | None,
    right_slots: str,
    direct: tuple[CityCountry, ...],
    expected: str | None,
) -> None:
    """Keep position ownership and exclude all direct matches from coauthor evidence."""
    left = make_author("1", "Thomas", "T")
    right = make_author("2", "Thomas", "T")
    articles = pd.DataFrame(
        {
            "eid": ["A", "B"],
            "author_ids": ["1;5;3", "2;6;4"],
            "author_afids": [left_slots, right_slots],
            "affiliation_city": ["Vienna", "Vienna"],
            "affiliation_country": ["Austria", "Austria"],
        }
    )
    context = build_scoring_context(
        article_author_df=articles,
        author_addresses={"1": frozenset(direct), "2": frozenset(direct)},
        affiliation_addresses={
            "10": ("vienna", "AUT"),
            "11": ("vienna", "AUT"),
            "12": ("berlin", "DEU"),
            "13": ("vienna", "DEU"),
        },
    )
    decision = score_pair(left, right, context=context)
    components = [item for item in decision.components if item.label == "publication_address_match"]

    if expected is None:
        assert components == []
    else:
        assert [(item.weight, item.reason) for item in components] == [
            (2.0, f"matching coauthor address city/country pairs: {expected}")
        ]
    assert ("author_address_match" in component_labels(decision)) == bool(direct)


@pytest.mark.parametrize(
    ("right_addresses", "expected_weights"),
    [
        (frozenset({("vienna", "AUT"), ("berlin", "DEU")}), [0.0]),
        (frozenset({("vienna", "DEU")}), []),
        (frozenset({("graz", "AUT")}), []),
        (frozenset(), []),
    ],
)
def test_author_address_requires_a_shared_pair(
    right_addresses: frozenset[CityCountry], expected_weights: list[float]
) -> None:
    """Reject shared cities and countries when they are not the same address."""
    left = make_author("1", "Thomas", "T")
    right = make_author("2", "Thomas", "T")
    context = build_scoring_context(
        author_addresses={
            "1": frozenset({("vienna", "AUT"), ("berlin", "DEU")}),
            "2": right_addresses,
        }
    )
    decision = score_pair(left, right, context=context)
    assert [
        item.weight for item in decision.components if item.label == "author_address_match"
    ] == expected_weights


def test_direct_address_does_not_raise_pair_above_threshold() -> None:
    """Report a shared address without changing the score or decision."""
    left = make_author("1", "Gerald", "G", affiliation="101928095")
    right = make_author("2", "G.", "G", affiliation="101928095")
    location = frozenset({("vienna", "AUT")})
    context = build_scoring_context(author_addresses={"1": location, "2": location})

    baseline = score_pair(left, right)
    reported = score_pair(left, right, context=context)

    assert baseline.raw_score == reported.raw_score == 5.0
    assert baseline.confidence == reported.confidence
    assert baseline.label == reported.label == "possible_same_author"
    direct = next(item for item in reported.components if item.label == "author_address_match")
    assert direct.weight == 0.0
    assert "vienna / AUT" in direct.reason
    assert [item for item in reported.components if item is not direct] == baseline.components


def test_address_rules_do_not_fall_back_to_raw_profile_fields() -> None:
    """Shared profile fields without direct or coauthor provenance do not score."""
    fields = {
        "city": "Vienna",
        "country": "Austria",
        "publication_city": "Vienna",
        "publication_country": "Austria",
    }
    left = author_from_row({"author_id": "1", **fields})
    right = author_from_row({"author_id": "2", **fields})

    decision = score_pair(left, right)

    assert {"author_address_match", "publication_address_match"}.isdisjoint(
        component_labels(decision)
    )


def test_publication_address_does_not_use_aggregate_or_unlinked_rows() -> None:
    """A row sharing an EID cannot transfer its coauthors to an absent author."""
    left = make_author("1", "Thomas", "T")
    right = make_author("2", "Thomas", "T")
    articles = pd.DataFrame(
        {
            "eid": ["A", "A", "B"],
            "author_ids": ["1", "3;4", "2;5"],
            "author_afids": [None, ";10", ";10"],
            "city": ["Vienna", "Vienna", "Vienna"],
            "country": ["Austria", "Austria", "Austria"],
        }
    )

    decision = score_pair(
        left,
        right,
        context=build_scoring_context(
            article_author_df=articles, affiliation_addresses={"10": ("vienna", "AUT")}
        ),
    )

    assert "publication_address_match" not in component_labels(decision)


def test_publication_address_excludes_both_focal_ids_on_shared_papers() -> None:
    """Neither focal profile is permitted to supply a coauthor address."""
    left = make_author("1", "Thomas", "T")
    right = make_author("2", "Thomas", "T")
    articles = pd.DataFrame(
        {"eid": ["A", "B"], "author_ids": ["1;2;3", "1;2;4"], "author_afids": ["10;;", ";10;"]}
    )
    context = build_scoring_context(
        article_author_df=articles, affiliation_addresses={"10": ("vienna", "AUT")}
    )
    assert "publication_address_match" not in component_labels(
        score_pair(left, right, context=context)
    )


def test_orcid_is_a_strong_anchor_and_overrides_temporal_conflict() -> None:
    left = make_author(
        "1",
        "Otto",
        "O",
        orcid="0000-0001-2345-6789",
        publication_range=PublicationRange(1907, 1942),
    )
    right = make_author(
        "2",
        "Otto",
        "O",
        orcid="0000-0001-2345-6789",
        publication_range=PublicationRange(2011, 2026),
    )
    decision = score_pair(left, right)
    assert decision.label == "same_author"
    assert {"orcid_match", "publication_range_gap_conflict"} <= component_labels(decision)


def test_temporal_conflict_blocks_match_without_strong_anchor() -> None:
    left = make_author("1", "Otto", "O", publication_range=PublicationRange(1907, 1942))
    right = make_author("2", "Otto", "O", publication_range=PublicationRange(2011, 2026))
    decision = score_pair(left, right)
    assert decision.label == "distinct"
    assert "publication_range_gap_conflict" in component_labels(decision)


def test_publication_gap_is_diagnostic_but_span_remains_a_hard_conflict() -> None:
    left = make_author("1", "Otto", "O", publication_range=PublicationRange(1907, 1942))
    right = make_author("2", "Otto", "O", publication_range=PublicationRange(2011, 2026))
    decision = score_pair(left, right)
    assert decision.label == "distinct"
    assert {
        "publication_range_gap_conflict",
        "publication_range_span_conflict",
    } <= component_labels(decision)

    left = make_author("3", "Otto", "O", publication_range=PublicationRange(1960, 1970))
    right = make_author("4", "Otto", "O", publication_range=PublicationRange(1996, 2023))
    decision = score_pair(left, right, same_author_score_threshold=3.0)
    assert decision.label == "same_author"
    assert [(c.label, c.weight) for c in decision.components if "gap" in c.label] == [
        ("publication_range_gap_conflict", 0.0)
    ]
    assert "publication_range_span_conflict" not in component_labels(decision)

    left = make_author("5", "Otto", "O", publication_range=PublicationRange(1950, 2025))
    right = make_author("6", "O.", "O", publication_range=PublicationRange(1960, 1970))
    decision = score_pair(left, right, same_author_score_threshold=3.0)
    assert decision.label == "distinct"
    assert "publication_range_span_conflict" in component_labels(decision)
    assert "publication_range_gap_conflict" not in component_labels(decision)


@pytest.mark.parametrize(
    ("left_codes", "right_codes", "weight", "specific", "parents"),
    [
        ((1103,), (1103,), 3.0, "1103 (Animal Science and Zoology)", "1100"),
        ((1103,), (1105,), 1.5, "none", "1100"),
        ((1103,), (1708,), 0.0, "", ""),
        ((1103, 1708), (1103, 1712), 3.0, "1103 (Animal Science and Zoology)", "1700"),
        ((1103, 1105), (1103, 1105), 3.0, "1105 (Ecology", "1100"),
        ((1100,), (1100,), 1.5, "none", "1100"),
        ((1100,), (1103,), 1.5, "none", "1100"),
        ((), (1103,), 0.0, "", ""),
        ((), (), 0.0, "", ""),
    ],
)
def test_hierarchical_subject_overlap(
    left_codes: tuple[int, ...],
    right_codes: tuple[int, ...],
    weight: float,
    specific: str,
    parents: str,
) -> None:
    left = make_author("1", "Thomas", "T")
    right = make_author("2", "Thomas", "T")
    left.subject_areas = parse_subject_areas([{"code": code} for code in left_codes])
    right.subject_areas = parse_subject_areas([{"code": code} for code in right_codes])
    decision = score_pair(left, right)
    overlaps = [item for item in decision.components if item.label == SUBJECT_AREA_OVERLAP_LABEL]
    assert len(overlaps) == int(weight > 0)
    assert sum(item.weight for item in overlaps) == weight
    assert component_labels(decision).isdisjoint(
        {"article_subject_overlap", "profile_subject_overlap", "subject_conflict"}
    )
    if overlaps:
        reason = overlaps[0].reason
        assert f"+{weight:.2f}" in reason
        assert specific in reason.split("parent categories:")[0]
        assert parents in reason.split("parent categories:")[1]


def test_combined_article_and_profile_subject_evidence_scores_once() -> None:
    left = make_author("1", "Thomas", "T")
    right = make_author("2", "Thomas", "T")
    left.subject_areas = parse_subject_areas([{"code": 1103}])
    right.subject_areas = parse_subject_areas([{"code": 1105}, {"code": 1708}])
    articles = pd.DataFrame(
        {
            "author_ids": ["1", "2"],
            "eid": ["A", "B"],
            "subject_areas": ['[{"code":1708},{"code":1103}]', [{"code": 1712}]],
        }
    )
    decision = score_pair(left, right, context=build_scoring_context(articles))
    overlaps = [item for item in decision.components if item.label == SUBJECT_AREA_OVERLAP_LABEL]
    assert len(overlaps) == 1
    assert overlaps[0].weight == 3.0
    assert "exact subcategory" in overlaps[0].reason
    assert "1708 (Hardware and Architecture)" in overlaps[0].reason
    assert "1100 (General Agricultural and Biological Sciences)" in overlaps[0].reason


def test_parent_only_article_overlap_does_not_reach_unchanged_merge_threshold() -> None:
    left = make_author("1", "Thomas", "T")
    right = make_author("2", "Thomas", "T")
    articles = pd.DataFrame(
        {
            "author_ids": ["1", "2"],
            "eid": ["A", "B"],
            "subject_areas": ['[{"code":1103}]', '[{"code":1105}]'],
        }
    )

    decision = score_pair(left, right, context=build_scoring_context(articles))

    assert decision.raw_score == 4.5
    assert decision.label == "possible_same_author"


def test_external_citations_count_only_third_party_shared_citers() -> None:
    left = make_author("1", "Thomas", "TJ")
    right = make_author("2", "Thomas", "TJ")
    articles = pd.DataFrame({"author_ids": ["1", "2"], "eid": ["A", "B"]})
    references = pd.DataFrame(
        {
            "citing_eid": ["X", "X", "Y", "Y", "A"],
            "cited_eid": ["A", "B", "A", "B", "B"],
        }
    )
    decision = score_pair(
        left,
        right,
        context=build_scoring_context(
            [left, right], article_author_df=articles, article_reference_df=references
        ),
    )
    cocitation = next(item for item in decision.components if item.label == "co_citation")
    assert cocitation.weight == 3.0
    assert cocitation.reason == "shared citing papers: 2"


def test_given_name_and_initial_conflicts_block_high_contextual_overlap() -> None:
    left = make_author("1", "Christian", "C")
    right = make_author("2", "Peter R.", "PR")
    context = build_scoring_context(
        article_author_df=pd.DataFrame(
            [
                {
                    "eid": "A",
                    "author_ids": "1;3;4",
                    "author_names": "Müller, Christian;A;B",
                    "source_title": "Nature",
                    "country": "Germany",
                    "city": "Vienna",
                },
                {
                    "eid": "B",
                    "author_ids": "2;3;4",
                    "author_names": "Mueller, Peter R.;A;B",
                    "source_title": "Nature",
                    "country": "Germany",
                    "city": "Vienna",
                },
            ]
        )
    )
    decision = score_pair(left, right, context=context)
    labels = component_labels(decision)
    assert decision.label == "distinct"
    assert "given_conflict_with_initials_conflict" in labels
    assert "shared_coauthors" in labels


def test_reliable_gender_conflict_with_shared_initial_uses_overlap_component() -> None:
    left = make_author("1", "Thomas", "T")
    right = make_author("2", "Theresa", "T")
    articles = pd.DataFrame(
        [
            {
                "author_ids": "1;3",
                "author_afids": ";10",
                "eid": "A1",
                "source_title": "Nature",
                "country": "AUT",
                "city": "Vienna",
            },
            {
                "author_ids": "2;3",
                "author_afids": ";10",
                "eid": "B1",
                "source_title": "Nature",
                "country": "AUT",
                "city": "Vienna",
            },
        ]
    )

    decision = score_pair(
        left,
        right,
        context=build_scoring_context(articles, affiliation_addresses={"10": ("vienna", "AUT")}),
    )
    labels = component_labels(decision)

    assert decision.label == "distinct"
    assert "given_gender_conflict" in labels
    assert "given_conflict_with_initial_overlap" in labels
    assert "given_conflict_with_initials_conflict" not in labels


def test_ernst_gudrun_and_manuela_wolfgang_gender_conflicts_block_same_author() -> None:
    for left_name, right_name in [("Ernst", "Gudrun E."), ("Manuela", "Wolfgang M.")]:
        decision = score_pair(
            make_author(
                "1", left_name, "E" if left_name == "Ernst" else "M", affiliation="60018163"
            ),
            make_author(
                "2", right_name, "GE" if left_name == "Ernst" else "WM", affiliation="60018163"
            ),
        )
        labels = component_labels(decision)
        assert decision.label == "distinct"
        assert "given_gender_conflict" in labels


def test_overlapping_initial_conflict_is_capped_but_orcid_overrides() -> None:
    left = make_author("1", "Christian", "C")
    right = make_author("2", "Dennis C.", "DC")
    context = build_scoring_context(
        article_author_df=pd.DataFrame(
            [
                {
                    "eid": "A",
                    "author_ids": "1;3",
                    "author_afids": ";10",
                    "subject_areas": '[{"area":"Medicine","code":2700}]',
                    "publication_name": "Shared Journal",
                    "country": "Austria",
                    "city": "Vienna",
                },
                {
                    "eid": "B",
                    "author_ids": "2;4",
                    "author_afids": ";10",
                    "subject_areas": '[{"area":"Medicine","code":2700}]',
                    "publication_name": "Shared Journal",
                    "country": "Austria",
                    "city": "Vienna",
                },
            ]
        ),
        affiliation_addresses={"10": ("vienna", "AUT")},
    )
    decision = score_pair(left, right, context=context)
    assert decision.raw_score >= 5.0
    assert decision.label == "possible_same_author"
    conflict = next(
        item for item in decision.components if item.label == "given_conflict_with_initial_overlap"
    )
    assert conflict.weight == -3.0
    anchored = score_pair(
        make_author("3", "Christian", "C", orcid="0000-0001-2345-6789"),
        make_author("4", "Dennis C.", "DC", orcid="0000-0001-2345-6789"),
    )
    assert anchored.label == "same_author"
    assert "orcid_match" in component_labels(anchored)


def test_initial_only_later_and_first_name_cases_keep_source_thresholds() -> None:
    left = make_author("1", "Karl Heinz", "KH", affiliation="60000001")
    right = make_author("2", "H.", "H", affiliation="60000001")
    articles = pd.DataFrame(
        [
            {
                "eid": "A",
                "author_ids": "1;3",
                "author_afids": "10;10",
                "subject_areas": '[{"area":"Medicine","code":2700}]',
                "country": "AUT",
                "city": "Vienna",
            },
            {
                "eid": "B",
                "author_ids": "2;4",
                "author_afids": "10;10",
                "subject_areas": '[{"area":"Medicine","code":2700}]',
                "country": "AUT",
                "city": "Vienna",
            },
        ]
    )
    context = build_scoring_context(
        article_author_df=articles, affiliation_addresses={"10": ("vienna", "AUT")}
    )
    later = score_pair(left, right, context=context)
    assert later.raw_score == 7.5
    assert later.label == "possible_same_author"
    assert "initial_only_later_given_initial" in component_labels(later)

    first_left = make_author("3", "Michael", "M", affiliation="60000001")
    first_right = make_author("4", "M.", "M", affiliation="60000001")
    first = score_pair(first_left, first_right, context=context)
    assert first.raw_score >= 6.0
    assert first.label == "possible_same_author"
    assert "initial_only_given_name_match" in component_labels(first)

    relaxed = replace(context, require_initial_only_anchor=False)
    promoted = score_pair(first_left, first_right, context=relaxed)
    assert promoted.label == "same_author"
    assert promoted.raw_score == first.raw_score
    assert promoted.components == first.components
    assert score_pair(left, right, context=relaxed) == later
    assert (
        score_pair(
            first_left,
            first_right,
            context=relaxed,
            same_author_score_threshold=first.raw_score + 1,
        ).label
        == "possible_same_author"
    )

    anchored = score_pair(
        make_author("5", "Karl Heinz", "KH", orcid="0000-0001-2345-6789"),
        make_author("6", "H.", "H", orcid="0000-0001-2345-6789"),
    )
    assert anchored.label == "same_author"
    assert {"initial_only_later_given_initial", "orcid_match"} <= component_labels(anchored)


def test_full_given_name_initial_compatibility_and_exact_threshold() -> None:
    compatible = score_pair(make_author("1", "Christian", "C"), make_author("2", "C.", "C"))
    assert "given_compatible" in component_labels(compatible)
    assert not any(label.startswith("given_conflict") for label in component_labels(compatible))
    assert "initials_conflict" not in component_labels(compatible)

    left = make_author("3", "Rudolf", "R")
    right = make_author("4", "R.", "R")
    context = build_scoring_context(
        article_author_df=pd.DataFrame(
            [
                {
                    "eid": "A",
                    "author_ids": "3",
                    "subject_areas": '[{"area":"Physical and Theoretical Chemistry","code":1606}]',
                },
                {
                    "eid": "B",
                    "author_ids": "4",
                    "subject_areas": '[{"area":"Physical and Theoretical Chemistry","code":1606}]',
                },
            ]
        )
    )
    default = score_pair(left, right, context=context)
    lowered = score_pair(left, right, context=context, same_author_score_threshold=3.0)
    assert default.raw_score == 4.0
    assert default.label == "possible_same_author"
    # The source implementation's initial-only risk cap takes precedence over
    # a lowered same-author threshold for this pair.
    assert lowered.label == "possible_same_author"


@pytest.mark.parametrize(
    ("left_current", "right_current", "left_parent", "right_parent", "reason"),
    [
        ("[901]", "[902]", "[950.0]", "['950']", "matching current parent affiliation ID: 950"),
        ("[901]", "[901]", "[950]", "[950]", "matching current affiliation ID: 901"),
        ("[901]", "[901]", None, None, "matching current affiliation ID: 901"),
        ("[901]", "[902]", None, "[950]", None),
        ("[901]", "[902]", "[-9999]", "[-9999]", None),
        ("[901]", "[902]", "[902]", "[901]", None),
    ],
)
def test_current_affiliation_pair_bonus_uses_parent_fallback_without_stacking(
    left_current: str,
    right_current: str,
    left_parent: str | None,
    right_parent: str | None,
    reason: str | None,
) -> None:
    """Keep the original bonus and match explicit parents only against each other."""
    profiles = [
        author_from_row(
            {
                **make_author(author_id, "Tavian", "T").raw,
                "affiliation_ids_current": current,
                **({"affiliation_ids_current_parent": parent} if parent is not None else {}),
            }
        )
        for author_id, current, parent in (
            ("71", left_current, left_parent),
            ("72", right_current, right_parent),
        )
    ]
    context = build_scoring_context(
        scoring_weights=PairScoringWeights(current_affiliation_id_match=3)
    )
    for left, right in (profiles, profiles[::-1]):
        decision = score_pair(left, right, context=context)
        matches = [c for c in decision.components if c.label == "current_affiliation_id_match"]
        assert [(c.weight, c.reason) for c in matches] == ([(3, reason)] if reason else [])


def test_affiliation_match_normalization_and_missing_sentinels() -> None:
    decision = score_pair(
        make_author("1", "Gerald", "G", affiliation="101928095.0"),
        make_author("2", "G.", "G", affiliation="['101928095', '60013500']"),
    )
    match = next(
        item for item in decision.components if item.label == "current_affiliation_id_match"
    )
    assert match.weight == 4.0
    assert decision.raw_score == 5.0
    assert decision.label == "possible_same_author"
    no_match = score_pair(
        make_author("3", "Gerald", "G", affiliation="-9999"),
        make_author("4", "G.", "G", affiliation=""),
    )
    assert "current_affiliation_id_match" not in component_labels(no_match)
    missing = make_author("5", "Gerald", "G")
    missing.raw = {"affiliation_id_current": pd.NA}
    also_missing = make_author("6", "G.", "G")
    also_missing.raw = {"affiliation_id_current": pd.NA}
    assert "current_affiliation_id_match" not in component_labels(score_pair(missing, also_missing))


def test_transliteration_compound_surnames_and_transposed_fields() -> None:
    transliterated = score_pair(
        make_author("1", "Thomas", "T"),
        author_from_row(
            {
                "author_id": "2",
                "name": "Mueller, T.",
                "surname": "Mueller",
                "given_name": "T.",
                "initials": "T",
                "indexed_name": "Mueller T",
                "name_variants": "[]",
                "subject_areas": "[]",
            }
        ),
    )
    assert "surname_exact" in component_labels(transliterated)
    assert "surname_conflict" not in component_labels(transliterated)
    compound = score_pair(
        author_from_row(
            {
                "author_id": "7",
                "name": "Mueller-Lynch, Thomas",
                "surname": "Mueller-Lynch",
                "given_name": "Thomas",
                "initials": "T",
                "indexed_name": "Mueller-Lynch T",
                "name_variants": "[]",
                "subject_areas": "[]",
            }
        ),
        author_from_row(
            {
                "author_id": "8",
                "name": "Müller, Thomas",
                "surname": "Müller",
                "given_name": "Thomas",
                "initials": "T",
                "indexed_name": "Müller T",
                "name_variants": "[]",
                "subject_areas": "[]",
            }
        ),
    )
    assert "surname_compatible" in component_labels(compound)
    assert "surname_conflict" not in component_labels(compound)
    assert surname_compatible("windisch gratz", "windischgratz")
    assert surname_compatible("windisch-graetz", "windischgraetz")
    assert not surname_compatible("windisch gratz", "windischgarten")
    assert not surname_compatible("mayer", "mayr")
    assert compound_match("windisch gratz, michala", "windischgratz, michala")

    transposed = score_pair(
        author_from_row(
            {
                "author_id": "5",
                "name": "Bednar, Thomas",
                "surname": "Bednar",
                "given_name": "Thomas",
                "initials": "T",
                "indexed_name": "Bednar T",
                "name_variants": "[]",
                "subject_areas": "[]",
            }
        ),
        author_from_row(
            {
                "author_id": "6",
                "name": "Thomas, Bednar",
                "surname": "Thomas",
                "given_name": "Bednar",
                "initials": "B",
                "indexed_name": "Thomas B",
                "name_variants": "[]",
                "subject_areas": "[]",
            }
        ),
    )
    assert "transposed_name_fields" in component_labels(transposed)
    assert not any(label.startswith("given_conflict") for label in component_labels(transposed))
    assert "initials_conflict" not in component_labels(transposed)
    assert transposed.label == "distinct"

    compatible_transposed = score_pair(
        author_from_row(
            {
                "author_id": "9",
                "name": "Leutgeb-Schuster, Elisabeth",
                "surname": "Leutgeb-Schuster",
                "given_name": "Elisabeth",
                "initials": "E",
                "indexed_name": "Leutgeb-Schuster E",
                "name_variants": "[]",
                "subject_areas": "[]",
            }
        ),
        author_from_row(
            {
                "author_id": "10",
                "name": "Elisabeth, Leutgeb Schuster",
                "surname": "Elisabeth",
                "given_name": "Leutgeb Schuster",
                "initials": "L",
                "indexed_name": "Elisabeth L",
                "name_variants": "[]",
                "subject_areas": "[]",
            }
        ),
    )
    assert "transposed_name_fields" in component_labels(compatible_transposed)
    assert not any(
        label.startswith("given_conflict") for label in component_labels(compatible_transposed)
    )
    assert "initials_conflict" not in component_labels(compatible_transposed)
    assert compatible_transposed.label == "distinct"


def test_fused_compound_surname_matches_and_single_shared_initial_is_neutral() -> None:
    left = author_from_row(
        {
            "author_id": "1",
            "name": "Windisch Gratz, Michaela",
            "surname": "Windisch Gratz",
            "given_name": "Michaela",
            "initials": "M",
            "indexed_name": "Windisch Gratz M",
            "name_variants": "[]",
            "subject_areas": "[]",
        }
    )
    right = author_from_row(
        {
            "author_id": "2",
            "name": "Windischgraetz, Michaela",
            "surname": "Windischgraetz",
            "given_name": "Michaela",
            "initials": "M",
            "indexed_name": "Windischgraetz M",
            "name_variants": "[]",
            "subject_areas": "[]",
        }
    )
    labels = component_labels(score_pair(left, right))
    assert "surname_compatible" in labels
    assert "surname_conflict" not in labels

    josef = make_author("3", "Josef S.", "JS")
    sandra = make_author("4", "Sandra", "S")
    decision = score_pair(josef, sandra)
    assert "shared_initials_2" not in component_labels(decision)
    assert "shared_initials_gt2" not in component_labels(decision)
    assert "initials_conflict" not in component_labels(decision)
    assert "given_gender_conflict" in component_labels(decision)
    assert decision.label == "distinct"


def test_subject_code_missing_broad_and_parent_scoring_rules() -> None:
    left = make_author("1", "Thomas", "T")
    right = make_author("2", "Thomas", "T")
    left.subject_areas = parse_subject_areas('[{"area":"Unknown","code":0}]')
    right.subject_areas = parse_subject_areas('[{"area":"Unknown","code":3104}]')
    assert "subject_conflict" not in component_labels(score_pair(left, right))

    left.subject_areas = parse_subject_areas('[{"area":"Computer Science","code":17}]')
    right.subject_areas = parse_subject_areas('[{"area":"Software","code":1712}]')
    labels = component_labels(score_pair(left, right))
    assert SUBJECT_AREA_OVERLAP_LABEL not in labels
    assert "subject_conflict" not in labels


def test_frequency_scoring_uses_corpus_counts() -> None:
    common_left = make_author("1", "Thomas", "T")
    common_right = make_author("2", "Thomas", "T")
    rare_left = make_author("3", "Xaver", "X")
    rare_right = make_author("4", "Xaver", "X")
    frequency = pd.DataFrame(
        {"given_name": ["Thomas"] * 20 + [f"Rare{i}" for i in range(20)] + ["Xaver"]}
    )
    common = score_pair(
        common_left,
        common_right,
        context=build_scoring_context([common_left, common_right], name_frequency_df=frequency),
    )
    rare = score_pair(
        rare_left,
        rare_right,
        context=build_scoring_context([rare_left, rare_right], name_frequency_df=frequency),
    )
    assert "shared_first_name_general" in component_labels(common)
    assert "shared_first_name_nongeneral" in component_labels(rare)


def test_citation_components_include_self_citation_coupling_and_cocitation() -> None:
    left = make_author("1", "Thomas", "TJ")
    right = make_author("2", "Thomas", "TJ")
    articles = pd.DataFrame(
        [
            {"author_ids": "1", "eid": "A1", "cited_eid": "B1"},
            {"author_ids": "1", "eid": "A1", "cited_eid": "R1"},
            {"author_ids": "2", "eid": "B1", "cited_eid": "R1"},
            {"author_ids": "3", "eid": "C1", "cited_eid": "A1"},
            {"author_ids": "3", "eid": "C1", "cited_eid": "B1"},
        ]
    )
    decision = score_pair(left, right, context=build_scoring_context(articles))
    assert {"self_citation", "bibliographic_coupling", "co_citation"} <= component_labels(decision)
    assert decision.label == "same_author"


def test_external_reference_edges_are_linked_after_candidate_filtering() -> None:
    left = make_author("1", "Thomas", "TJ")
    right = make_author("2", "Thomas", "TJ")
    articles = pd.DataFrame([{"author_ids": "1", "eid": "A"}, {"author_ids": "2", "eid": "B"}])
    references = pd.DataFrame(
        [{"citing_eid": "X", "cited_eid": "A"}, {"citing_eid": "X", "cited_eid": "B"}]
    )
    context = build_scoring_context(
        [left, right], article_author_df=articles, article_reference_df=references
    )
    decision = score_pair(left, right, context=context)
    evidence = next(item for item in decision.components if item.label == "co_citation")
    assert evidence.weight == 2.0
    assert evidence.reason == "shared citing papers: 1"


def test_article_journal_address_and_coauthor_name_evidence() -> None:
    left = make_author("1", "Thomas", "TJ")
    right = make_author("2", "Thomas", "TJ")
    articles = pd.DataFrame(
        [
            {
                "author_ids": "1;3",
                "author_afids": ";10",
                "eid": "A1",
                "source_title": "Nature",
                "country": "AUT",
                "city": "Vienna",
            },
            {
                "author_ids": "2;3",
                "author_afids": ";10",
                "eid": "B1",
                "source_title": "Nature",
                "country": "AUT",
                "city": "Vienna",
            },
        ]
    )
    decision = score_pair(
        left,
        right,
        context=build_scoring_context(articles, affiliation_addresses={"10": ("vienna", "AUT")}),
    )
    assert {"journal_match", "shared_coauthors", "publication_address_match"} <= component_labels(
        decision
    )

    names = pd.DataFrame(
        [
            {
                "author_ids": "1",
                "eid": "C1",
                "author_names": "Müller, Thomas;Smith, Alice;Jones, Bob",
            },
            {
                "author_ids": "2",
                "eid": "C2",
                "author_names": "Müller, Thomas;Smith, Alice;Miller, Carol",
            },
        ]
    )
    by_name = score_pair(left, right, context=build_scoring_context(names))
    assert "shared_coauthors" in component_labels(by_name)


def test_publication_name_word_order_does_not_count_author_as_shared_coauthor() -> None:
    left = author_from_row(
        {
            "author_id": "990000001",
            "name": "Mustermann, Max",
            "surname": "Mustermann",
            "given_name": "Max",
            "indexed_name": "Mustermann, Max",
            "initials": "M",
            "name_variants": "[]",
            "subject_areas": "[]",
        }
    )
    right = author_from_row(
        {
            "author_id": "990000003",
            "name": "Mustermann, Max",
            "surname": "Mustermann",
            "given_name": "Max",
            "indexed_name": "Mustermann, Max",
            "initials": "M",
            "name_variants": "[]",
            "subject_areas": "[]",
        }
    )
    articles = pd.DataFrame(
        [
            {
                "eid": "SYN-PUB-001",
                "author_ids": "990000001;990010001",
                "author_names": '["Max Mustermann", "Taylor Example"]',
            },
            {
                "eid": "SYN-PUB-003",
                "author_ids": "990000003;990010002",
                "author_names": '["Max Mustermann", "Morgan Sample"]',
            },
        ]
    )

    decision = score_pair(left, right, context=build_scoring_context(articles))

    assert "shared_coauthors" not in component_labels(decision)


def test_grouped_article_rows_and_id_name_overlap_are_not_double_counted() -> None:
    left = make_author("1", "Thomas", "T")
    right = make_author("2", "Thomas", "T")
    grouped = pd.DataFrame(
        [
            {
                "eid": "A1",
                "author_ids": 1,
                "author_names": "Müller, Thomas;Smith, Alice;Jones, Bob",
            },
            {
                "eid": "A1",
                "author_ids": 3,
                "author_names": "Müller, Thomas;Smith, Alice;Jones, Bob",
            },
            {
                "eid": "B1",
                "author_ids": 2,
                "author_names": "Müller, Thomas;Smith, Alice;Miller, Carol",
            },
            {
                "eid": "B1",
                "author_ids": 4,
                "author_names": "Müller, Thomas;Smith, Alice;Miller, Carol",
            },
        ]
    )
    decision = score_pair(left, right, context=build_scoring_context(grouped))
    assert "shared_coauthors" in component_labels(decision)
    duplicated_names = grouped.assign(author_names="Müller, Thomas;Smith, Alice")
    decision = score_pair(left, right, context=build_scoring_context(duplicated_names))
    coauthors = next(item for item in decision.components if item.label == "shared_coauthors")
    assert coauthors.weight == 4.0


def test_missing_and_malformed_publication_inputs_do_not_create_evidence() -> None:
    left = make_author("1", "Thomas", "T")
    right = make_author("2", "Thomas", "T")
    missing = build_scoring_context(article_author_df=pd.DataFrame())
    malformed = build_scoring_context(article_author_df=pd.DataFrame({"author_ids": ["1", "2"]}))
    assert missing.publication_index is None
    assert malformed.publication_index is None
    no_evidence = score_pair(left, right, context=missing)
    assert not (
        {"self_citation", "bibliographic_coupling", "co_citation"} & component_labels(no_evidence)
    )
