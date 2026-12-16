# Copyright © 2026 TU Wien

"""Check original current-affiliation evidence and hierarchy boundaries."""

import pickle

import pandas as pd
import pytest

from acib.name_disambiguation.affiliations.current import (
    CurrentAffiliations,
    index_current_affiliations,
)
from acib.name_disambiguation.constants import SHORTENED_PRIMARY_SURNAME_LABEL
from acib.name_disambiguation.parsing import author_from_row
from acib.name_disambiguation.scoring.context import build_scoring_context
from acib.name_disambiguation.scoring.pairs import score_pair
from acib.name_disambiguation.scoring_config import PairScoringWeights


def test_current_affiliation_index_follows_only_explicit_unbroken_parent_links() -> None:
    """Keep direct links, honor source precedence, and reject cycles and unknown targets."""
    profiles = pd.DataFrame(
        [
            ("11", "901.0", "YES"),
            ("11", "901", "true"),
            ("11", "951", "false"),
            ("11", None, "true"),
            ("11", "-9999", "true"),
            ("12", "915", "1"),
            ("13", "925", "y"),
            ("14", "935", "True"),
            ("15", "950", "True"),
            ("16", "951", None),
        ],
        columns=["author_id", "affiliation_id", "current_affiliation"],
        dtype="string",
    )
    layer = pd.DataFrame(
        {
            "affiliation_id": [901, 902, 915, 925, 926, 935, 941, 950, 951],
            "affiliation_id_parent": [951, 950, 999, 926, 925, 941, None, 950, None],
            "affiliation_id_parent_chatgpt": [902, None, None, None, None, None, None, None, None],
        }
    )

    evidence = index_current_affiliations(profiles, layer)

    assert evidence == {
        "11": CurrentAffiliations(frozenset({"901"}), frozenset({"950"})),
        "12": CurrentAffiliations(frozenset({"915"}), frozenset()),
        "13": CurrentAffiliations(frozenset({"925"}), frozenset()),
        "14": CurrentAffiliations(frozenset({"935"}), frozenset({"941"})),
        "15": CurrentAffiliations(frozenset({"950"}), frozenset({"950"})),
    }


def test_current_affiliation_index_distinguishes_unavailable_and_empty_evidence() -> None:
    """A missing source column allows legacy input; noncurrent rows do not."""
    profiles = pd.DataFrame({"author_id": ["11"], "affiliation_id": [901]})

    assert index_current_affiliations(profiles, None) is None
    assert index_current_affiliations(profiles.assign(current_affiliation=False), None) == {}
    assert index_current_affiliations(profiles.assign(current_affiliation=True), None) == {
        "11": CurrentAffiliations(frozenset({"901"}), frozenset())
    }


def test_scoring_context_preserves_current_affiliations_when_serialized() -> None:
    """Keep the original current links when serializing the context for workers."""
    profiles = pd.DataFrame(
        {"author_id": ["101"], "affiliation_id": [921], "current_affiliation": [True]}
    )
    index = index_current_affiliations(profiles, None)
    assert index == {"101": CurrentAffiliations(frozenset({"921"}), frozenset())}

    context = build_scoring_context(current_affiliations=index)
    restored = pickle.loads(pickle.dumps(context))

    assert restored.current_affiliations == index


@pytest.mark.parametrize("right_direct", ["901", "902"])
def test_leading_von_penalty_is_independent_of_direct_or_parent_match(right_direct: str) -> None:
    """Keep the affiliation bonus separate from the surname comparison."""
    left = author_from_row(
        {
            "author_id": "11",
            "surname": "Nelvark",
            "given_name": "Tavian",
            "affiliation_ids_current": "[950]",
            "subject_areas": [{"code": 1107}],
        }
    )
    right = author_from_row(
        {
            "author_id": "22",
            "surname": "von Nelvark",
            "given_name": "T.",
            "affiliation_ids_current": "[950]",
            "subject_areas": [{"code": 1107}],
        }
    )
    context = build_scoring_context(
        scoring_weights=PairScoringWeights(current_affiliation_id_match=3.0),
        current_affiliations={
            "11": CurrentAffiliations(frozenset({"901"}), frozenset({"950"})),
            "22": CurrentAffiliations(frozenset({right_direct}), frozenset({"950"})),
        },
    )

    components = score_pair(left, right, context=context).components

    assert [c.weight for c in components if c.label == "current_affiliation_id_match"] == [3.0]
    assert [c.weight for c in components if c.label == SHORTENED_PRIMARY_SURNAME_LABEL] == [0.0]
