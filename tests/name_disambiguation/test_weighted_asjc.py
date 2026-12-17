# Copyright © 2026 TU Wien

import pandas as pd
import pytest

from acib.name_disambiguation.constants import SUBJECT_AREA_OVERLAP_LABEL
from acib.name_disambiguation.models import AuthorRecord, PairwiseDecision
from acib.name_disambiguation.parsing import author_from_row
from acib.name_disambiguation.scoring.context import build_scoring_context
from acib.name_disambiguation.scoring.pairs import score_pair

_LEFT = "990000001"
_RIGHT = "990000002"


def _profile(author_id: str, *, orcid: str = "") -> AuthorRecord:
    """Build a fictional profile sharing its name, affiliation, and profile codes."""
    return author_from_row(
        {
            "author_id": author_id,
            "name": "Zorvain, Elyra",
            "surname": "Zorvain",
            "given_name": "Elyra",
            "affiliation_id_current": "990000003",
            "subject_areas": '[{"code": 3312}]',
            "orcid": orcid,
        }
    )


def _publication(eid: str, author_id: str, *codes: int) -> dict[str, object]:
    return {
        "eid": eid,
        "author_ids": author_id,
        "subject_areas": [{"code": code} for code in codes],
    }


def _pair(
    articles: pd.DataFrame,
    *,
    minimum: int = 15,
    threshold: float = 8.0,
    orcids: tuple[str, str] = ("", ""),
) -> PairwiseDecision:
    left = _profile(_LEFT, orcid=orcids[0])
    right = _profile(_RIGHT, orcid=orcids[1])
    context = build_scoring_context(
        [left, right],
        article_author_df=articles,
        name_frequency_df=pd.DataFrame({"given_name": ["Elyra"] * 10}),
        weighted_asjc_min_publications=minimum,
        weighted_asjc_merge_threshold=threshold,
    )
    return score_pair(left, right, context=context)


def _asjc_weights(decision: PairwiseDecision) -> list[float]:
    return [c.weight for c in decision.components if c.label == SUBJECT_AREA_OVERLAP_LABEL]


def _portfolios(right_count: int) -> pd.DataFrame:
    rows = [
        _publication(f"fictional-left-{i}", _LEFT, *(1202, 3300) if i < 5 else ())
        for i in range(15)
    ]
    rows.extend(
        _publication(f"fictional-right-{i}", _RIGHT, *(1202,) if i < 3 else ())
        for i in range(right_count)
    )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("right_count", "minimum", "weighted", "expected"),
    [(14, 15, False, 3.0), (15, 15, True, 0.6), (16, 15, True, 0.5625), (15, 16, False, 3.0)],
)
def test_weighted_specific_overlap_has_an_inclusive_publication_minimum(
    right_count: int, minimum: int, weighted: bool, expected: float
) -> None:
    """Only weight eligible pairs, using all distinct publications in the denominator."""
    result = _pair(_portfolios(right_count), minimum=minimum)

    assert _asjc_weights(result) == pytest.approx([expected])
    assert ("weighted specific" in str(result.components)) is weighted


def test_specific_fractional_counting_unions_duplicate_eids_per_author() -> None:
    """Count each author's EID once without sharing codes across duplicate rows."""
    rows = [
        _publication("fictional-overlap", _LEFT, 1202, 1202),
        _publication("fictional-overlap", _LEFT, 3320),
        _publication("fictional-overlap", _RIGHT, 1202, 3300, 9999),
        _publication("fictional-other", _RIGHT, 1202),
        _publication("fictional-third", _LEFT, 1200),
        _publication("", _LEFT, 1202),
    ]
    result = _pair(pd.DataFrame(rows), minimum=2)

    # Left 1202 share = (1/2) / 2; the right author's share is 1.
    assert _asjc_weights(result) == pytest.approx([0.75])
    assert _asjc_weights(_pair(pd.DataFrame(rows[::-1]), minimum=2)) == pytest.approx([0.75])


def test_eligible_pair_has_no_parent_or_profile_fallback() -> None:
    """Do not award ASJC evidence for profiles or common top-level categories."""
    rows = [
        _publication(f"fictional-{author}-{i}", author, 3300, specific)
        for author, specific in [(_LEFT, 3312), (_RIGHT, 3320)]
        for i in range(15)
    ]
    articles = pd.DataFrame(rows)
    result = _pair(articles)

    assert _asjc_weights(result) == []
    assert _asjc_weights(_pair(articles, minimum=16)) == [3.0]


def test_eligible_pair_uses_the_configured_merge_threshold_only() -> None:
    """Keep non-ASJC evidence fixed and enforce the inclusive weighted threshold."""
    articles = _portfolios(15)
    baseline = _pair(articles, minimum=16)
    result = _pair(articles)
    assert [c for c in result.components if c.label != SUBJECT_AREA_OVERLAP_LABEL] == [
        c for c in baseline.components if c.label != SUBJECT_AREA_OVERLAP_LABEL
    ]
    assert baseline.label == "same_author"
    assert result.raw_score < 8.0
    assert result.label == "possible_same_author"

    assert _pair(articles, threshold=result.raw_score).label == "same_author"
    assert _pair(articles, threshold=result.raw_score + 0.001).label == "possible_same_author"


def test_weighted_asjc_does_not_override_orcid_conflict() -> None:
    """Keep severe identity conflicts distinct even for fully overlapping profiles."""
    articles = pd.DataFrame(
        [
            _publication(f"fictional-{author}-{i}", author, 1202)
            for author in (_LEFT, _RIGHT)
            for i in range(15)
        ]
    )
    result = _pair(articles, orcids=("0000-0000-0000-9900", "0000-0000-0000-9901"))

    assert _asjc_weights(result) == [3.0]
    assert result.label == "distinct"
