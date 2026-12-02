# Copyright © 2026 TU Wien

"""Check deterministic clustering with observed publication years."""

from itertools import permutations

import pandas as pd
import pytest

from acib.name_disambiguation.clustering import cluster_authors
from acib.name_disambiguation.parsing import author_records_from_frame
from acib.name_disambiguation.scoring_context import build_publication_evidence_index

_GAP = "publication_range_gap_conflict"


def _profiles(*ids: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "author_id": list(ids),
            "name": "Farnvick, Tavian",
            "surname": "Farnvick",
            "given_name": "Tavian",
        }
    )


def _pair(
    left: str,
    right: str,
    score: float,
    *components: str,
    label: str = "same_author",
) -> dict[str, object]:
    return {
        "left_author_id": left,
        "right_author_id": right,
        "raw_score": score,
        "label": label,
        "components": [{"label": component} for component in components],
    }


def _partition(frame: pd.DataFrame) -> set[frozenset[str]]:
    return {frozenset(group["author_id"].astype(str)) for _, group in frame.groupby("cluster_id")}


@pytest.mark.parametrize(
    ("left", "right", "merges"),
    [
        ({1980, 2020}, {2021}, True),
        ({1980, 2020}, {2000}, True),
        ({1980, 2020}, {1990}, True),
        ({1980}, {2005}, True),
        ({1980}, {2006}, False),
        ({1980}, {2020}, False),
        ({1980, 2020}, {2050}, False),
        ({1980, 2020}, {2000, 2050}, True),
        ({1980, 2020}, {2000, 2050, 2080}, True),
    ],
)
@pytest.mark.parametrize("as_records", [False, True])
def test_cluster_merge_rejects_only_new_long_observed_gaps(
    left: set[int], right: set[int], merges: bool, as_records: bool
) -> None:
    """Keep internal gaps neutral unless a merge introduces an unsupported gap."""
    frame = _profiles("11", "22")
    authors = author_records_from_frame(frame) if as_records else frame
    result = cluster_authors(
        authors,
        pd.DataFrame([_pair("11", "22", 10)]),
        publication_years={"11": left, "22": right},
    )
    expected = {frozenset({"11", "22"})} if merges else {frozenset({"11"}), frozenset({"22"})}
    assert _partition(result) == expected


def test_cluster_retries_a_temporal_rejection_after_growth() -> None:
    """Retry a higher-ranked edge when a later merge closes its gap."""
    profiles = _profiles("11", "22", "33")
    edges = [_pair("11", "33", 18, _GAP), _pair("11", "22", 9)]
    years = {"11": {1980}, "22": {2000}, "33": {2020}}
    for order in permutations(edges):
        assert _partition(
            cluster_authors(profiles, pd.DataFrame(order), publication_years=years)
        ) == {frozenset({"11", "22", "33"})}


def test_newly_eligible_edge_keeps_precedence_over_a_weaker_edge() -> None:
    """Reconsider an edge immediately when a newly absorbed profile fills its gap."""
    profiles = _profiles("11", "22", "33", "44")
    edges = [
        _pair("11", "33", 18, _GAP),
        _pair("11", "22", 10),
        _pair("22", "44", 8),
        _pair("33", "44", -100, "orcid_conflict", label="distinct"),
    ]
    years = {"11": {1980}, "22": {2000}, "33": {2020}, "44": {2005}}
    for order in permutations(edges):
        assert _partition(
            cluster_authors(profiles, pd.DataFrame(order), publication_years=years)
        ) == {frozenset({"11", "22", "33"}), frozenset({"44"})}


@pytest.mark.parametrize(
    "blocker", ["orcid_conflict", "given_gender_conflict", "publication_range_span_conflict"]
)
@pytest.mark.parametrize("first_score", [8, 9])
def test_permanent_conflict_survives_a_time_bridge(blocker: str, first_score: int) -> None:
    """Keep hard exclusions and break equal-score edges by canonical IDs."""
    profiles = _profiles("11", "22", "33")
    edges = [
        _pair("22", "11", first_score),
        _pair("33", "22", 9),
        _pair("11", "33", -100, _GAP, blocker, label="distinct"),
    ]
    expected_ids = {"22", "33"} if first_score == 8 else {"11", "22"}
    for order in permutations(edges):
        result = cluster_authors(
            profiles,
            pd.DataFrame(order),
            publication_years={"11": {1980}, "22": {2000}, "33": {2020}},
        )
        assert frozenset(expected_ids) in _partition(result)
        assert frozenset({"11", "22", "33"}) not in _partition(result)


@pytest.mark.parametrize("anchor", [(), ("orcid_match",)])
@pytest.mark.parametrize("dated", [False, True])
def test_gap_fallback_retains_old_anchor_policy_only_when_dates_are_missing(
    anchor: tuple[str, ...], dated: bool
) -> None:
    """Never infer a gap-filling year or let a direct anchor bypass dated checks."""
    years = {"11": {1980}, **({"22": {2020}} if dated else {})}
    result = cluster_authors(
        _profiles("11", "22"),
        pd.DataFrame([_pair("11", "22", 100, _GAP, *anchor)]),
        publication_years=years,
    )
    assert (result["cluster_id"].nunique() == 1) is (not dated and bool(anchor))


def test_gap_diagnostic_does_not_block_indirect_identity_with_dated_coverage() -> None:
    """Permit indirect co-clustering without reclassifying the distant pair."""
    edges = [
        _pair("11", "22", 8),
        _pair("22", "33", 12),
        _pair("11", "33", 1, _GAP, label="distinct"),
    ]
    result = cluster_authors(
        _profiles("11", "22", "33"),
        pd.DataFrame(edges),
        publication_years={"11": {1980}, "22": {2000}, "33": {2020}},
    )
    assert _partition(result) == {frozenset({"11", "22", "33"})}


def test_dated_coverage_does_not_create_identity_edges() -> None:
    """Keep distinct or possible-only pairs apart even with overlapping years."""
    result = cluster_authors(
        _profiles("11", "22", "33"),
        pd.DataFrame(
            [
                _pair("11", "22", 4, label="possible_same_author"),
                _pair("22", "33", 2, label="distinct"),
            ]
        ),
        publication_years={author: {2000} for author in ("11", "22", "33")},
    )
    assert _partition(result) == {frozenset({author}) for author in ("11", "22", "33")}


def test_publication_years_preserve_only_observed_dates_and_existing_alias_mapping() -> None:
    """Keep valid dates on the source authorship rows, without filling intervening years."""
    articles = pd.DataFrame(
        {
            "eid": ["work-1", "work-2", "work-2", "work-3", "work-4"],
            "author_ids": ["99", "11", "22", "22", "22"],
            "cover_date": ["1980-04-03", "2020-05-01", None, "malformed", None],
        }
    )
    result = build_publication_evidence_index(
        articles, candidate_author_ids={"11", "22"}, author_aliases={"99": "11"}
    )
    assert result is not None
    assert result.author_publication_years == {"11": frozenset({1980, 2020})}
