# Copyright © 2026 TU Wien

"""Check the restricted performance outcomes against hand-calculated values."""

import numpy as np
import pandas as pd
import pytest

from acib.regression.authorship.outcomes import build_authorship_regression_inputs


@pytest.mark.parametrize("persisted", [False, True])
def test_authorship_outcomes_count_papers_separately_from_impact(persisted: bool) -> None:
    """Keep the original top-10 eligibility gate and distinguish zeros from missing data."""
    baseline = pd.DataFrame(
        {
            "sc_id": [3, 2, 1],
            "academic_age": [20, 15, 10],
            "first_year": [2000, 2005, 2010],
            "med_share": [0.2, 0.1, 0.7],
            "n_public": [8, 10, 5],
        },
        index=[9, 8, 7],
    )
    papers = pd.DataFrame(
        [
            (1, "a", ["first", "middle", "last"], 70, 0.8, 0.4, 0.2),
            (1, "b", ["single"], 30, 0.2, 0.0, 0.0),
            (1, "c", ["middle"], 99, 1.0, 1.0, 1.0),
            (1, "d", ["last"], 99, np.nan, 1.0, 1.0),
            (2, "c", ["middle"], 99, 1.0, 1.0, 1.0),
            (2, "e", [], 90, 1.0, 1.0, 1.0),
            (3, "f", ["first"], np.nan, np.nan, np.nan, np.nan),
            (4, "g", ["single"], 99, 1.0, 1.0, 1.0),
        ],
        columns=[
            "sc_id",
            "eid",
            "authorship_positions",
            "hazen_perc_med",
            "pp_top_10",
            "pp_top_5",
            "pp_top_1",
        ],
    ).assign(
        ptop10_frac=lambda frame: frame["pp_top_10"],
        ptop5_frac=lambda frame: frame["pp_top_5"],
        ptop1_frac=lambda frame: frame["pp_top_1"],
    )
    if persisted:
        from json import dumps

        papers["authorship_positions"] = papers["authorship_positions"].map(dumps)

    before = baseline.copy()
    result, qualifying = build_authorship_regression_inputs(baseline, papers)

    assert qualifying["eid"].tolist() == ["a", "b", "d", "f"]
    pd.testing.assert_frame_equal(baseline, before, check_exact=True)
    pd.testing.assert_frame_equal(
        result[["sc_id", "academic_age", "first_year", "med_share"]],
        baseline.drop(columns="n_public"),
        check_exact=True,
    )
    assert result["n_public"].tolist() == [1, 0, 3]
    outcomes = [
        "hazen_perc_med",
        "pp_top_10",
        "pp_top_5",
        "pp_top_1",
        "P_top10",
        "P_top5",
        "P_top1",
    ]
    np.testing.assert_allclose(
        result[outcomes],
        [[np.nan] * 7, [np.nan] * 4 + [0.0] * 3, [50.0, 0.5, 0.2, 0.1, 1.0, 0.4, 0.2]],
    )


def test_no_qualifying_papers_in_the_entire_cohort() -> None:
    """Keep zero count outcomes even when there are no eligible papers to aggregate."""
    papers = pd.DataFrame(
        {"sc_id": [1], "eid": ["paper"], "authorship_positions": [["middle"]], "pp_top_10": [0.5]}
    )
    result, qualifying = build_authorship_regression_inputs(pd.DataFrame({"sc_id": [1]}), papers)

    assert qualifying.empty
    assert result[["n_public", "P_top10", "P_top5", "P_top1"]].eq(0).all().all()
    assert result[["hazen_perc_med", "pp_top_10", "pp_top_5", "pp_top_1"]].isna().all().all()


def test_duplicate_qualifying_pairs_are_invalid() -> None:
    """Reject duplicate artifact rows rather than double-counting a paper."""
    papers = pd.DataFrame(
        {"sc_id": [1, 1], "eid": ["paper", "paper"], "authorship_positions": [["first"], ["last"]]}
    )
    with pytest.raises(ValueError, match="unique pair keys"):
        build_authorship_regression_inputs(pd.DataFrame({"sc_id": [1]}), papers)
