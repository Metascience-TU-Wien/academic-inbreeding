# Copyright © 2026 TU Wien

"""Verify that mobility shares use the matching inclusive publication span."""

import numpy as np
import pandas as pd
import pytest

from acib.regression.data import model_frame

_FORMULA = (
    "outcome ~ publication_history_years + domestic_mobility_share + international_mobility_share"
)


def test_mobility_shares_use_the_inclusive_mobility_span() -> None:
    """Keep 100% values and independent shares, even when their sum exceeds one."""
    data = pd.DataFrame(
        {
            "outcome": [1.0, 2.0, 3.0, 4.0],
            "academic_age": [0, 1, 0, 1],
            "publication_history_years": [6.0, 1.0, 0.0, np.nan],
            "n_author_away_years_domestic": [2, 1, 0, 1],
            "n_author_away_years_abroad": [0, 2, 1, 1],
        },
        index=[9, 8, 2, 5],
    )
    original = data.copy(deep=True)
    frame = model_frame(data, formula=_FORMULA, drop_missing=False)
    assert frame.index.equals(original.index)
    np.testing.assert_allclose(frame["domestic_mobility_share"], [2 / 7, 0.5, 0, np.nan])
    np.testing.assert_allclose(frame["international_mobility_share"], [0, 1, 1, np.nan])
    assert frame.loc[8, ["domestic_mobility_share", "international_mobility_share"]].sum() == 1.5
    kept = model_frame(data, formula=_FORMULA, drop_missing=True)
    assert kept.index.tolist() == [9, 8, 2]
    pd.testing.assert_frame_equal(data, original)
    legacy = model_frame(
        data, formula="outcome ~ domestic_mobility_per_inclusive_year", drop_missing=False
    )
    assert legacy.loc[9, "domestic_mobility_per_inclusive_year"] == 2.0


@pytest.mark.parametrize(
    ("span", "years", "message"),
    [(0, 2, "exceeds"), (-1, 0, "nonnegative"), (3, -1, "nonnegative")],
)
def test_mobility_shares_reject_invalid_values(span: int, years: int, message: str) -> None:
    """Reject invalid spans and counts rather than cap an impossible share."""
    data = pd.DataFrame(
        {
            "outcome": [1.0],
            "publication_history_years": [span],
            "n_author_away_years_domestic": [years],
        }
    )
    with pytest.raises(ValueError, match=message):
        model_frame(data, formula="outcome ~ domestic_mobility_share", drop_missing=True)


def test_mobility_shares_require_the_mobility_span() -> None:
    """Do not silently substitute the Research-only academic age."""
    data = pd.DataFrame({"outcome": [1.0], "academic_age": [6], "n_author_away_years_abroad": [2]})
    with pytest.raises(KeyError, match="publication_history_years"):
        model_frame(data, formula="outcome ~ international_mobility_share", drop_missing=True)
