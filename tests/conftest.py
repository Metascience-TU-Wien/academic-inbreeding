# Copyright © 2026 TU Wien

"""Shared fixtures for tests that consume pipeline artifacts."""

import pytest

from acib.mobility.constants import (
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_AUTHOR_AWAY_YEARS_ABROAD,
    N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
    N_AWAY_YEARS_ABROAD_PERIOD,
    N_AWAY_YEARS_DOMESTIC_PERIOD,
)
from acib.regression.constants import COAUTHORS_50_REACHABLE, N_COAUTHORS_50


@pytest.fixture
def synthetic_regression_metadata() -> dict[str, int]:
    """Supply coauthor and mobility values for synthetic regression artifacts.

    :return: Valid scalar values to broadcast across the fixture's researchers.
    """
    return {
        N_COAUTHORS_50: 2,
        COAUTHORS_50_REACHABLE: 1,
        MEDIAN_COAUTHORS_PER_PUBLICATION: 3,
        N_AWAY_YEARS_DOMESTIC_PERIOD: 2,
        N_AWAY_YEARS_ABROAD_PERIOD: 4,
        N_AUTHOR_AWAY_YEARS_DOMESTIC: 1,
        N_AUTHOR_AWAY_YEARS_ABROAD: 2,
        N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD: 2,
        N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD: 3,
    }
