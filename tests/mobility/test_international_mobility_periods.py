# Copyright © 2026 TU Wien

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from acib.mobility.analysis.spells import detect_publication_mobility_spell
from acib.mobility.constants import (
    N_AUTHOR_AWAY_YEARS_ABROAD,
    N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
    N_AWAY_YEARS_ABROAD,
    N_AWAY_YEARS_ABROAD_PERIOD,
    N_AWAY_YEARS_DOMESTIC,
    N_AWAY_YEARS_DOMESTIC_PERIOD,
)
from acib.mobility.preparation import (
    build_affiliation_metadata,
    prepare_author_publications,
)

_HOME_INSTITUTION = 10


def publication_rows(
    publications: list[tuple[str, int | None, list[int], str | None]],
) -> pd.DataFrame:
    """Build publication-affiliation evidence for a single researcher.

    :param publications: EID, year, institution IDs, and country evidence tuples.
    :return: Mobility rows with one row per publication affiliation.
    """
    rows: list[dict[str, Any]] = []
    for eid, year, institution_ids, country in publications:
        for affiliation_index, institution_id in enumerate(institution_ids):
            rows.append(
                {
                    "eid": eid,
                    "inst_key": institution_id,
                    "cover_date": f"{year}-06-15" if year is not None else None,
                    "affiliation_country": country,
                    "author_afids": affiliation_index + 1,
                }
            )
    return pd.DataFrame(
        rows,
        columns=("eid", "inst_key", "cover_date", "affiliation_country", "author_afids"),
    )


def author_affiliation_rows(
    publications: list[tuple[str, int | None, list[int], str | None, str | None]],
) -> pd.DataFrame:
    """Build publication and focal-author affiliation country evidence.

    :param publications: EID, year, author institution IDs, publication countries,
        and focal-author affiliation countries.
    :return: Mobility rows with publication and author country fields kept distinct.
    """
    rows: list[dict[str, Any]] = []
    for eid, year, institution_ids, publication_country, author_country in publications:
        for affiliation_index, institution_id in enumerate(institution_ids):
            rows.append(
                {
                    "eid": eid,
                    "inst_key": institution_id,
                    "cover_date": f"{year}-06-15" if year is not None else None,
                    "affiliation_country": publication_country,
                    "country": author_country,
                    "author_afids": affiliation_index + 1,
                }
            )
    return pd.DataFrame(
        rows,
        columns=(
            "eid",
            "inst_key",
            "cover_date",
            "affiliation_country",
            "country",
            "author_afids",
        ),
    )


def mobility_values(
    publications: list[tuple[str, int | None, list[int], str | None]],
) -> tuple[int, int]:
    """Return both existing and period-based international mobility values.

    :param publications: EID, year, institution IDs, and country evidence tuples.
    :return: Existing observed-year count and inferred-period year count.
    """
    result = mobility_result(publications)
    observed = int(result[N_AWAY_YEARS_ABROAD])
    period = int(result[N_AWAY_YEARS_ABROAD_PERIOD])
    return observed, period


def mobility_result(
    publications: list[tuple[str, int | None, list[int], str | None]],
) -> dict[str, Any]:
    """Calculate mobility measures and check both period invariants.

    :param publications: EID, year, institution IDs, and country evidence tuples.
    :return: Mobility measures for one researcher.
    """
    result = detect_publication_mobility_spell(
        publication_rows(publications),
        home_inst_set={_HOME_INSTITUTION},
    )
    assert result[N_AWAY_YEARS_ABROAD_PERIOD] >= result[N_AWAY_YEARS_ABROAD]
    assert result[N_AWAY_YEARS_DOMESTIC_PERIOD] >= result[N_AWAY_YEARS_DOMESTIC]
    return result


def domestic_mobility_values(
    publications: list[tuple[str, int | None, list[int], str | None]],
) -> tuple[int, int]:
    """Return existing and period-based domestic mobility values.

    :param publications: EID, year, institution IDs, and country evidence tuples.
    :return: Existing domestic observed-year count and inferred-period count.
    """
    result = mobility_result(publications)
    return (
        int(result[N_AWAY_YEARS_DOMESTIC]),
        int(result[N_AWAY_YEARS_DOMESTIC_PERIOD]),
    )


def test_period_measure_fills_publication_free_years_between_away_observations() -> None:
    observed, period = mobility_values(
        [
            ("away-2013", 2013, [20], "Netherlands"),
            ("away-2016", 2016, [20], "Netherlands"),
            ("away-2018", 2018, [20], "Netherlands"),
        ]
    )

    assert observed == 3
    assert period == 6


def test_home_publication_year_interrupts_international_periods() -> None:
    observed, period = mobility_values(
        [
            ("away-2018", 2018, [20], "Netherlands"),
            ("home-2019", 2019, [_HOME_INSTITUTION], "Austria"),
            ("away-2020", 2020, [20], "Netherlands"),
            ("away-2024", 2024, [20], "Netherlands"),
            ("away-2025", 2025, [20], "Netherlands"),
            ("home-2026", 2026, [_HOME_INSTITUTION], "Austria"),
        ]
    )

    assert observed == 4
    assert period == 7


def test_domestic_only_away_year_interrupts_international_period() -> None:
    observed, period = mobility_values(
        [
            ("away-2018", 2018, [20], "Netherlands"),
            ("domestic-away-2019", 2019, [20], "Austria"),
            ("away-2020", 2020, [20], "Netherlands"),
        ]
    )

    assert observed == 2
    assert period == 2


def test_single_observed_international_year_is_not_extrapolated() -> None:
    observed, period = mobility_values(
        [
            ("home-2018", 2018, [_HOME_INSTITUTION], "Austria"),
            ("away-2020", 2020, [20], "Netherlands"),
            ("home-2025", 2025, [_HOME_INSTITUTION], "Austria"),
        ]
    )

    assert observed == 1
    assert period == 1


def test_home_and_away_publications_in_same_year_block_interpolation() -> None:
    observed, period = mobility_values(
        [
            ("home-2018", 2018, [_HOME_INSTITUTION], "Austria"),
            ("away-2018", 2018, [20], "Netherlands"),
            ("away-2020", 2020, [20], "Netherlands"),
        ]
    )

    assert observed == 2
    assert period == 2


def test_single_home_foreign_coaffiliated_publication_is_not_away() -> None:
    observed, period = mobility_values(
        [("home-and-foreign", 2018, [_HOME_INSTITUTION, 20], "Austria;Netherlands")]
    )

    assert observed == 0
    assert period == 0


def test_duplicate_and_multiple_publications_in_year_count_once() -> None:
    observed, period = mobility_values(
        [
            ("away-2018-a", 2018, [20, 20], "Netherlands"),
            ("away-2018-b", 2018, [30], "Germany"),
            ("away-2020", 2020, [20], "Netherlands"),
        ]
    )

    assert observed == 2
    assert period == 3


@pytest.mark.parametrize(
    "publications",
    [
        [],
        [("unknown-affiliation", 2018, [], "Netherlands")],
        [("missing-country", 2018, [20], None)],
        [("missing-date", None, [20], "Netherlands")],
    ],
)
def test_missing_evidence_does_not_create_international_away_years(
    publications: list[tuple[str, int | None, list[int], str | None]],
) -> None:
    observed, period = mobility_values(publications)

    assert observed == 0
    assert period == 0


def test_period_years_are_bounded_by_observed_dataset_endpoints() -> None:
    observed, period = mobility_values(
        [
            ("away-2018", 2018, [20], "Netherlands"),
            ("away-2020", 2020, [20], "Netherlands"),
        ]
    )

    assert observed == 2
    assert period == 3


def test_domestic_period_fills_publication_free_years_between_observations() -> None:
    observed, period = domestic_mobility_values(
        [
            ("away-2013", 2013, [20], "Austria"),
            ("away-2016", 2016, [20], "Austria"),
            ("away-2018", 2018, [20], "Austria"),
        ]
    )

    assert observed == 3
    assert period == 6


def test_home_publication_year_interrupts_domestic_period() -> None:
    observed, period = domestic_mobility_values(
        [
            ("domestic-away-2018", 2018, [20], "Austria"),
            ("home-2019", 2019, [_HOME_INSTITUTION], "Austria"),
            ("domestic-away-2020", 2020, [20], "Austria"),
        ]
    )

    assert observed == 2
    assert period == 2


def test_international_away_year_interrupts_domestic_period() -> None:
    observed, period = domestic_mobility_values(
        [
            ("domestic-away-2018", 2018, [20], "Austria"),
            ("international-away-2019", 2019, [20], "Netherlands"),
            ("domestic-away-2020", 2020, [20], "Austria"),
        ]
    )

    assert observed == 2
    assert period == 2


def test_home_evidence_in_domestic_endpoint_year_blocks_interpolation() -> None:
    observed, period = domestic_mobility_values(
        [
            ("home-2018", 2018, [_HOME_INSTITUTION], "Austria"),
            ("domestic-away-2018", 2018, [20], "Austria"),
            ("domestic-away-2020", 2020, [20], "Austria"),
        ]
    )

    assert observed == 2
    assert period == 2


def test_single_domestic_away_year_is_not_extrapolated() -> None:
    observed, period = domestic_mobility_values(
        [
            ("home-2018", 2018, [_HOME_INSTITUTION], "Austria"),
            ("domestic-away-2020", 2020, [20], "Austria"),
            ("home-2025", 2025, [_HOME_INSTITUTION], "Austria"),
        ]
    )

    assert observed == 1
    assert period == 1


def test_author_specific_measures_use_focal_affiliation_country() -> None:
    frame = author_affiliation_rows(
        [
            ("author-abroad", 2018, [20], "Austria", "Germany"),
            ("author-domestic", 2019, [30], "Germany", "Austria"),
        ]
    )

    result = detect_publication_mobility_spell(frame, home_inst_set={_HOME_INSTITUTION})

    # Existing measures continue to reflect publication-level country evidence.
    assert result[N_AWAY_YEARS_ABROAD] == 1
    assert result[N_AWAY_YEARS_DOMESTIC] == 1
    # New measures instead classify the countries of the focal author's affiliations.
    assert result[N_AUTHOR_AWAY_YEARS_ABROAD] == 1
    assert result[N_AUTHOR_AWAY_YEARS_DOMESTIC] == 1
    assert result[N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD] == 1
    assert result[N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD] == 1


def test_author_abroad_period_interpolates_using_author_affiliation_countries() -> None:
    frame = author_affiliation_rows(
        [
            ("abroad-2013", 2013, [20], "Austria", "Germany"),
            ("abroad-2016", 2016, [30], "Austria", "Germany"),
        ]
    )

    result = detect_publication_mobility_spell(frame, home_inst_set={_HOME_INSTITUTION})

    assert result[N_AWAY_YEARS_ABROAD] == 0
    assert result[N_AWAY_YEARS_ABROAD_PERIOD] == 0
    assert result[N_AUTHOR_AWAY_YEARS_ABROAD] == 2
    assert result[N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD] == 4
    assert result[N_AUTHOR_AWAY_YEARS_DOMESTIC] == 0
    assert result[N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD] == 0


def test_missing_author_affiliation_country_is_not_misclassified_as_domestic() -> None:
    frame = author_affiliation_rows([("unknown-author-country", 2018, [20], "Germany", None)])

    result = detect_publication_mobility_spell(frame, home_inst_set={_HOME_INSTITUTION})

    assert result[N_AWAY_YEARS_ABROAD] == 1
    assert result[N_AUTHOR_AWAY_YEARS_ABROAD] == 0
    assert result[N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD] == 0
    assert result[N_AUTHOR_AWAY_YEARS_DOMESTIC] == 0
    assert result[N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD] == 0


def test_unresolved_affiliations_supply_no_country_evidence() -> None:
    """Keep valid evidence on mixed papers and leave country-less away papers unclassified."""
    affiliations = pd.DataFrame(
        {
            "affiliation_id": [10, 20, 30, 40, 50],
            "affiliation_id_parent": [None, None, None, None, 10],
            "city": ["Graz", "Graz", None, None, "Graz"],
            "country": ["Austria", "Australia", None, "Germany", "Germany"],
            "country_code": ["AT", "AU", "AUT", "DEU", None],
        }
    )
    original = affiliations.copy()
    article_rows = pd.DataFrame.from_records(
        [
            ("domestic", "2016-01-01", 20),
            ("domestic", "2016-01-01", 30),
            ("international", "2017-01-01", 20),
            ("international", "2017-01-01", 30),
            ("international", "2017-01-01", 40),
            ("conflicting-country", "2018-01-01", 20),
            ("missing-record", "2019-01-01", 60),
            ("home-plus-foreign", "2020-01-01", 50),
            ("home-plus-foreign", "2020-01-01", 40),
        ],
        columns=["eid", "cover_date", "author_afids"],
    )
    metadata = build_affiliation_metadata(affiliations)
    prepared = prepare_author_publications(article_rows, metadata)
    pd.testing.assert_frame_equal(affiliations, original)
    result = detect_publication_mobility_spell(prepared, home_inst_set={_HOME_INSTITUTION})

    assert result[N_AUTHOR_AWAY_YEARS_ABROAD] == 1
    assert result[N_AUTHOR_AWAY_YEARS_DOMESTIC] == 1
    assert result[N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD] == 1
    assert result[N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD] == 1
