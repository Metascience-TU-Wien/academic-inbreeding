# Copyright © 2026 TU Wien

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest

from acib.constants import EID
from acib.mobility.constants import (
    ARTICLE_AFFILIATION_ID,
    ARTICLE_COVER_DATE,
    AUTHOR_PROFILE_AMBIGUOUS,
    MOBILITY_INSTITUTION_KEY,
)
from acib.mobility.inbreeding import InbreedingDetection, detect_inbreeding_proxy


def classify(
    rows: Sequence[tuple[object, object, object]],
    threshold: float = 0.10,
    author_university: str | None = None,
    author_profile_ambiguous: bool = False,
) -> InbreedingDetection:
    """Run the alternative classifier on prepared author-publication rows.

    :param rows: EID, processed institution ID, and cover-date records.
    :param threshold: Strict institution-share cutoff.
    :return: Classification diagnostics.
    """
    frame = pd.DataFrame(rows, columns=[EID, MOBILITY_INSTITUTION_KEY, ARTICLE_COVER_DATE])
    frame[ARTICLE_AFFILIATION_ID] = frame[MOBILITY_INSTITUTION_KEY]
    return detect_inbreeding_proxy(
        author_match=pd.DataFrame(
            {
                **({"university_name": [author_university]} if author_university else {}),
                AUTHOR_PROFILE_AMBIGUOUS: [author_profile_ambiguous],
            }
        ),
        prepared_group=frame,
        first_set=set(),
        shared_set=set(),
        enable_university_affiliation_inbreeding_detection=False,
        first_affiliation_publication_count=3,
        early_affiliation_method="first_n_publications",
        first_affiliation_year_count=2,
        min_publication_history_years=None,
        inbreeding_detection_method="institution_publication_share",
        institution_publication_share_threshold=threshold,
        min_qualifying_institutions=2,
    )


def test_publication_share_counts_dual_affiliations_for_both_institutions() -> None:
    rows = [
        *((f"a-{index}", 1, pd.NaT) for index in range(12)),
        *((f"b-{index}", 2, pd.NaT) for index in range(4)),
        *((f"c-{index}", 3, pd.NaT) for index in range(2)),
        ("d", 1, pd.NaT),
        ("d", 2, pd.NaT),
        ("e", 1, pd.NaT),
        ("e", 2, pd.NaT),
    ]

    result = classify(rows)

    assert result.is_inbreeding_proxy is False
    assert result.first_affiliation_publication_count_observed == 20
    assert result.estimated_first_affiliation_counts == {1: 14, 2: 6, 3: 2}


def test_publication_share_uses_strict_greater_than_boundary() -> None:
    rows = [(f"eid-{index}", index + 1, pd.NaT) for index in range(10)]

    result = classify(rows)

    assert result.is_inbreeding_proxy is True


def test_publication_share_excludes_missing_eid_and_more_than_two_institutions() -> None:
    rows = [
        ("eligible-1", 1, pd.NaT),
        ("eligible-2", 2, pd.NaT),
        ("eligible-3", 1, pd.NaT),
        ("eligible-4", 2, pd.NaT),
        ("too-many", 1, pd.NaT),
        ("too-many", 2, pd.NaT),
        ("too-many", 3, pd.NaT),
        (None, 4, pd.NaT),
    ]

    result = classify(rows)

    assert result.is_inbreeding_proxy is False
    assert result.first_affiliation_publication_count_observed == 4
    assert result.estimated_first_affiliation_counts == {1: 2, 2: 2}


def test_publication_share_deduplicates_processed_institution_ids_per_eid() -> None:
    rows = [
        ("shared", 10, pd.NaT),
        ("shared", 10, pd.NaT),
        ("shared", 20, pd.NaT),
        ("other", 20, pd.NaT),
    ]

    result = classify(rows, threshold=0.49)

    assert result.is_inbreeding_proxy is False
    assert result.estimated_first_affiliation_counts == {10: 1, 20: 2}


def test_publication_share_classifies_no_eligible_publications_as_inbred() -> None:
    result = classify([("three", 1, pd.NaT), ("three", 2, pd.NaT), ("three", 3, pd.NaT)])

    assert result.is_inbreeding_proxy is True
    assert result.first_affiliation_publication_count_observed == 0


def test_publication_share_leaves_ambiguous_profiles_unclassified() -> None:
    rows = [(f"home-{index}", 1, pd.NaT) for index in range(20)] + [
        (f"away-{index}", 2, pd.NaT) for index in range(20)
    ]

    result = classify(rows, author_profile_ambiguous=True)

    assert result.is_inbreeding_proxy is None
    assert result.status == "manual_review_overlapping_selected_author_profile"
    assert result.manual_review_required is True


def test_alternative_method_preserves_home_university_for_mobility_calculation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "acib.mobility.inbreeding.SCOPUS_ID_MAPPING",
        {"Synthetic University": [12345]},
    )
    result = classify(
        [("publication", 12345, pd.Timestamp("2020-01-01"))],
        author_university="Synthetic University",
    )

    assert result.university_affiliation_ids == [12345]


@pytest.mark.parametrize(
    ("threshold", "minimum", "message"),
    [
        (0.0, 2, "threshold"),
        (1.0, 2, "threshold"),
        (0.1, 0, "institutions"),
    ],
)
def test_mobility_config_rejects_invalid_share_options(
    tmp_path: Path, threshold: float, minimum: int, message: str
) -> None:
    from acib.mobility.config import MobilityConfig, MobilityOutputs

    with pytest.raises(ValueError, match=message):
        MobilityConfig(
            authors=tmp_path / "authors.csv",
            researcher_metadata=tmp_path / "researchers.csv",
            article_author=tmp_path / "articles.csv",
            affiliations=tmp_path / "affiliations.gpkg",
            outputs=MobilityOutputs(tmp_path / "outputs"),
            institution_publication_share_threshold=threshold,
            min_qualifying_institutions=minimum,
        )
