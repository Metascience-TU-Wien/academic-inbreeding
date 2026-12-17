# Copyright © 2026 TU Wien

"""Characterize how field shares handle repeated and unclassified publications."""

import pandas as pd

from acib.regression.fields import professor_field_shares


def test_field_shares_keep_first_publication_row_and_exclude_unclassified_weight() -> None:
    """Keep the original classification and its denominator when duplicate rows disagree."""
    data = pd.DataFrame(
        {
            "sc_id": [1, 1, 1, 1],
            "eid": ["paper-a", "paper-a", "paper-b", "paper-b"],
            "article_general_asjc_subject_areas": [
                {26: "Mathematics", 2701: "Medicine"},
                {3200: "Psychology"},
                {},
                {3200: "Psychology"},
            ],
        }
    )

    result = professor_field_shares(data)

    assert result.publication_contributions["eid"].tolist() == ["paper-a", "paper-a", "paper-b"]
    assert result.publication_contributions["field_weight"].tolist() == [0.5, 0.5, 0.0]
    shares = result.shares.iloc[0]
    assert shares[["math_share", "med_share", "psych_share", "effective_n_fields"]].tolist() == [
        0.5,
        0.5,
        0.0,
        2.0,
    ]
    assert result.diagnostics.set_index("metric").loc["unclassified_publications", "value"] == 1
