# Copyright © 2026 TU Wien

"""Check the signed contrasts and denominator diagnostics in the supplement."""

import pandas as pd
import pytest

from acib.regression.covariate.influence import (
    OUTCOME_ORDER,
    rank_covariate_influence,
    summarize_covariate_influence,
)

_MODELS = (
    "unadjusted",
    "m9",
    "m10",
    *(
        f"only_{block}"
        for block in (
            "age",
            "title",
            "coaffiliation",
            "median_coauthors",
            "coauthor_core",
            "domestic",
            "international",
            "first_year",
            "asjc",
        )
    ),
    *(
        f"without_{block}"
        for block in (
            "age",
            "title",
            "coaffiliation",
            "median_coauthors",
            "coauthor_core",
            "domestic",
            "first_year",
            "asjc",
        )
    ),
)


@pytest.mark.parametrize(
    ("baseline", "low", "high", "status", "reversal", "amplification"),
    [
        (-2.0, -3.0, -1.0, "stable", 150.0, -100.0),
        (-2.0, -4.0, 0.0, "unstable", 150.0, -100.0),
        (0.0, -1.0, 1.0, "undefined", None, None),
        (-1e-13, -1.0, 1.0, "undefined", None, None),
    ],
)
def test_attenuation_and_omission_rankings(
    baseline: float,
    low: float,
    high: float,
    status: str,
    reversal: float | None,
    amplification: float | None,
) -> None:
    """Keep signs, select the Publications AME, and rank only stable attenuation."""
    estimates = {"unadjusted": baseline, "only_age": 1.0, "only_title": -4.0, "m10": -3.0}
    coefficients = pd.DataFrame(
        [
            {
                "dependent_variable": outcome,
                "model_id": model,
                "term": term,
                "estimate": (
                    estimates.get(model, -1.0)
                    if outcome != "n_public" or term == "AME[is_inbred]"
                    else 999.0
                ),
                "conf_low": low,
                "conf_high": high,
            }
            for outcome in OUTCOME_ORDER
            for model in _MODELS
            for term in (
                ("AME[is_inbred]", "C(is_inbred)[T.True]")
                if outcome == "n_public"
                else ("C(is_inbred)[T.True]",)
            )
        ]
    )
    effects = summarize_covariate_influence(coefficients)
    publication = effects.query("dependent_variable == 'n_public'").set_index("model_id")
    assert set(publication.attenuation_status) == {status}
    assert publication.loc["only_age", "estimate"] == 1
    assert publication.loc["m10", "difference_from_m9"] == -2
    if reversal is None:
        assert pd.isna(publication.loc["only_age", "attenuation_pct"])
        assert pd.isna(publication.loc["only_title", "attenuation_pct"])
    else:
        assert publication.loc["only_age", "attenuation_pct"] == reversal
        assert publication.loc["only_age", "sign_reversal"]
        assert publication.loc["only_title", "attenuation_pct"] == amplification
    winners = rank_covariate_influence(effects).query(
        "dependent_variable == 'n_public' and rank == 1"
    )
    assert winners.set_index("analysis").model_id.to_dict() == {
        "leave_one_out": "m10",
        **({"single_adjustment": "only_age"} if status == "stable" else {}),
    }
