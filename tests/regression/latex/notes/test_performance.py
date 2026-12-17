# Copyright © 2026 TU Wien

"""Check LaTeX notes for mixed outcome scales and inference."""

import pandas as pd

from acib.constants import ABSOLUTE_P_TOP_10, HAZEN_PERCENTILE
from acib.regression.latex import LatexModelColumn, performance_table_note
from acib.regression.models import fit_regression_model
from acib.regression.models.fitted import FittedRegressionModel
from acib.regression.models.specs import RegressionModelSpec


def test_mixed_performance_note_preserves_units_inference_and_order() -> None:
    """Keep distinct scales and tests when raw and transformed outcomes share a table."""
    transformed = f"log10_1p_{ABSOLUTE_P_TOP_10}"
    data = pd.DataFrame(
        {
            HAZEN_PERCENTILE: [41.0, 49.0, 50.0, 55.0, 63.0, 61.0],
            transformed: [0.30, 0.48, 0.60, 0.60, 0.78, 0.90],
            "academic_age": [2, 4, 6, 8, 10, 12],
        }
    )
    spec = RegressionModelSpec("m10", ("academic_age",))
    columns = []
    for outcome, response, model_type in (
        (HAZEN_PERCENTILE, HAZEN_PERCENTILE, "ols"),
        (ABSOLUTE_P_TOP_10, transformed, "olshc3"),
    ):
        formula = f"{response} ~ academic_age"
        columns.append(
            LatexModelColumn(
                outcome,
                FittedRegressionModel(
                    dependent_variable=outcome,
                    spec=spec,
                    formula=formula,
                    fit=fit_regression_model(model_type=model_type, formula=formula, data=data),
                    model_data=data,
                    model_type=model_type,
                ),
            )
        )

    note = performance_table_note(
        columns=columns,
        outcomes=(HAZEN_PERCENTILE, ABSOLUTE_P_TOP_10),
        performance_type="mixed",
        model_id="m10",
        has_p_column=False,
    )

    assert note.startswith(r"\textit{Notes.} Reported are regression coefficients")
    assert "P denotes p-value" not in note
    expected_order = (
        "the mean weighted percentile rank (mwPR) and the fractional count of highly cited",
        "mwPR effects are expressed in percentile points",
        "Reported effects for log-transformed outcomes are in transformed outcome units",
        "p-values for OLS fits using Student's t reference distribution",
        "international mobility",
    )
    positions = [note.index(text) for text in expected_order]
    assert positions == sorted(positions)
