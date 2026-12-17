# Copyright © 2026 TU Wien

"""Verify the simple regression writer through its existing public entry point."""

from pathlib import Path

import pandas as pd

from acib.regression.config import RegressionOutputs
from acib.regression.models import write_regression_outputs


def test_simple_writer_persists_only_its_configured_artifacts(tmp_path: Path) -> None:
    """Keep CSV layout and sorted formula text without writing suite-only outputs."""
    outputs = RegressionOutputs(directory=tmp_path / "explicit")
    write_regression_outputs(
        coefficients=pd.DataFrame({"term": ["x"], "coef": [1.25]}),
        fit_statistics=pd.DataFrame({"nobs": [4]}),
        formulas={"y_m2": "y ~ x + z", "y_m1": "y ~ x"},
        outputs=outputs,
    )

    assert set(outputs.directory.iterdir()) == {
        outputs.model_coefficients,
        outputs.model_fit_statistics,
        outputs.model_formulas,
    }
    assert outputs.model_coefficients.read_text(encoding="utf-8") == "term,coef\nx,1.25\n"
    assert outputs.model_fit_statistics.read_text(encoding="utf-8") == "nobs\n4\n"
    assert outputs.model_formulas.read_text(encoding="utf-8") == "y_m1: y ~ x\ny_m2: y ~ x + z\n"
