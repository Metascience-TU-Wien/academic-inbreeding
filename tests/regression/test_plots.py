# Copyright © 2026 TU Wien

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection

from acib.regression.plots.model9_inbreeding_predictions import (
    Model9InbreedingPredictionPlot,
    Model9InbreedingPredictionPlotConfig,
)
from acib.regression.plots.professor_violin import (
    ProfessorImpactViolinPlot,
    ProfessorViolinPlotConfig,
    prepare_professor_violin_plot_data,
)


def professor_plot_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "eid": "shared",
                "sc_id": 1,
                "title": "Full Prof.",
                "is_inbred": False,
                "hazen_perc_med": 80.0,
            },
            {
                "eid": "shared",
                "sc_id": 2,
                "title": "Ass. Prof.",
                "is_inbred": True,
                "hazen_perc_med": 80.0,
            },
            {
                "eid": "solo-1",
                "sc_id": 1,
                "title": "Full Prof.",
                "is_inbred": False,
                "hazen_perc_med": 40.0,
            },
            {
                "eid": "solo-2",
                "sc_id": 3,
                "title": "Ass. Prof.",
                "is_inbred": False,
                "hazen_perc_med": 60.0,
            },
        ]
    )


def regression_frame() -> pd.DataFrame:
    titles = ["Full Prof.", "Ao. Prof.", "Ass. Prof.", "FH-Prof.", "FH-Ass. Prof."]
    rows = []
    for index in range(80):
        inbred = index % 2 == 1
        age = 4 + index % 17
        year = 1995 + index % 23
        reachable = int(index % 7 != 0)
        n_coauthors = index % 8 if reachable else 0
        value = 54.0 - (2.0 if inbred else 0.0) + 0.15 * age + 0.04 * (year - 1995)
        rows.append(
            {
                "hazen_perc_med": value,
                "pp_top_10": value / 100,
                "pp_top_5": value / 100,
                "pp_top_1": value / 100,
                "is_inbred": inbred,
                "academic_age": age,
                "title": titles[index % len(titles)],
                "coaffiliation_publication_share": index % 5 / 10,
                "mean_coauthors_per_publication": 2 + index % 7 / 3,
                "median_coauthors_per_publication": 1 + index % 7 / 3,
                "med_share": (index % 4) / 4,
                "eng_share": 1 - (index % 4) / 4,
                "first_year": year,
                "n_away_years_domestic": index % 4,
                "n_away_years_abroad": index % 6,
                "n_author_away_years_domestic": index % 4,
                "n_author_away_years_abroad": index % 6,
                "n_coauthors_50": n_coauthors,
                "coauthors_50_reachable": reachable,
            }
        )
    return pd.DataFrame(rows)


def test_professor_violin_data_computes_publication_weighted_markers() -> None:
    data = prepare_professor_violin_plot_data(
        data=professor_plot_frame(), config=ProfessorViolinPlotConfig()
    )
    title_rows = data.mwpr_all["hazen_perc_med"].set_index("title")
    assert data.title_order == ("Full Prof.", "Ass. Prof.")
    assert title_rows.loc["Full Prof.", "mwpr"] == pytest.approx((80 * 0.5 + 40) / 1.5)
    assert set(data.marker_data["series"]) == {"All", "Non-inbred", "Inbred"}


def test_professor_violin_writes_configured_png(tmp_path: Path) -> None:
    plot = ProfessorImpactViolinPlot.from_dataframe(
        data=professor_plot_frame(),
        config=ProfessorViolinPlotConfig(
            output_dir=tmp_path, output_basename="test_professor_violin", output_formats=("png",)
        ),
    )
    paths = plot.write()
    assert paths == (tmp_path / "test_professor_violin.png",)
    assert paths[0].is_file()
    assert len(plot.axes) == 1


def test_professor_violin_labels_existing_counts_just_above_the_axes() -> None:
    """Keep distinct publication counts above the plot with the revised unit labels."""
    plot = ProfessorImpactViolinPlot.from_dataframe(data=professor_plot_frame())
    try:
        (axis,) = plot.axes
        assert axis.get_ylabel() == "wPR (percentile points)"
        (legend,) = plot.figure.legends
        assert [label.get_text() for label in legend.get_texts()] == [
            "All",
            "Non-inbred",
            "Inbred",
            "mwPR(F) (Non-inbred, All, Inbred)",
        ]
        plot.figure.canvas.draw()
        counts = [text for text in axis.texts if text.get_text().startswith("$n$=")]
        assert [text.get_text() for text in counts] == ["$n$=2", "$n$=1", "$n$=1"]
        boxes = [text.get_window_extent() for text in counts]
        assert all(0 < box.y0 - axis.bbox.y1 < 0.01 * axis.bbox.height for box in boxes)
        assert not any(
            box.overlaps(other) for i, box in enumerate(boxes) for other in boxes[i + 1 :]
        )
    finally:
        plt.close(plot.figure)


def test_professor_violin_halves_meet_and_share_an_area_scale() -> None:
    """Check that the colored shapes meet and peak widths reflect KDE spread."""
    data = pd.DataFrame(
        [
            {
                "eid": f"{title}-{inbred}-{offset}",
                "sc_id": i,
                "title": title,
                "is_inbred": inbred,
                "hazen_perc_med": 50 + spread * offset,
            }
            for i, (title, inbred, spread) in enumerate(
                [
                    ("Full Prof.", False, 1),
                    ("Full Prof.", True, 2),
                    ("Ass. Prof.", False, 3),
                    ("Ass. Prof.", True, 4),
                ]
            )
            for offset in (-3, -1, 1, 3)
        ]
    )
    plot = ProfessorImpactViolinPlot.from_dataframe(data=data)
    try:
        edges = {}
        for collection in plot.axes[0].collections:
            if isinstance(collection, PolyCollection) and collection.get_facecolor().size:
                x = collection.get_paths()[0].vertices[:, 0]
                left, right = x.min(), x.max()
                center = round((left + right) / 2)
                edges[center, left == pytest.approx(center)] = (left, right)

        expected = {
            (0, False): (-0.46, 0),
            (0, True): (0, 0.46 / 2),
            (1, False): (1 - 0.46 / 3, 1),
            (1, True): (1, 1 + 0.46 / 4),
        }
        assert edges.keys() == expected.keys()
        for key, bounds in expected.items():
            assert edges[key] == pytest.approx(bounds)
    finally:
        plt.close(plot.figure)


def test_model9_dataframe_plot_returns_eight_status_predictions(tmp_path: Path) -> None:
    plot = Model9InbreedingPredictionPlot.from_dataframe(
        data=regression_frame(),
        config=Model9InbreedingPredictionPlotConfig(output_dir=tmp_path),
    )
    predictions = plot.data.predictions
    assert len(predictions) == 8
    assert set(predictions["status_label"]) == {"Non-inbred", "Inbred"}
    assert set(predictions["outcome_label"]) == {"mwPR", "PP(top 10%)", "PP(top 5%)", "PP(top 1%)"}
    assert predictions["estimate"].notna().all()
    assert (predictions["conf_low"] <= predictions["estimate"]).all()
    assert (predictions["estimate"] <= predictions["conf_high"]).all()
    assert plot.write() == (tmp_path / "model9_inbreeding_predictions.png",)


def test_model9_plot_can_load_configured_csv_and_format(tmp_path: Path) -> None:
    source = regression_frame()
    input_path = tmp_path / "regression.csv"
    source.to_csv(input_path, index=False)
    plot = Model9InbreedingPredictionPlot.from_config(
        Model9InbreedingPredictionPlotConfig(
            input_path=input_path,
            output_dir=tmp_path,
            output_basename="script_model9_inbreeding_predictions",
            output_formats=("png",),
        )
    )
    paths = plot.write()
    assert paths == (tmp_path / "script_model9_inbreeding_predictions.png",)
    assert paths[0].is_file()


def test_model9_predictions_from_fitted_suite_result() -> None:
    from acib.regression.analysis_config import RegressionSuiteConfig
    from acib.regression.models.specs import (
        PAPER_REGRESSION_MODEL_TERMS,
        RegressionModelSpec,
    )
    from acib.regression.suite import RegressionSuite

    outcomes = ("hazen_perc_med", "pp_top_10", "pp_top_5", "pp_top_1")
    fitted = RegressionSuite(
        data=regression_frame(),
        config=RegressionSuiteConfig(
            dependent_variables=outcomes,
            model_specs=(RegressionModelSpec("m9", PAPER_REGRESSION_MODEL_TERMS["m9"]),),
            exclude_titles=(),
        ),
    ).fit()
    plot = Model9InbreedingPredictionPlot.from_result(result=fitted)
    assert len(plot.data.predictions) == 8
    assert len(plot.axes) == 4

    title_plot = Model9InbreedingPredictionPlot.from_result(
        result=fitted,
        config=Model9InbreedingPredictionPlotConfig(title="Ao. Prof."),
    )
    assert len(title_plot.data.predictions) == 8
    assert set(title_plot.data.predictions["title"]) == {"Ao. Prof."}
    for axis, outcome in zip(title_plot.axes, title_plot.data.config.outcomes, strict=True):
        panel = title_plot.data.predictions[
            title_plot.data.predictions["dependent_variable"].eq(outcome.column)
        ]
        x_min, x_max = axis.get_xlim()
        assert x_min <= panel["conf_low"].min()
        assert x_max >= panel["conf_high"].max()

    combined_plot = Model9InbreedingPredictionPlot.from_result(
        result=fitted,
        config=Model9InbreedingPredictionPlotConfig(group_by_title=True),
    )
    assert len(combined_plot.data.predictions) == 40
    assert set(combined_plot.data.predictions["title"]) == {
        "Full Prof.",
        "Ao. Prof.",
        "Ass. Prof.",
        "FH-Prof.",
        "FH-Ass. Prof.",
    }


def test_model9_prediction_plot_requires_output_directory() -> None:
    plot = Model9InbreedingPredictionPlot.from_dataframe(data=regression_frame())
    with pytest.raises(ValueError, match="output_dir"):
        plot.write()


def test_professor_plot_requires_input_path_for_config_loader(tmp_path: Path) -> None:
    from acib.regression.plots.professor_violin import ProfessorViolinPlotConfig

    with pytest.raises(ValueError, match="input_path"):
        ProfessorImpactViolinPlot.from_config(ProfessorViolinPlotConfig())


def test_professor_plot_loads_parquet_config(tmp_path: Path) -> None:
    input_path = tmp_path / "professors.parquet"
    professor_plot_frame().to_parquet(input_path, index=False)
    plot = ProfessorImpactViolinPlot.from_config(
        ProfessorViolinPlotConfig(input_path=input_path, output_dir=tmp_path)
    )
    assert len(plot.data.observations) == 4
    assert plot.write() == (tmp_path / "professor_title_inbreeding_violin.png",)


def test_plot_configs_use_the_configured_regression_artifact_paths(tmp_path: Path) -> None:
    from acib.regression.config import RegressionOutputs

    outputs = RegressionOutputs(directory=tmp_path / "reports")
    model9 = Model9InbreedingPredictionPlotConfig(
        input_path=outputs.regression_input, output_dir=outputs.plots_dir
    )
    violin = ProfessorViolinPlotConfig(
        input_path=outputs.professor_article_input, output_dir=outputs.plots_dir
    )
    assert model9.input_path == tmp_path / "reports" / "author_regression_input.csv"
    assert model9.output_dir == tmp_path / "reports" / "plots"
    assert violin.input_path == tmp_path / "reports" / "professor_article_input.parquet"
    assert violin.output_dir == tmp_path / "reports" / "plots"
