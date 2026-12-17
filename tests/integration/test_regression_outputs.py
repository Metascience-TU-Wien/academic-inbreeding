# Copyright © 2026 TU Wien

from __future__ import annotations

import importlib.util
from ast import literal_eval
from dataclasses import replace
from json import loads
from pathlib import Path
from shutil import copyfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaErrors
from pytest import MonkeyPatch

from acib.pipeline.config import (
    PROJECT_ROOT,
    load_mobility_config,
    load_regression_config,
)
from acib.regression import cli as regression_cli
from acib.regression.analysis_config import RegressionSuiteConfig
from acib.regression.authorship.outcomes import AUTHORSHIP_OUTCOMES
from acib.regression.build_cli import main as build_regression_main
from acib.regression.config import (
    RegressionConfig,
    RegressionModelConfig,
    RegressionOutputs,
)
from acib.regression.constants import AUTHORSHIP_POSITIONS
from acib.regression.models.specs import RegressionModelSpec
from acib.regression.suite import RegressionSuite, RegressionSuiteResult
from acib.regression.workflow import run_regression_suite

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "regression_analysis.py"
_SCRIPT_SPEC = importlib.util.spec_from_file_location("target_analyze_regression", _SCRIPT_PATH)
assert _SCRIPT_SPEC is not None and _SCRIPT_SPEC.loader is not None
regression_script = importlib.util.module_from_spec(_SCRIPT_SPEC)
_SCRIPT_SPEC.loader.exec_module(regression_script)


def regression_frame() -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    count = 240
    age = np.arange(count, dtype=float) % 35 + 1
    inbred = np.arange(count) % 2 == 0
    title_values = np.array(["Full Prof.", "Ao. Prof.", "Ass. Prof.", "FH-Prof.", "FH-Ass. Prof."])
    med_share = (np.arange(count) % 7) / 7
    return pd.DataFrame(
        {
            "hazen_perc_med": 55 + 0.04 * age - inbred * 1.5 + rng.normal(0, 0.3, count),
            "pp_top_10": 0.13 + 0.001 * age - inbred * 0.02 + rng.normal(0, 0.003, count),
            "pp_top_5": 0.07 + 0.0005 * age - inbred * 0.01 + rng.normal(0, 0.002, count),
            "pp_top_1": 0.015 + 0.0001 * age - inbred * 0.002 + rng.normal(0, 0.001, count),
            "n_public": rng.negative_binomial(4, 4 / (4 + np.exp(1.5 + 0.025 * age))),
            "is_inbred": inbred,
            "academic_age": age,
            "title": title_values[np.arange(count) % len(title_values)],
            "coaffiliation_publication_share": (np.arange(count) % 10) / 10,
            "mean_coauthors_per_publication": 1 + (np.arange(count) % 9) / 3,
            "median_coauthors_per_publication": 0.5 + (np.arange(count) % 9) / 3,
            "n_away_years_domestic": np.arange(count) % 6,
            "n_away_years_abroad": np.arange(count) % 8,
            "n_away_years_domestic_period": np.arange(count) % 8,
            "n_away_years_abroad_period": np.arange(count) % 10,
            "n_author_away_years_domestic": np.arange(count) % 6,
            "n_author_away_years_abroad": np.arange(count) % 8,
            "n_author_away_years_domestic_period": np.arange(count) % 9,
            "n_author_away_years_abroad_period": np.arange(count) % 11,
            "first_year": 1980 + np.arange(count) % 40,
            "med_share": med_share,
        }
    )


def outputs_under(path: Path) -> RegressionOutputs:
    return RegressionOutputs(directory=path)


def pipeline_config(
    root: Path,
    *,
    rebuild_input: bool,
    outcome: str = "pp_top_10",
) -> RegressionConfig:
    return RegressionConfig(
        article_author_file_path=root / "article_author.csv",
        mobility_author_proxy=root / "mobility_authors.csv",
        outputs=outputs_under(root / "outputs"),
        dependent_variables={outcome: "ols"},
        model_specs=(RegressionModelConfig("custom", ("academic_age",)),),
        exclude_titles=(),
        rebuild_input=rebuild_input,
    )


def write_build_inputs(root: Path) -> None:
    authors = pd.DataFrame(
        {
            "sc_id": list(range(1, 7)),
            "author_ids": list(range(1, 7)),
            "is_inbreeding_proxy": [bool(i % 2) for i in range(1, 7)],
            "person_title": ["Univ.-Prof. Dr."] * 6,
            "n_unique": [4] * 6,
            "academic_age_years": [8, 10, 12, 14, 16, 18],
            "first_date": [f"{year}-01-01" for year in range(2000, 2006)],
            "median_coauthors_per_publication": [1.0, 2.0, 3.0, 1.5, 2.5, 3.5],
            "n_away_years_domestic_period": [0, 1, 2, 1, 0, 3],
            "n_away_years_abroad_period": [1, 0, 2, 0, 3, 1],
            "n_author_away_years_domestic": [2, 0, 1, 3, 1, 0],
            "n_author_away_years_abroad": [0, 2, 1, 0, 3, 1],
            "n_author_away_years_domestic_period": [2, 1, 3, 3, 1, 2],
            "n_author_away_years_abroad_period": [1, 3, 2, 2, 4, 1],
        }
    )
    article_rows = []
    impact_rows = []
    for author_index in range(1, 7):
        for publication_index in range(4):
            eid = f"e{author_index}-{publication_index}"
            article_rows.append(
                {
                    "eid": eid,
                    "subtype": "ar",
                    "author_ids": str(author_index),
                    "author_afids": "",
                    "cover_date": f"{2010 + publication_index}-01-01",
                }
            )
            impact_rows.append(
                {
                    "eid": eid,
                    "hazen_perc_med": 45 + author_index + publication_index,
                    "pp_top_10": (author_index + publication_index) / 10,
                    "pp_top_5": (author_index + publication_index) / 20,
                    "pp_top_1": (author_index + publication_index) / 100,
                }
            )
    authors.to_csv(root / "mobility_authors.csv", index=False)
    pd.DataFrame(article_rows).to_csv(root / "article_author.csv", index=False)
    pd.DataFrame(impact_rows).to_csv(root / "impact.csv", index=False)


def test_configured_workflow_builds_inputs_and_writes_outputs(tmp_path: Path) -> None:
    write_build_inputs(tmp_path)
    config = pipeline_config(tmp_path, rebuild_input=True)
    config = replace(config, article_impact_file_path=tmp_path / "impact.csv")

    result = run_regression_suite(config)

    outputs = config.outputs
    assert outputs.regression_input.is_file()
    assert outputs.professor_article_input.is_file()
    assert (outputs.latex_dir / "descriptive_statistics.tex").is_file()
    assert result.fit_statistics.loc[0, "n_obs"] == 6
    regression_input = pd.read_csv(outputs.regression_input)
    assert regression_input["title"].tolist() == ["Full Prof."] * 6
    assert regression_input["n_author_away_years_domestic"].tolist() == [2, 0, 1, 3, 1, 0]
    assert regression_input["n_author_away_years_abroad_period"].tolist() == [1, 3, 2, 2, 4, 1]


def test_aligned_mobility_shares_rebuild_and_reuse_the_published_span(tmp_path: Path) -> None:
    """Carry the Mobility span into opt-in artifacts without replacing Research age."""
    write_build_inputs(tmp_path)
    proxy = tmp_path / "mobility_authors.csv"
    mobility = pd.read_csv(proxy)
    spans = [6, 1, 2, 3, 4, 7]
    mobility = mobility.assign(
        publication_history_years=spans,
        academic_age_years=[0, 1, 2, 3, 4, 5],
    )
    mobility.iloc[::-1].to_csv(proxy, index=False)
    config = replace(
        pipeline_config(tmp_path, rebuild_input=True),
        article_impact_file_path=tmp_path / "impact.csv",
        model_specs=(
            RegressionModelConfig(
                "m9",
                (
                    "C(is_inbred)",
                    "C(title)",
                    "publication_history_years",
                    "domestic_mobility_share",
                    "international_mobility_share",
                ),
            ),
        ),
    )
    rebuilt = run_regression_suite(config)
    model = rebuilt.models[("pp_top_10", "m9")]
    raw = pd.read_csv(config.outputs.regression_input)
    expected = mobility.set_index("sc_id").loc[raw.sc_id]
    pd.testing.assert_series_equal(
        raw.publication_history_years, expected.publication_history_years.reset_index(drop=True)
    )
    np.testing.assert_array_equal(raw.academic_age, expected.academic_age_years)
    np.testing.assert_allclose(
        model.model_data.domestic_mobility_share,
        expected.n_author_away_years_domestic / (expected.publication_history_years + 1),
    )
    assert "domestic_mobility_share" not in raw
    descriptive_table = (config.outputs.latex_dir / "descriptive_statistics.tex").read_text()
    assert descriptive_table.count("Academic age (years)") == 1
    assert "Academic age (years)\n& 2 & 3 & 5 & 1 & 7\n& 3 & 4 & 5 & 2 & 6" in descriptive_table
    assert "Domestic mobility share (\\%)\n& 0.0 & 0.0 & 37.5 & 0.0 & 75.0" in descriptive_table
    assert r"International mobility share (\%)" in descriptive_table
    reused = run_regression_suite(replace(config, rebuild_input=False), write_outputs=False)
    pd.testing.assert_frame_equal(rebuilt.coefficients, reused.coefficients)

    prior = replace(
        pipeline_config(tmp_path, rebuild_input=True),
        article_impact_file_path=config.article_impact_file_path,
        outputs=outputs_under(tmp_path / "legacy"),
    )
    run_regression_suite(prior)
    old_raw = pd.read_csv(prior.outputs.regression_input)
    assert "publication_history_years" not in old_raw
    pd.testing.assert_frame_equal(old_raw, raw.drop(columns="publication_history_years"))


def test_configured_workflow_reuses_existing_regression_input(tmp_path: Path) -> None:
    config = pipeline_config(tmp_path, rebuild_input=False)
    config.outputs.regression_input.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "sc_id": range(1, 7),
            "is_inbred": [True, False] * 3,
            "title": ["Full Prof."] * 6,
            "pp_top_10": np.linspace(0.1, 0.6, 6),
            "academic_age": [10, 11, 12, 13, 14, 15],
            "n_coauthors_50": [2] * 6,
            "coauthors_50_reachable": [1] * 6,
            "median_coauthors_per_publication": [1.0] * 6,
            "n_away_years_domestic_period": [0] * 6,
            "n_away_years_abroad_period": [0] * 6,
            "n_author_away_years_domestic": [0] * 6,
            "n_author_away_years_abroad": [0] * 6,
            "n_author_away_years_domestic_period": [0] * 6,
            "n_author_away_years_abroad_period": [0] * 6,
        }
    ).to_csv(config.outputs.regression_input, index=False)

    result = run_regression_suite(config)

    assert result.fit_statistics.loc[0, "n_obs"] == 6
    assert (config.outputs.latex_dir / "descriptive_statistics.tex").is_file()


@pytest.mark.parametrize("rebuild", [True, False])
@pytest.mark.parametrize("log10", [True, False])
def test_authorship_comparison_preserves_baseline_and_reports_model_samples(
    tmp_path: Path, rebuild: bool, log10: bool
) -> None:
    """Same controls and formulas; separately persisted responses and fitted sample sizes."""
    write_build_inputs(tmp_path)
    article_path = tmp_path / "article_author.csv"
    articles = pd.read_csv(article_path).astype({"author_ids": "str"})
    has_middle_role = articles["eid"].str.startswith("e1-") | articles["eid"].eq("e2-0")
    articles.loc[has_middle_role, "author_ids"] = (
        "88001;" + articles.loc[has_middle_role, "author_ids"] + ";88002"
    )
    articles.to_csv(article_path, index=False)
    impact_path = tmp_path / "impact.csv"
    impact = pd.read_csv(impact_path)
    impact.loc[impact["eid"].isin(["e2-1", "e2-2", "e2-3"]), "pp_top_10"] = np.nan
    impact["ptop10_frac"] = impact["pp_top_10"]
    impact.to_csv(impact_path, index=False)
    config = replace(
        pipeline_config(tmp_path, rebuild_input=True),
        article_impact_file_path=impact_path,
        dependent_variables={"n_public": "ols", "hazen_perc_med": "ols", "P_top10": "ols"},
        drop_missing=False,
        transformations={"P_top10": "log10"} if log10 else {},
    )
    base_result = run_regression_suite(config)
    outputs = config.outputs
    snapshot = {path: path.read_bytes() for path in outputs.directory.rglob("*") if path.is_file()}

    variant_result = run_regression_suite(
        replace(config, rebuild_input=rebuild), single_first_last=True
    )

    assert variant_result.formulas == base_result.formulas
    variant = outputs.single_first_last
    baseline = pd.read_csv(outputs.regression_input)
    actual = pd.read_csv(variant.regression_input)
    controls = baseline.columns.difference(AUTHORSHIP_OUTCOMES)
    pd.testing.assert_frame_equal(actual[controls], baseline[controls], check_exact=True)
    assert actual["n_public"].tolist() == [0, 3, 4, 4, 4, 4]
    assert actual["hazen_perc_med"].isna().tolist() == [True, True, False, False, False, False]
    assert actual.loc[0, "P_top10"] == 0
    assert pd.isna(actual.loc[1, "P_top10"])
    model = variant_result.models[("P_top10", "custom")]
    expected = actual["P_top10"].dropna()
    if log10:
        expected = np.log10(1 + expected)
    np.testing.assert_allclose(model.fit.model.endog, expected)
    assert variant.asjc_field_share_diagnostics.read_bytes() == (
        outputs.asjc_field_share_diagnostics.read_bytes()
    )
    filtered_articles = pd.read_parquet(variant.professor_article_input)
    assert len(filtered_articles) == actual["n_public"].sum()
    assert not filtered_articles.duplicated(["sc_id", "eid"]).any()
    samples = pd.read_csv(variant.authorship_model_sample_diagnostics).set_index(
        "dependent_variable"
    )
    assert samples.loc["n_public", "n_obs"] == 6
    assert samples.loc["hazen_perc_med", "n_obs"] == 4
    assert samples.loc["hazen_perc_med", "excluded_response_missing_without_qualifying_papers"] == 1
    assert samples.loc["hazen_perc_med", "excluded_response_missing_with_qualifying_papers"] == 1
    assert variant.model_coefficients.is_file()
    assert variant.model_summaries.is_file()
    for path, contents in snapshot.items():
        assert path.read_bytes() == contents


@pytest.mark.parametrize("legacy_artifact", [False, True])
def test_authorship_reuse_requires_a_role_annotated_article_artifact(
    tmp_path: Path, legacy_artifact: bool
) -> None:
    """Do not silently treat an outdated or missing article table as zero publications."""
    write_build_inputs(tmp_path)
    config = replace(
        pipeline_config(tmp_path, rebuild_input=True),
        article_impact_file_path=tmp_path / "impact.csv",
    )
    run_regression_suite(config)
    path = config.outputs.professor_article_input
    if legacy_artifact:
        pd.read_parquet(path).drop(columns=AUTHORSHIP_POSITIONS).to_parquet(path, index=False)
    else:
        path.unlink()

    with pytest.raises(KeyError if legacy_artifact else FileNotFoundError, match="rebuild"):
        run_regression_suite(replace(config, rebuild_input=False), single_first_last=True)
    assert not config.outputs.single_first_last.directory.exists()


def test_explicit_regression_builder_consumes_mobility_history(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Build missing producers, then preserve historical and current EIDs exactly once."""
    fixture_dir = PROJECT_ROOT / "data/test/synthetic"
    config_path = tmp_path / "pipeline.toml"
    candidate_path = tmp_path / "candidates.csv"
    article_path = tmp_path / "articles.csv"
    reference_path = tmp_path / "references.csv"
    affiliation_path = tmp_path / "affiliations.gpkg"
    contents = (PROJECT_ROOT / "config/pipeline_synthetic.toml").read_text(encoding="utf-8")
    for stage in ("name_matching", "name_disambiguation", "mobility"):
        contents = contents.replace(f"data/output/synthetic/{stage}", (tmp_path / stage).as_posix())
    contents = contents.replace(
        "data/test/synthetic/output/regression", (tmp_path / "regression").as_posix()
    )
    contents = contents.replace("data/test/synthetic/article_authors.csv", article_path.as_posix())
    contents = contents.replace(
        "data/test/synthetic/article_references.csv", reference_path.as_posix()
    )
    copyfile(fixture_dir / "article_references.csv", reference_path)
    contents = contents.replace("data/test/synthetic/scopus_authors.csv", candidate_path.as_posix())
    contents = contents.replace(
        "data/test/synthetic/author_affiliations.gpkg", affiliation_path.as_posix()
    )
    contents = contents.replace("max_workers = 5", "max_workers = 1")
    preamble, regression = contents.split("[regression.dependent_variables]\n", maxsplit=1)
    metadata = regression.split("[regression.outcome_metadata.hazen_perc_med]", maxsplit=1)[1]
    config_path.write_text(
        preamble
        + '[regression.dependent_variables]\nn_public = "nb"\n\n'
        + "[regression.outcome_metadata.hazen_perc_med]"
        + metadata,
        encoding="utf-8",
    )
    provisional = pd.read_csv(fixture_dir / "scopus_authors.csv")
    provisional["historical_identifier"] = provisional["author_id"].map(
        {990000005: "[[990099905]]"}
    )
    provisional.loc[provisional["author_id"].eq(990000005), "affiliation_id_parent"] = 60018163
    provisional.to_csv(candidate_path, index=False)
    affiliation = provisional.loc[provisional["author_id"].eq(990000005), "affiliation_id"].iloc[0]
    hierarchy = gpd.read_file(fixture_dir / "author_affiliations.gpkg")
    # Keep the synthetic target link valid in the authoritative hierarchy too.
    department = hierarchy["affiliation_id"].eq(affiliation)
    hierarchy.loc[department, "affiliation_id_parent"] = 60018163
    university = hierarchy.loc[department].assign(affiliation_id=60018163)
    gpd.GeoDataFrame(pd.concat([hierarchy, university]), crs=hierarchy.crs).to_file(
        affiliation_path, driver="GPKG", index=False
    )
    regression_config = load_regression_config(config_path)
    mobility = load_mobility_config(config_path)
    assert regression_config.mobility_author_proxy == mobility.outputs.author_inbreeding_proxy
    assert regression_config.article_author_file_path == article_path
    assert mobility.affiliations == affiliation_path
    monkeypatch.chdir(tmp_path)
    argv = ["--config", str(config_path), "--validate-paths"]
    variant_config = tmp_path / "variant.toml"
    variant_config.write_text(
        config_path.read_text(encoding="utf-8")
        .replace("rebuild_input = false", "rebuild_input = true")
        .replace("print_model_summaries = true", "print_model_summaries = false")
        .replace('n_public = "nb"', 'n_public = "ols"')
        + '\n[regression.transformations]\nmedian_coauthors_per_publication = "log10"\n'
        + '\n[[regression.model_specs]]\nmodel_id = "custom"\n'
        + 'terms = ["median_coauthors_per_publication", "publication_history_years"]\n',
        encoding="utf-8",
    )
    variant_argv = ["--config", str(variant_config), "--validate-paths", "--single-first-last"]

    with pytest.raises(FileNotFoundError, match="article_author_file_path"):
        build_regression_main(argv)
    with pytest.raises(FileNotFoundError, match="article_author_file_path"):
        regression_cli.main(variant_argv)
    assert not regression_config.mobility_author_proxy.exists()
    assert not regression_config.outputs.regression_input.exists()
    articles = pd.read_csv(fixture_dir / "article_authors.csv")
    affiliation = str(affiliation)
    extra = pd.DataFrame(
        [
            ("fictional-historical", "990099905", affiliation, "2008-03-01"),
            (
                "fictional-shared",
                "990099905;990000005",
                f"{affiliation};{affiliation}",
                "2009-03-01",
            ),
        ],
        columns=["eid", "author_ids", "author_afids", "cover_date"],
    ).assign(subtype="ar")
    pd.concat([articles, extra], ignore_index=True).to_csv(article_path, index=False)

    regression_cli.main(variant_argv)
    assert regression_config.mobility_author_proxy.is_file()
    assert not regression_config.outputs.regression_input.exists()
    assert not regression_config.outputs.professor_article_input.exists()
    variant_output = regression_config.outputs.single_first_last
    assert "log10_1p_median_coauthors_per_publication" in variant_output.model_formulas.read_text()
    variant_input = pd.read_csv(variant_output.regression_input)
    assert "median_coauthors_per_publication" in variant_input
    assert "log10_1p_median_coauthors_per_publication" not in variant_input
    proxy_spans = pd.read_csv(regression_config.mobility_author_proxy).set_index("sc_id")
    assert variant_input["publication_history_years"].tolist() == (
        proxy_spans.loc[variant_input["sc_id"], "publication_history_years"].tolist()
    )
    variant_articles = pd.read_parquet(variant_output.professor_article_input)
    variant_pair = variant_articles[variant_articles["eid"].isin(extra["eid"])]
    assert variant_pair[AUTHORSHIP_POSITIONS].map(loads).tolist() == [["single"], ["first", "last"]]

    build_regression_main(argv)

    proxy = regression_config.mobility_author_proxy
    mobility_authors = pd.read_csv(proxy).set_index("sc_id")
    assert literal_eval(mobility_authors.loc[990004, "selected_history"]) == {
        "990000005": [990099905]
    }
    article_output = pd.read_parquet(regression_config.outputs.professor_article_input)
    pair = article_output[article_output["eid"].isin(extra["eid"])]
    assert pair["eid"].tolist() == extra["eid"].tolist()
    assert pair["sc_id"].tolist() == [990004, 990004]
    assert pair["author_ids"].tolist() == ["990000005", "990000005"]
    assert pair[AUTHORSHIP_POSITIONS].map(loads).tolist() == [["single"], ["first", "last"]]
    result = pd.read_csv(regression_config.outputs.regression_input).set_index("sc_id")
    assert "publication_history_years" not in result
    assert result.loc[990004, "first_year"] == 2008
    assert result.loc[990004, "n_public"] == mobility_authors.loc[990004, "n_unique"] == 6
    assert not regression_config.outputs.latex_dir.exists()
    proxy_timestamp = proxy.stat().st_mtime_ns
    expected_input = regression_config.outputs.regression_input.read_bytes()
    reference_path.unlink()
    regression_config.outputs.regression_input.unlink()

    build_regression_main(argv)

    assert proxy.stat().st_mtime_ns == proxy_timestamp
    assert regression_config.outputs.regression_input.read_bytes() == expected_input
    proxy.write_text("wrong_column\nvalue\n", encoding="utf-8")
    with pytest.raises(SchemaErrors, match="RegressionMobilityAuthorInputSchema"):
        build_regression_main(argv)
    assert proxy.read_text(encoding="utf-8") == "wrong_column\nvalue\n"


def test_configured_performance_latex_outputs_are_written_to_configured_directory(
    tmp_path: Path,
) -> None:
    count = 60
    data = pd.DataFrame(
        {
            "hazen_perc_med": np.linspace(35, 80, count),
            "pp_top_10": np.linspace(0.05, 0.35, count),
            "n_public": np.arange(count) % 12 + 2,
            "P_top10": np.arange(count) % 8 + 0.5,
            "is_inbred": np.arange(count) % 2 == 0,
            "academic_age": np.arange(count, dtype=float) + 1,
            "title": ["Ao. Prof.", "Ass. Prof.", "FH-Prof.", "Full Prof."] * 15,
        }
    )
    outcome_models = {
        "hazen_perc_med": "ols",
        "pp_top_10": "ols",
        "n_public": "ols",
        "P_top10": "ols",
    }
    result = RegressionSuite(
        data=data,
        config=RegressionSuiteConfig(
            dependent_variables=tuple(outcome_models),
            model_specs=(RegressionModelSpec("m1", ("C(is_inbred)", "academic_age", "C(title)")),),
            model_types=outcome_models,
            relative_performance_outcomes=("hazen_perc_med", "pp_top_10"),
            absolute_performance_outcomes=("n_public", "P_top10"),
            exclude_titles=(),
        ),
    ).fit()
    tables = result.latex_tables
    absolute = tables["absolute_performance_m1.tex"]
    assert "research_performance_m1.tex" in tables
    assert "absolute_performance_m1.tex" in tables
    assert "Publications" in absolute and r"P(top 10\%)" in absolute
    assert r"\textbf{\textit{P}}" in absolute
    assert r"P{>}|t|" not in absolute
    assert "regression coefficients (Coef.) from ordinary least squares (OLS)" in absolute
    assert "model-based standard errors (SE)" in absolute
    assert "p-values are based on t-tests" in absolute

    outputs = outputs_under(tmp_path)
    result.write(outputs, data=data)
    assert (outputs.latex_dir / "research_performance_m1.tex").is_file()
    assert (outputs.latex_dir / "absolute_performance_m1.tex").is_file()


def test_model10_full_specification_latex_is_written_to_configured_directory(
    tmp_path: Path,
) -> None:
    count = 80
    age = np.arange(count, dtype=float) + 1
    inbred = np.arange(count) % 2 == 0
    outcomes = (
        "hazen_perc_med",
        "pp_top_10",
        "pp_top_5",
        "pp_top_1",
        "n_public",
        "P_top10",
        "P_top5",
        "P_top1",
    )
    data = pd.DataFrame(
        {
            "hazen_perc_med": 50 + age * 0.1 - inbred * 2,
            "pp_top_10": 0.1 + age * 0.001 - inbred * 0.02,
            "pp_top_5": 0.05 + age * 0.0005 - inbred * 0.01,
            "pp_top_1": 0.01 + age * 0.0001 - inbred * 0.002,
            "n_public": 20 + age * 0.2 - inbred * 2,
            "P_top10": 4 + age * 0.04 - inbred * 0.4,
            "P_top5": 2 + age * 0.02 - inbred * 0.2,
            "P_top1": 0.4 + age * 0.004 - inbred * 0.04,
            "is_inbred": inbred,
            "academic_age": age,
            "title": ["Ao. Prof.", "Full Prof."] * (count // 2),
        }
    )
    result = RegressionSuite(
        data=data,
        config=RegressionSuiteConfig(
            dependent_variables=outcomes,
            model_specs=(RegressionModelSpec("m10", ("C(is_inbred)", "academic_age")),),
            model_types=dict.fromkeys(outcomes, "ols"),
            relative_performance_outcomes=outcomes[:4],
            absolute_performance_outcomes=outcomes[4:],
            exclude_titles=(),
        ),
    ).fit()
    table = result.latex_tables["performance_without_international_mobility.tex"]
    assert r"\label{tab:without_international_mobility}" in table
    assert r"\textbf{Relative citation impact}" in table
    assert r"\textbf{Absolute research performance}" in table
    assert "full specification except international mobility" in table

    outputs = outputs_under(tmp_path)
    result.write(outputs, data=data)
    assert (outputs.latex_dir / "performance_without_international_mobility.tex").is_file()


def test_model9_writer_ignores_unrelated_nb_fit_and_writes_plot(tmp_path: Path) -> None:
    outcomes = ("hazen_perc_med", "pp_top_10", "pp_top_5", "pp_top_1", "n_public")
    model_types = {outcome: "ols" for outcome in outcomes[:-1]}
    model_types["n_public"] = "nb"
    suite = RegressionSuite(
        data=regression_frame(),
        config=RegressionSuiteConfig(
            dependent_variables=outcomes,
            model_specs=(RegressionModelSpec("m9", ("C(is_inbred)", "academic_age", "C(title)")),),
            model_types=model_types,
            exclude_titles=(),
        ),
    )
    result = suite.fit()

    assert all(result.models[(outcome, "m9")].model_type == "ols" for outcome in outcomes[:-1])
    assert result.models[("n_public", "m9")].model_type == "nb"
    professor_articles = suite.data.assign(
        eid=[f"paper-{index}" for index in range(len(suite.data))],
        sc_id=np.arange(len(suite.data)) % 10,
    )
    result.write(outputs_under(tmp_path), data=suite.data, professor_articles=professor_articles)

    assert (tmp_path / "plots" / "model9_inbreeding_predictions.png").is_file()
    assert (tmp_path / "plots" / "model9_inbreeding_predictions_by_title.png").is_file()
    assert not (tmp_path / "plots" / "model9_inbreeding_predictions_full_prof.png").exists()
    assert not (tmp_path / "plots" / "model9_inbreeding_predictions.csv").exists()
    assert (tmp_path / "plots" / "professor_title_inbreeding_violin.png").is_file()


def test_script_entrypoint_forwards_summary_setting(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    config = pipeline_config(tmp_path, rebuild_input=False)
    calls: dict[str, object] = {}

    def fake_run(config_arg: RegressionConfig, *, print_model_summaries: bool = False) -> None:
        calls["config"] = config_arg
        calls["print_model_summaries"] = print_model_summaries

    monkeypatch.setattr(regression_script, "run_regression_suite", fake_run)
    regression_script.run_regression(config, print_model_summaries=True)
    assert calls == {"config": config, "print_model_summaries": True}


def test_cli_passes_summary_flag_and_config_path(monkeypatch: MonkeyPatch, tmp_path: Path) -> None:
    calls: dict[str, object] = {}

    def fake_run_from_config(**kwargs: object) -> None:
        calls.update(kwargs)

    monkeypatch.setattr(regression_cli, "run_regression_suite_from_config", fake_run_from_config)
    config_path = tmp_path / "pipeline.toml"
    regression_cli.main(["--config", str(config_path), "--print-model-summaries"])
    assert calls == {
        "config_path": config_path,
        "validate_paths": False,
        "print_model_summaries": True,
        "single_first_last": False,
    }


def test_workflow_prints_summaries_before_writing_outputs(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    config = pipeline_config(tmp_path, rebuild_input=False)
    config.outputs.regression_input.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "sc_id": range(1, 7),
            "is_inbred": [True, False] * 3,
            "title": ["Full Prof."] * 6,
            "pp_top_10": np.linspace(0.1, 0.6, 6),
            "academic_age": np.arange(10, 16),
            "n_coauthors_50": [2] * 6,
            "coauthors_50_reachable": [1] * 6,
            "median_coauthors_per_publication": [1.0] * 6,
            "n_away_years_domestic_period": [0] * 6,
            "n_away_years_abroad_period": [0] * 6,
            "n_author_away_years_domestic": [0] * 6,
            "n_author_away_years_abroad": [0] * 6,
            "n_author_away_years_domestic_period": [0] * 6,
            "n_author_away_years_abroad_period": [0] * 6,
        }
    ).to_csv(config.outputs.regression_input, index=False)
    config = replace(config, print_model_summaries=True)
    events: list[str] = []

    def record_print(self: RegressionSuiteResult) -> None:
        events.append("print")

    def record_write(
        self: RegressionSuiteResult,
        outputs: RegressionOutputs,
        *,
        data: pd.DataFrame | None = None,
        professor_articles: pd.DataFrame | None = None,
    ) -> None:
        events.append("write")

    monkeypatch.setattr(RegressionSuiteResult, "print_model_summaries", record_print)
    monkeypatch.setattr(RegressionSuiteResult, "write", record_write)
    run_regression_suite(config)
    assert events == ["print", "write"]
