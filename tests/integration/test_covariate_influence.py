# Copyright © 2026 TU Wien

"""Exercise the explicit regression supplement with synthetic professor records."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from acib.pipeline import dependencies
from acib.pipeline.config import load_regression_config
from acib.regression.analysis_config import regression_suite_config_from_pipeline_config
from acib.regression.cli import main
from acib.regression.config import RegressionConfig
from acib.regression.correlation import analysis as correlation_analysis
from acib.regression.covariate import influence as covariate_influence
from acib.regression.latex import LatexModelColumn, title_contrast_weights
from acib.regression.suite import RegressionSuite

_M9_TERMS = (
    "C(is_inbred)",
    "publication_history_years",
    "C(title)",
    "coaffiliation_publication_share",
    "log1p_median_coauthors_per_publication",
    "domestic_mobility_share",
    "international_mobility_share",
    "first_year",
    "FIELD_SHARE_TERMS",
    "n_coauthors_50",
    "coauthors_50_reachable",
)
_PP = ("pp_top_10", "pp_top_5", "pp_top_1")
_P = ("P_top10", "P_top5", "P_top1")


def _write_config(root: Path, *, rebuild: bool, pp_transform: str = "log10") -> Path:
    m10 = tuple(term for term in _M9_TERMS if term != "international_mobility_share")
    outputs = json.dumps(str(root / "output"))
    mobility = json.dumps(str(root / "mobility"))
    articles = json.dumps(str(root / "articles.csv"))
    path = root / "pipeline.toml"
    path.write_text(
        f"""
[data]
article_author_file_path = {articles}
[mobility.outputs]
directory = {mobility}
[regression]
rebuild_input = {str(rebuild).lower()}
exclude_titles = []
[regression.outputs]
directory = {outputs}
[regression.dependent_variables]
n_public = "nb"
hazen_perc_med = "olshc3"
"""
        + "".join(f'{name} = "olshc3"\n' for name in (*_PP, *_P))
        + """
[regression.transformations]
coaffiliation_publication_share = "log10"
median_coauthors_per_publication = "log10"
n_coauthors_50 = "log10"
"""
        + "".join(f'{name} = "{pp_transform}"\n' for name in _PP)
        + "".join(f'{name} = "log10"\n' for name in _P)
        + f"""
[[regression.model_specs]]
model_id = "m9"
terms = {json.dumps(_M9_TERMS)}
[[regression.model_specs]]
model_id = "m10"
terms = {json.dumps(m10)}
""",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def professors() -> pd.DataFrame:
    """Make independently varying shares, controls, and overdispersed counts."""
    rng = np.random.default_rng(42)
    n = 400
    inbred = rng.random(n) < 0.3
    span = rng.integers(10, 40, n)
    fields = rng.dirichlet([2, 2, 2], n)
    mean = np.exp(2 + 0.02 * span - 0.3 * inbred)
    return pd.DataFrame(
        {
            "sc_id": np.arange(1, n + 1),
            "is_inbred": inbred,
            "title": rng.choice(["Full Prof.", "Ass. Prof.", "Ao. Prof."], n),
            "publication_history_years": span,
            "first_year": rng.integers(1980, 2010, n),
            "coaffiliation_publication_share": rng.random(n),
            "median_coauthors_per_publication": rng.uniform(1, 25, n),
            "n_coauthors_50": rng.integers(2, 35, n),
            "coauthors_50_reachable": rng.integers(0, 2, n),
            "n_author_away_years_domestic": rng.integers(0, 10, n),
            "n_author_away_years_abroad": rng.integers(0, 10, n),
            "n_away_years_domestic_period": 0,
            "n_away_years_abroad_period": 0,
            "n_author_away_years_domestic_period": 0,
            "n_author_away_years_abroad_period": 0,
            "med_share": fields[:, 0],
            "math_share": fields[:, 1],
            "physics_share": fields[:, 2],
            "hazen_perc_med": 50 + rng.normal(0, 5, n) - inbred,
            "n_public": rng.negative_binomial(3, 3 / (3 + mean)),
            **{name: rng.beta(2, 8, n) for name in _PP},
            **{name: rng.gamma(2, 1, n) for name in _P},
        },
    )


def test_supplement_reuses_input_and_writes_manuscript_outputs(
    tmp_path: Path, professors: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run all fits once using the existing canonical input and preserve the baseline."""
    config_path = _write_config(tmp_path, rebuild=True)
    config = load_regression_config(config_path)
    outputs = config.outputs
    outputs.directory.mkdir()
    professors.to_csv(outputs.regression_input, index=False)
    original_input = outputs.regression_input.read_bytes()
    build = Mock(side_effect=AssertionError("An existing regression input must not be rebuilt"))
    monkeypatch.setattr(covariate_influence, "build_regression_inputs_from_config", build)
    outputs.model_coefficients.write_text("baseline\n", encoding="utf-8")
    args = ["--config", str(config_path), "--covariate-influence", "--validate-paths"]
    main(args)
    supplement = outputs.covariate_influence
    build.assert_not_called()
    assert outputs.regression_input.read_bytes() == original_input
    assert outputs.model_coefficients.read_text(encoding="utf-8") == "baseline\n"
    fit = pd.read_csv(supplement.model_fit_statistics)
    assert len(fit) == 160
    assert fit.n_obs.eq(len(professors)).all() and fit.design_full_rank.all()
    assert set(fit.query("model_type == 'nb'").covariance_estimator) == {"HC0-type"}
    assert set(fit.query("model_type == 'olshc3'").covariance_estimator) == {"HC3"}
    assert fit.query("model_type == 'nb'").mle_converged.eq(True).sum() == 20
    formulas = fit.query("dependent_variable == 'pp_top_10'").set_index("model_id").formula
    assert formulas["only_domestic"].endswith(" ~ C(is_inbred) + domestic_mobility_share")
    assert formulas["m9"].replace(" + international_mobility_share", "") == formulas["m10"]
    assert "coauthors_50_reachable" not in formulas["without_coauthor_core"]
    assert "log10_1p_n_coauthors_50" not in formulas["without_coauthor_core"]
    assert "C(title)" not in formulas["without_title"]
    assert "_share" not in formulas["without_asjc"].replace(
        "coaffiliation_publication_share", ""
    ).replace("mobility_share", "")
    effects = pd.read_csv(supplement.covariate_influence_effects)
    effect = effects.query("dependent_variable == 'pp_top_10' and model_id == 'unadjusted'")
    y = np.log10(1 + professors.pp_top_10)
    assert effect.estimate.iat[0] == pytest.approx(
        y[professors.is_inbred].mean() - y[~professors.is_inbred].mean()
    )
    assert set(effects.query("dependent_variable == 'n_public'").term) == {"AME[is_inbred]"}
    table = (supplement.latex_dir / "single_adjustment.tex").read_text(encoding="utf-8")
    assert r"\textbf{log\textsubscript{10}[1 + PP(top 10\%)]}" in table
    assert {path.name for path in supplement.latex_dir.glob("*.tex")} == {
        "attenuation.tex",
        "leave_one_out.tex",
        "single_adjustment.tex",
        "single_covariate_attenuation.tex",
    }
    manuscript = (supplement.latex_dir / "single_covariate_attenuation.tex").read_text(
        encoding="utf-8"
    )
    assert r"\label{tab:single_covariate_attenuation}" in manuscript
    assert r"\cmidrule(lr){2-9}\cmidrule(lr){11-18}" in manuscript
    assert (
        r"\shortstack[c]{\textbf{log\textsubscript{10}[1 +}\\\textbf{PP(top 10\%)]}}" in manuscript
    )
    assert r"\multirow{3}{3.8cm}{Academic age}" in manuscript
    assert r"$\log_{10}[1+{}$ Co-affiliation share$]$" in manuscript
    assert r"\multirow{3}{3.8cm}{International mobility share}" in manuscript
    assert r"\textbf{International mobility share}" not in manuscript
    reference = manuscript.split(r"\multirow{3}{3.8cm}{Unadjusted}", 1)[1].split(
        r"\addlinespace[8pt]", 1
    )[0]
    assert reference.count(r"\multicolumn{2}{c}{\textemdash}") == 8
    assert "\\midrule\n\n\\multirow{3}{3.8cm}{Fully adjusted}" in manuscript
    assert "M9" not in manuscript
    assert manuscript.count(r"*{4}{r@{.}l}") == 2
    for label, marker in (("Estimator", "NB"), ("Effect", "AME")):
        row = manuscript.split(f"\n{label}\n", 1)[1].split(r"\\", 1)[0]
        assert rf"\multicolumn{{2}}{{c}}{{{marker}}}" in row
    assert " only\n" not in manuscript and "Without " not in manuscript
    assert "Significance levels" in manuscript
    assert "not to attenuation" in manuscript
    assert "provided in Table~3, and those of the additional covariates in Table~4." in manuscript
    assert "OLS coefficients use HC3 heteroskedasticity-robust standard errors." in manuscript
    assert "heteroskedasticity-robust sandwich covariance (HC0-type)" in manuscript
    assert "delta method" in manuscript
    assert len(list(supplement.plots_dir.glob("*.pdf"))) == 2
    with pytest.raises(FileExistsError, match="already exist"):
        main(args)


def test_supplement_builds_missing_input_and_passes_it_to_fit(
    tmp_path: Path, professors: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise CLI input production and stop at the fit boundary."""
    config_path = _write_config(tmp_path, rebuild=True)
    config = load_regression_config(config_path)
    outputs = config.outputs
    outputs.directory.mkdir()
    outputs.model_coefficients.write_text("baseline\n", encoding="utf-8")
    config.article_author_file_path.touch()
    assert not outputs.regression_input.exists()

    def produce_mobility(path: Path) -> None:
        assert path == config_path
        config.mobility_author_proxy.parent.mkdir()
        config.mobility_author_proxy.touch()

    def build_regression(build_config: RegressionConfig, *, write_outputs: bool) -> SimpleNamespace:
        assert build_config == config
        assert config.mobility_author_proxy.is_file()
        assert not write_outputs
        return SimpleNamespace(regression_input=professors)

    class FitBoundary(Exception):
        """Stop the CLI after it has passed the validated input to the fitter."""

    mobility = Mock(side_effect=produce_mobility)
    builder = Mock(side_effect=build_regression)
    fit = Mock(side_effect=FitBoundary)
    monkeypatch.setattr(dependencies, "_ensure_mobility", mobility)
    monkeypatch.setattr(covariate_influence, "build_regression_inputs_from_config", builder)
    monkeypatch.setattr(covariate_influence, "fit_covariate_influence", fit)

    with pytest.raises(FitBoundary):
        main(["--config", str(config_path), "--covariate-influence", "--validate-paths"])

    mobility.assert_called_once_with(config_path)
    builder.assert_called_once_with(config, write_outputs=False)
    fit.assert_called_once()
    data, analysis_config = fit.call_args.args
    pd.testing.assert_frame_equal(data, professors)
    assert analysis_config == regression_suite_config_from_pipeline_config(config)
    pd.testing.assert_frame_equal(pd.read_csv(outputs.regression_input), professors)
    assert outputs.model_coefficients.read_text(encoding="utf-8") == "baseline\n"
    assert not outputs.covariate_influence.directory.exists()


@pytest.mark.parametrize(
    ("rebuild", "transform", "error", "match"),
    [
        (False, "log10", FileNotFoundError, "author_regression_input"),
        (True, "log10", FileNotFoundError, "article_author_file_path"),
        (False, "log10_percent", ValueError, "without percentage rescaling"),
    ],
)
def test_missing_paths_and_incompatible_profile_fail_before_fitting(
    tmp_path: Path, rebuild: bool, transform: str, error: type[Exception], match: str
) -> None:
    """Distinguish missing external and reusable input artifacts, and reject scaled PP."""
    config = _write_config(tmp_path, rebuild=rebuild, pp_transform=transform)
    with pytest.raises(error, match=match):
        main(["--config", str(config), "--covariate-influence"])
    assert not load_regression_config(config).outputs.covariate_influence.directory.exists()


def test_supplement_rejects_different_complete_case_samples(
    tmp_path: Path, professors: pd.DataFrame
) -> None:
    """Stop rather than fitting an M9 model on a smaller outcome-specific cohort."""
    path = _write_config(tmp_path, rebuild=False)
    config = load_regression_config(path)
    config.outputs.directory.mkdir()
    professors.loc[0, "pp_top_10"] = np.nan
    professors.to_csv(config.outputs.regression_input, index=False)
    with pytest.raises(ValueError, match="pp_top_10.*full configured cohort"):
        main(["--config", str(path), "--covariate-influence"])
    assert not config.outputs.covariate_influence.directory.exists()


def test_correlation_cli_preserves_actual_and_manuscript_title_codings(
    tmp_path: Path, professors: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rebuild a missing canonical input, then reproduce all tables and figures in reuse mode."""
    config_path = _write_config(tmp_path, rebuild=True)
    config = load_regression_config(config_path)
    config.article_author_file_path.touch()
    config.outputs.directory.mkdir()
    config.outputs.model_coefficients.write_text("unchanged", encoding="utf-8")
    calls = []

    def mobility_producer(path: Path) -> None:
        assert path == config_path
        config.mobility_author_proxy.parent.mkdir()
        config.mobility_author_proxy.touch()
        calls.append("mobility")

    def regression_builder(
        build_config: RegressionConfig, *, write_outputs: bool
    ) -> SimpleNamespace:
        assert build_config.mobility_author_proxy.is_file()
        assert not write_outputs
        calls.append("regression input")
        return SimpleNamespace(regression_input=professors)

    monkeypatch.setattr(dependencies, "_ensure_mobility", mobility_producer)
    monkeypatch.setattr(
        correlation_analysis, "build_regression_inputs_from_config", regression_builder
    )
    args = ["--config", str(config_path), "--correlation-analysis", "--validate-paths"]
    monkeypatch.chdir(tmp_path.parent)
    main(args)
    assert calls == ["mobility", "regression input"]
    root = config.outputs.correlation_analysis.directory
    meta = json.loads((root / "analysis_metadata.json").read_text(encoding="utf-8"))
    assert meta["observations"] == len(professors)
    assert meta["title_reference_by_scope"] == {
        "compact": None,
        "full": "Full Prof.",
        "full_fitted": "Ao. Prof.",
    }
    compact = pd.read_csv(root / "correlation_pearson_compact.csv", index_col=0)
    fitted = pd.read_csv(root / "correlation_pearson_full_fitted.csv", index_col=0)
    manuscript = pd.read_csv(root / "correlation_pearson_full.csv", index_col=0)
    logged = "log10_1p_coaffiliation_publication_share"
    expected = np.log10(1 + professors.coaffiliation_publication_share)
    for matrix, level in ((fitted, "Full Prof."), (manuscript, "Ao. Prof.")):
        dummy = f"C(title)[T.{level}]"
        assert matrix.at[logged, dummy] == pytest.approx(expected.corr(professors.title.eq(level)))
        pd.testing.assert_frame_equal(
            matrix.loc[compact.index, compact.columns], compact, check_exact=False
        )
    assert "C(title)[T.Ao. Prof.]" not in fitted and "C(title)[T.Full Prof.]" not in manuscript
    assert meta["field_reference"] not in fitted
    assert not (root / "correlation_covariate_influence.csv").exists()
    with pytest.raises(FileExistsError, match="already exist"):
        main(args)
    saved = root.rename(tmp_path / "previous")
    main(args)
    assert calls == ["mobility", "regression input"]
    assert config.outputs.model_coefficients.read_text(encoding="utf-8") == "unchanged"
    for file in sorted(saved.rglob("*")):
        if file.is_file():
            assert file.read_bytes() == (root / file.relative_to(saved)).read_bytes(), file.name


def test_correlation_cli_rejects_incompatible_analytical_rows(
    tmp_path: Path, professors: pd.DataFrame
) -> None:
    """A missing outcome cannot change the denominator of the correlation matrix."""
    path = _write_config(tmp_path, rebuild=False)
    config = load_regression_config(path)
    config.outputs.directory.mkdir()
    args = ["--config", str(path), "--correlation-analysis"]
    with pytest.raises(FileNotFoundError, match="author_regression_input"):
        main(args)
    professors.loc[0, "pp_top_10"] = np.nan
    professors.to_csv(config.outputs.regression_input, index=False)
    with pytest.raises(ValueError, match="analytical rows differ.*pp_top_10"):
        main(args)
    assert not config.outputs.correlation_analysis.directory.exists()


def test_title_contrasts_use_the_full_robust_covariance(
    tmp_path: Path, professors: pd.DataFrame
) -> None:
    """Verify the displayed OLS contrast and the NB discrete AME against independent formulas."""
    path = _write_config(tmp_path, rebuild=False)
    config = regression_suite_config_from_pipeline_config(load_regression_config(path))
    models = (
        RegressionSuite(
            data=professors,
            config=replace(
                config,
                dependent_variables=("hazen_perc_med", "n_public"),
                model_specs=tuple(spec for spec in config.model_specs if spec.model_id == "m9"),
            ),
        )
        .fit()
        .models
    )
    title, reference = "Ass. Prof.", "Full Prof."
    for (outcome, _), model in models.items():
        fit = model.fit
        contrast = LatexModelColumn(outcome, model).title_contrast(title)
        assert contrast is not None
        covariance = np.asarray(fit.cov_params())
        params = np.asarray(fit.params)
        if model.model_type == "nb":
            matrix = fit.model.exog
            names = fit.model.exog_names[: matrix.shape[1]]
            title_indices = [i for i, name in enumerate(names) if name.startswith("C(title)")]
            high, low = matrix.copy(), matrix.copy()
            high[:, title_indices] = 0
            low[:, title_indices] = 0
            high[:, names.index(f"C(title)[T.{title}]")] = 1
            low[:, names.index(f"C(title)[T.{reference}]")] = 1
            mu_high, mu_low = np.exp(high @ params[:-1]), np.exp(low @ params[:-1])
            estimate = (mu_high - mu_low).mean()
            gradient = np.r_[np.mean(high * mu_high[:, None] - low * mu_low[:, None], axis=0), 0]
            row = model.categorical_contrast(variable="title", level=title, reference=reference)
            assert row is not None
            low_ci, high_ci = row["conf_low"], row["conf_high"]
        else:
            gradient = np.zeros(len(params))
            gradient[fit.params.index.get_loc(f"C(title)[T.{title}]")] = 1
            gradient[fit.params.index.get_loc(f"C(title)[T.{reference}]")] = -1
            estimate = gradient @ params
            weights = title_contrast_weights(fit, title=title, reference=reference)
            low_ci, high_ci = fit.t_test(weights).conf_int().ravel()
        distribution = stats.t(df=fit.df_resid) if fit.use_t else stats.norm
        se = np.sqrt(gradient @ covariance @ gradient)
        assert not np.isclose(se, np.sqrt(np.dot(gradient**2, covariance.diagonal())))
        np.testing.assert_allclose(
            [contrast.estimate, contrast.std_error, contrast.p_value, low_ci, high_ci],
            [
                estimate,
                se,
                2 * distribution.sf(abs(estimate / se)),
                estimate - distribution.ppf(0.975) * se,
                estimate + distribution.ppf(0.975) * se,
            ],
            atol=1e-8,
            rtol=2e-6,
        )
