# Copyright © 2026 TU Wien

from ast import literal_eval
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from pandera.errors import SchemaErrors
from shapely.geometry import Point

from acib.mobility.cli import main as mobility_main
from acib.mobility.config import MobilityConfig, MobilityOutputs
from acib.mobility.input import MobilityInputs, load_mobility_inputs
from acib.mobility.workflow import compute_mobility, run_mobility
from acib.pipeline.config import (
    PROJECT_ROOT,
    load_mobility_config,
    load_name_disambiguation_config,
    load_name_matching_config,
)


def test_mobility_preserves_focal_affiliations_and_blocks_conflicts_before_filtering(
    tmp_path: Path,
) -> None:
    """Keep both genuine focal affiliations but never acquire a conflicting alias."""
    authors = pd.DataFrame(
        {
            "sc_id": [1, 2],
            "researcher_name": ["Rostwain, Elvori", "Vrelmane, Tavira"],
            "selected_disambiguated_cluster_id": [4103, 4203],
            "selected_author_ids": [[4103], [4203]],
            "selected_history": [
                "{4102: [4101], 4103: [[4102], [4199]]}",
                "{4203: [4199]}",
            ],
        }
    )
    metadata = pd.DataFrame({"sc_id": [1, 2], "person_title": ["Prof.", "Researcher"]})
    articles = pd.DataFrame(
        [
            ("fictional-old", "4101", "501", "2010-01-01"),
            ("fictional-shared", "4102;4191;4103", "502;508;503", "2019-01-01"),
            ("fictional-conflict", "4199", "509", "2024-01-01"),
        ],
        columns=["eid", "author_ids", "author_afids", "cover_date"],
    ).assign(subtype="ar")
    affiliations = pd.DataFrame(
        {
            "affiliation_id": [501, 502, 503, 508, 509],
            "preferred_name": ["Velstrake", "Zelmere", "Rostwain", "Norvellan", "Vrelmane"],
            "country": ["Austria"] * 5,
            "type": ["education"] * 5,
        }
    )
    config = MobilityConfig(
        authors=tmp_path / "selection.csv",
        researcher_metadata=tmp_path / "matches.csv",
        article_author=tmp_path / "articles.csv",
        affiliations=tmp_path / "affiliations.gpkg",
        outputs=MobilityOutputs(directory=tmp_path / "mobility"),
        enable_coaffiliated_professor_merge=True,
        first_affiliation_publication_count=1,
        max_workers=1,
    )

    result = compute_mobility(MobilityInputs(authors, metadata, articles, affiliations), config)

    assert result.author_summary["sc_id"].tolist() == [1]
    summary = result.author_summary.iloc[0]
    assert summary["selected_history"] == {"4103": [4101, 4102]}
    assert summary["author_profile_article_eids"] == ["fictional-old", "fictional-shared"]
    assert summary["median_coauthors_per_publication"] == 0.5
    papers = result.author_articles.set_index("eid")
    assert papers.index.is_unique
    assert papers.index.tolist() == ["fictional-old", "fictional-shared"]
    assert papers["author_ids"].tolist() == [4103, 4103]
    assert papers["n_authors_on_publication"].tolist() == [1, 2]
    assert set(papers.loc["fictional-shared", "unmapped_id"].split(";")) == {"502", "503"}
    assert set(papers.loc["fictional-shared", "author_afids"].split(";")) == {"502", "503"}
    assert articles.loc[1, "author_ids"] == "4102;4191;4103"
    assert articles.loc[1, "author_afids"] == "502;508;503"


def test_mobility_cli_builds_absent_upstream_artifacts_and_reuses_existing_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise explicit stage invocation, path resolution and input boundaries."""
    config_path = tmp_path / "pipeline.toml"
    article_path = tmp_path / "articles.csv"
    fixture_dir = PROJECT_ROOT / "data/test/synthetic"
    contents = (PROJECT_ROOT / "config/pipeline_synthetic.toml").read_text(encoding="utf-8")
    for stage in ("name_matching", "name_disambiguation", "mobility"):
        contents = contents.replace(f"data/output/synthetic/{stage}", (tmp_path / stage).as_posix())
    contents = contents.replace("data/test/synthetic/article_authors.csv", article_path.as_posix())
    contents = contents.replace("max_workers = 5", "max_workers = 1")
    config_path.write_text(contents, encoding="utf-8")
    matching = load_name_matching_config(config_path)
    disambiguation = load_name_disambiguation_config(config_path)
    mobility = load_mobility_config(config_path)
    assert mobility.authors == disambiguation.outputs.final_author_selection
    assert mobility.researcher_metadata == matching.outputs.resolved_researchers
    assert mobility.article_author == article_path
    assert mobility.affiliations == fixture_dir / "author_affiliations.gpkg"
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError, match="article_author_file_path"):
        mobility_main(["--config", str(config_path)])
    assert not matching.outputs.resolved_researchers.exists()
    assert not disambiguation.outputs.final_author_selection.exists()
    pd.read_csv(fixture_dir / "article_authors.csv").assign(subtype="ar").to_csv(
        article_path, index=False
    )

    mobility_main(["--config", str(config_path), "--validate-paths"])

    upstream = (
        matching.outputs.resolved_researchers,
        *disambiguation.outputs.all_paths(),
    )
    assert all(path.is_file() for path in (*upstream, *mobility.outputs.all_paths()))
    summary = pd.read_csv(mobility.outputs.author_inbreeding_proxy)
    assert not summary.empty
    assert summary["selected_history"].dropna().map(literal_eval).map(type).eq(dict).all()
    original_upstream = {path: path.stat().st_mtime_ns for path in upstream}

    mobility_main(["--config", str(config_path)])

    assert {path: path.stat().st_mtime_ns for path in upstream} == original_upstream
    mobility.authors.write_text("wrong_column\nvalue\n", encoding="utf-8")
    with pytest.raises(SchemaErrors, match="ResearcherDisambiguationSelectionSchema"):
        mobility_main(["--config", str(config_path)])
    assert mobility.authors.read_text(encoding="utf-8") == "wrong_column\nvalue\n"


@pytest.mark.parametrize(
    "inbreeding_method",
    ["existing", "institution_publication_share"],
)
def test_mobility_runs_independently_and_writes_only_configured_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inbreeding_method: str
) -> None:
    author_path = tmp_path / "selection.csv"
    metadata_path = tmp_path / "resolved.csv"
    article_path = tmp_path / "article.parquet"
    affiliation_path = tmp_path / "affiliations.gpkg"
    for path in (author_path, metadata_path, article_path):
        path.touch()

    authors = pd.DataFrame(
        {
            "sc_id": ["1"],
            "status": ["assigned_single_candidate"],
            "selected_disambiguated_cluster_id": ["1001"],
            "selected_author_ids": [[1001]],
            "possible_clusters": [[]],
            "inferred_asjc_codes": [[]],
            "scopus_asjc_codes": [[]],
            "inferred_asjc_labels": [[]],
            "reason": ["single candidate"],
            "researcher_name": ["Example, Professor"],
            "selected_history": [{"1001": []}],
        }
    )
    metadata = pd.DataFrame(
        {
            "sc_id": [1],
            "author_id": [1001],
            "priority": [1],
            "eid": ["1"],
            "researcher_name": ["Example, Professor"],
            "author_name": ["Professor, Example"],
            "name": ["Professor, Example"],
            "indexed_name": ["Example P"],
            "initials": ["P"],
            "given_name": ["Professor"],
            "surname": ["Example"],
            "publication_range": ["2010-2020"],
            "name_variants": ["[]"],
            "subject_areas": ["[]"],
            "person_title": ["Prof."],
            "university_name": ["University of Vienna"],
        }
    )
    articles = pd.DataFrame(
        {
            "eid": ["paper-1", "paper-2", "paper-3"],
            "subtype": ["ar", "cp", "ar"],
            "author_ids": ["1001", "1001", "1001"],
            "author_afids": ["60025988", "9001", "9002"],
            "cover_date": ["2010-01-01", "2020-01-01", "2021-01-01"],
            "affiliation_country": ["Austria", "Austria", "Austria"],
        }
    )
    affiliations = gpd.GeoDataFrame(
        {
            "affiliation_id": [60025988, 9001, 9002],
            "affiliation_id_parent": pd.Series([pd.NA] * 3, dtype="Int64"),
            "preferred_name": ["University of Vienna", "Example University", "Fictional Institute"],
            "type": ["education"] * 3,
            "address_part": ["Universitätsring 1", "Example Road 1", None],
            "city": ["Vienna", "Berlin", "Graz"],
            "country": ["Austria", None, "Australia"],
            "country_code": ["AT", "DEU", "AU"],
        },
        geometry=[Point(0, 0), None, None],
        crs="EPSG:4326",
    )
    frames = {
        author_path: authors,
        metadata_path: metadata,
        article_path: articles,
    }
    monkeypatch.setattr(
        "acib.mobility.input._read_mobility_dataframe",
        lambda path, **_kwargs: frames[path].copy(),
    )
    affiliations.to_file(affiliation_path, driver="GPKG")

    output_dir = tmp_path / "mobility-output"
    outputs = MobilityOutputs(directory=output_dir)
    config = MobilityConfig(
        authors=author_path,
        researcher_metadata=metadata_path,
        article_author=article_path,
        affiliations=affiliation_path,
        outputs=outputs,
        enable_university_affiliation_inbreeding_detection=True,
        enable_coaffiliated_professor_merge=True,
        first_affiliation_publication_count=1,
        inbreeding_detection_method=inbreeding_method,
        max_workers=1,
    )

    inputs = load_mobility_inputs(config)
    result = compute_mobility(inputs, config)
    assert not output_dir.exists()
    assert len(result.author_affiliations) > 0
    assert len(result.author_summary) > 0
    assert len(result.author_articles) > 0

    run_mobility(config)

    assert all(path.is_file() for path in outputs.all_paths())
    assert not (output_dir / "professor_author_profiles.csv").exists()
    assert not (output_dir / "author_affiliations_unique.csv").exists()
    for frame, path in zip(
        (
            result.author_affiliations,
            result.author_summary,
            result.author_articles,
        ),
        outputs.all_paths(),
        strict=True,
    ):
        assert path.read_text(encoding="utf-8") == frame.to_csv(index=False)
    summary = pd.read_csv(outputs.author_inbreeding_proxy)
    assert summary.loc[0, "sc_id"] == 1
    assert summary.loc[0, "title"] == "Full Prof."
    assert summary.loc[0, "median_coauthors_per_publication"] == 0.0
    assert summary.loc[0, "n_away_years_abroad_period"] == 0
    assert summary.loc[0, "n_away_years_domestic_period"] == 2
    assert summary.loc[0, "n_away_years"] == 2
    assert summary.loc[0, "n_author_away_years_abroad"] == 1
    assert summary.loc[0, "n_author_away_years_abroad_period"] == 1
    assert summary.loc[0, "n_author_away_years_domestic"] == 0
    assert summary.loc[0, "n_author_away_years_domestic_period"] == 0
    assert summary.loc[0, "publication_history_years"] == 11
    for path in outputs.all_paths():
        columns = pd.read_csv(path, nrows=0).columns
        assert not {"country_code", "_resolved_affiliation_iso3"} & set(columns)
    history = pd.read_csv(outputs.author_affiliations).set_index("affiliation_id")
    assert history.loc[9002, "country"] == "Australia"
    assert history.loc[9002, "city"] == "Graz"
    assert pd.api.types.is_integer_dtype(summary["n_away_years_abroad_period"])
    assert summary["n_away_years_abroad_period"].ge(0).all()
    assert pd.api.types.is_integer_dtype(summary["n_away_years_domestic_period"])
    assert summary["n_away_years_domestic_period"].ge(0).all()
    expected_method = (
        "institution_publication_share"
        if inbreeding_method == "institution_publication_share"
        else "university_first_publication_affiliation"
    )
    assert summary.loc[0, "inbreeding_detection_method"] == expected_method
