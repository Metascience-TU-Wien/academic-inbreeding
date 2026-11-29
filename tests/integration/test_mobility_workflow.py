# Copyright © 2026 TU Wien

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from acib.mobility.config import MobilityConfig, MobilityOutputs
from acib.mobility.input import load_mobility_inputs
from acib.mobility.workflow import compute_mobility, run_mobility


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
    for path in (author_path, metadata_path, article_path, affiliation_path):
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
            "eid": ["paper-1", "paper-2"],
            "subtype": ["ar", "cp"],
            "author_ids": ["1001", "1001"],
            "author_afids": ["60025988", "9001"],
            "cover_date": ["2010-01-01", "2020-01-01"],
            "affiliation_country": ["Austria", "Austria"],
        }
    )
    affiliations = gpd.GeoDataFrame(
        {
            "affiliation_id": [60025988, 9001],
            "affiliation_id_parent": pd.Series([pd.NA, pd.NA], dtype="Int64"),
            "preferred_name": ["University of Vienna", "Example University"],
            "type": ["education", "education"],
            "address_part": ["Universitätsring 1", "Example Road 1"],
            "city": ["Vienna", "Berlin"],
            "country": ["Austria", "Germany"],
        },
        geometry=[Point(0, 0), Point(1, 1)],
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
    monkeypatch.setattr(
        "acib.mobility.input._read_mobility_geodataframe", lambda _path: affiliations
    )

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
    assert summary.loc[0, "n_away_years_domestic_period"] == 1
    assert summary.loc[0, "n_author_away_years_abroad"] == 1
    assert summary.loc[0, "n_author_away_years_abroad_period"] == 1
    assert summary.loc[0, "n_author_away_years_domestic"] == 0
    assert summary.loc[0, "n_author_away_years_domestic_period"] == 0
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
