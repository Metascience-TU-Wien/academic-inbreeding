# Copyright © 2026 TU Wien

"""End-to-end coverage for the configured name-disambiguation workflow."""

import json
from ast import literal_eval
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest

from acib.constants import AUTHOR_ID, RESEARCHER_ID, SURNAME_PREFERRED
from acib.name_disambiguation.cli import main as disambiguation_main
from acib.name_disambiguation.config import (
    NameDisambiguationConfig,
    NameDisambiguationOutputs,
)
from acib.name_disambiguation.constants import (
    DECISION_LABEL,
    DISAMBIGUATED_CLUSTER_ID,
    SHORTENED_PRIMARY_SURNAME_LABEL,
    SUBJECT_AREA_OVERLAP_LABEL,
)
from acib.name_disambiguation.input.loading import prepare_name_disambiguation_inputs
from acib.name_disambiguation.output.writing import save_name_disambiguation_results
from acib.name_disambiguation.workflow import (
    compute_name_disambiguation,
    run_name_disambiguation,
)
from acib.name_matching.config import PROJECT_ROOT
from acib.pipeline.config import (
    load_name_disambiguation_config,
    load_name_matching_config,
)


def test_cli_resolves_nested_history_from_configured_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Collapse known aliases, but retain a candidate claimed by two profiles."""
    matching_dir = tmp_path / "matching"
    output_dir = tmp_path / "disambiguation"
    candidate_path = tmp_path / "candidates.csv"
    article_path = tmp_path / "articles.csv"
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        f"""
[data]
researcher_file_path = "data/test/synthetic/researchers.csv"
candidate_authors_file = "{candidate_path.as_posix()}"
article_author_file_path = "{article_path.as_posix()}"
article_reference_file_path = "data/test/synthetic/article_references.csv"

[name_matching.outputs]
directory = "{matching_dir.as_posix()}"

[name_disambiguation]
enable_reporting = false

[name_disambiguation.outputs]
directory = "{output_dir.as_posix()}"
""",
        encoding="utf-8",
    )
    matching_artifact = load_name_matching_config(config_path).outputs.resolved_researchers
    matching_artifact.parent.mkdir()
    pd.DataFrame(
        [
            {
                "sc_id": sc_id,
                "author_id": author_id,
                "researcher_name": researcher,
                "person_title": "Prof.",
                "priority": 1,
                "eid": f"fictional-profile-{author_id}",
                "name": name,
                "author_name": name,
                "surname": name.split(", ")[0],
                "given_name": name.split(", ")[1],
                "indexed_name": name,
                "initials": "R",
                "publication_range": "[2020, 2024]",
                "name_variants": "[]",
                "subject_areas": "[]",
                "organization": "Wirtschaft",
                "historical_identifier": "[4999]" if author_id == 4103 else "",
            }
            for sc_id, author_id, name, researcher in (
                (1, 4101, "Zelmere, R.", "Zelmere, Rinola"),
                (1, 4103, "Zelmere, Rinola", "Zelmere, Rinola"),
                (2, 4101, "Zelmere, R.", "Zelmere, Rinola"),
                (3, 4201, "Drevane, Riona", "Drevane, Riona"),
                (4, 4103, "Zelmere, Rinola", "Zelmere, Rinola"),
            )
        ]
    ).to_csv(matching_artifact, index=False)
    pd.DataFrame(
        [
            (4102, "Zelmere, R.", "[[4101]]"),
            (4103, "Zelmere, Rinola", "[[4102], [4099]]"),
            (4202, "Drevane, Riona", "[[4201]]"),
            (4203, "Drevane, Rhissan", "[[4201]]"),
        ],
        columns=["author_id", "name", "historical_identifier"],
    ).assign(
        eid="fictional-active-profile",
        indexed_name="Zelmere R.",
        initials="R",
        publication_range="[2020, 2024]",
        name_variants="[]",
        subject_areas="[]",
        affiliation_id=601,
        current_affiliation=True,
    ).to_csv(
        candidate_path, index=False
    )
    pd.DataFrame(
        {
            "eid": ["fictional-article", "fictional-other"],
            "author_ids": ["4101", "4201"],
            "subject_areas": '[{"code":1400}]',
        }
    ).to_csv(article_path, index=False)
    original_matches = matching_artifact.read_bytes()
    original_candidates = candidate_path.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["disambiguate-author-names", "--config", str(config_path)])

    disambiguation_main()

    config = load_name_disambiguation_config(config_path)
    assert config.matching_output == matching_artifact
    assert config.candidate_authors_file == candidate_path
    assert config.article_reference_file_path == (
        PROJECT_ROOT / "data/test/synthetic/article_references.csv"
    )
    assert all(path.is_file() for path in config.outputs.all_paths())
    selected = pd.read_csv(config.outputs.final_author_selection).set_index("sc_id")
    clusters = pd.read_csv(config.outputs.clusters).set_index("sc_id")
    assert selected["selected_author_ids"].map(literal_eval).to_dict() == {
        1: ["4103"],
        2: ["4103"],
        3: ["4201"],
        4: ["4103"],
    }
    assert selected["selected_history"].map(literal_eval).to_dict() == {
        1: {"4103": [4099, 4101, 4102]},
        2: {"4103": [4099, 4101, 4102]},
        3: {},
        4: {"4103": [4099, 4101, 4102]},
    }
    assert clusters.loc[2, "name"] == "Zelmere, Rinola"
    assert selected.loc[2, "researcher_name"] == "Zelmere, Rinola"
    scores = pd.read_csv(config.outputs.final_author_selection_scores).set_index("sc_id")
    assert scores["selection_plausibility"].to_dict() == dict.fromkeys([1, 2, 3, 4], "eligible")
    assert scores["broad_publication_match_count"].to_dict() == dict.fromkeys([1, 2, 3, 4], 1)
    assert pd.read_csv(config.outputs.pair_decisions).empty
    assert matching_artifact.read_bytes() == original_matches
    assert candidate_path.read_bytes() == original_candidates


def test_workflow_reads_matcher_and_publication_inputs_and_writes_all_outputs(
    tmp_path: Path,
) -> None:
    """Run the stage from small CSVs through all six configured artifacts.

    :param tmp_path: Isolated temporary workspace supplied by pytest.
    """
    matching_path = tmp_path / "matching.csv"
    article_path = tmp_path / "article_authors.csv"
    reference_path = tmp_path / "references.csv"
    candidate_path = tmp_path / "candidates.csv"
    affiliation_path = tmp_path / "affiliations.gpkg"
    output_directory = tmp_path / "outputs"

    pd.DataFrame(
        [
            {
                RESEARCHER_ID: 1,
                "author_id": author_id,
                "priority": 1,
                "eid": eid,
                "researcher_name": "Pfüren, Thomas",
                "author_name": f"{surname}, Thomas",
                "name": f"{surname}, Thomas",
                "surname": surname,
                "given_name": "Thomas",
                "indexed_name": "Pfüren T",
                "initials": "T",
                "publication_range": "{2020,2024}",
                "name_variants": "[]",
                "subject_areas": '[{"area":"Software","code":1712}]',
                "orcid": "0000-0001-2345-6789",
                "person_email": "researcher@example.org",
                "inferred_asjc_codes": "[]",
                "organization": "Wirtschaft",
                "affiliation_id": 60018163,
                "affiliation_id_parent": parent_id,
                "person_title": "Prof.",
                "university_name": "TU Wien",
                "affiliation_ids_current": "[60018163]",
            }
            for author_id, eid, parent_id, surname in (
                (10, "P1", 60018163, "Pfüren-Nelvark"),
                (20, "P2", pd.NA, "Pfüren"),
            )
        ]
    ).to_csv(matching_path, index=False)
    pd.DataFrame(
        [
            {
                "eid": "P1",
                "author_ids": "10;30",
                "author_afids": ";101-103",
                "subject_areas": '[{"code":1400}]',
                "affiliation_city": "Wien;Berlin",
                "affiliation_country": "Österreich;DEU",
            },
            {
                "eid": "P2",
                "author_ids": "20;40",
                "author_afids": ";102-104",
                "subject_areas": "[]",
                "affiliation_city": "Vienna",
                "affiliation_country": "AT",
            },
        ]
    ).to_csv(article_path, index=False)
    pd.DataFrame(columns=["citing_eid", "cited_eid"]).to_csv(reference_path, index=False)
    pd.DataFrame(
        {
            "author_id": [10, 20, 20],
            "affiliation_id": [101, 102, 999],
            "affiliation_id_parent": [60018163, 60018163, 60018163],
            "current_affiliation": [True, False, True],
        }
    ).to_csv(candidate_path, index=False, encoding="utf-16")
    gpd.GeoDataFrame(
        {
            "affiliation_id": [101, 102, 103, 104, 60018163],
            "city": ["Wien", "Vienna", "München", "Munich", "Graz"],
            "country": ["Österreich", "AT", "DEU", "Germany", "AUT"],
        },
        geometry=gpd.points_from_xy(
            [16.37, 16.37, 11.58, 11.58, 15.44], [48.2, 48.2, 48.1, 48.1, 47.1]
        ),
        crs="EPSG:4326",
    ).to_file(affiliation_path, driver="GPKG")

    outputs = NameDisambiguationOutputs(directory=output_directory)
    config = NameDisambiguationConfig(
        matching_output=matching_path,
        article_author_file_path=article_path,
        article_reference_file_path=reference_path,
        outputs=outputs,
        enable_reporting=False,
        candidate_authors_file=candidate_path,
        author_affiliations_file_path=affiliation_path,
        candidate_authors_encoding="utf-16",
    )

    selections = run_name_disambiguation(config)

    assert selections["status"].tolist() == ["assigned_single_cluster"]
    pair_decisions = pd.read_csv(outputs.pair_decisions)
    clusters = pd.read_csv(outputs.clusters)
    assert pair_decisions[DECISION_LABEL].tolist() == ["same_author"]
    components = literal_eval(pair_decisions.iloc[0]["components"])
    component_labels = {component["label"] for component in components}
    assert "email_exact" not in component_labels
    assert "orcid_match" not in component_labels
    subject_components = [
        item for item in components if item["label"] == SUBJECT_AREA_OVERLAP_LABEL
    ]
    assert len(subject_components) == 1
    assert subject_components[0]["weight"] == 3.0
    assert "1712 (Software)" in subject_components[0]["reason"]
    assert "1700 (General Computer Science)" in subject_components[0]["reason"]
    report = json.loads(outputs.report_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert subject_components[0] in json.loads(report["report"])["pairs"][0]["components"]
    address_component = next(
        item for item in components if item["label"] == "publication_address_match"
    )
    assert address_component["weight"] == 2.0
    assert address_component["reason"].endswith("munich / DEU")
    direct_component = next(item for item in components if item["label"] == "author_address_match")
    assert direct_component["weight"] == 0.0
    assert direct_component["reason"].endswith("vienna / AUT")
    report_components = json.loads(report["report"])["pairs"][0]["components"]
    assert address_component in report_components
    assert direct_component in report_components
    surname_penalty = next(
        item for item in components if item["label"] == SHORTENED_PRIMARY_SURNAME_LABEL
    )
    assert surname_penalty["weight"] == -3.0
    assert "'pfuren' contains only part of 'pfuren nelvark'" in surname_penalty["reason"]
    assert "matcher-derived names" in surname_penalty["reason"]
    assert surname_penalty in report_components
    text_report = outputs.report_txt.read_text(encoding="utf-8")
    assert "+3.00 subject_area_overlap:" in text_report
    assert "+2.00 publication_address_match:" in text_report
    assert "+0.00 author_address_match:" in text_report
    assert f"-3.00 {SHORTENED_PRIMARY_SURNAME_LABEL}:" in text_report
    assert "vienna / AUT" in text_report
    assert "munich / DEU" in text_report
    assert selections.iloc[0]["inferred_asjc_codes"] == [1400]
    assert clusters[DISAMBIGUATED_CLUSTER_ID].nunique() == 1
    assert clusters[AUTHOR_ID].astype(str).tolist() == ["20", "10"]
    assert all(path.is_file() and path.stat().st_size > 0 for path in outputs.all_paths())


@pytest.mark.parametrize(
    ("repeated_surname", "expected_weight"),
    [("TERVON", 0.0), (None, 0.0), ("Other", -3.0)],
)
def test_workflow_uses_original_structured_names_without_a_geopackage(
    tmp_path: Path,
    repeated_surname: str | None,
    expected_weight: float,
) -> None:
    """Ignore display names when agreeing source rows provide structured surnames."""
    matching_path = tmp_path / "matching.csv"
    candidate_path = tmp_path / "candidates.csv"
    article_path = tmp_path / "articles.csv"
    reference_path = tmp_path / "references.csv"
    pd.DataFrame(
        {
            RESEARCHER_ID: [1, 1],
            AUTHOR_ID: [10, 20],
            "priority": [1, 2],
            "eid": ["E1", "E2"],
            "researcher_name": "Tervon, Nora",
            "author_name": ["Tervon-Vasnek, Nora", "Tervon, Nora"],
            "name": ["Tervon-Vasnek, Nora", "Tervon, Nora"],
            "surname": ["Tervon-Vasnek", "Tervon"],
            "given_name": ["Nora", "Nora"],
            "indexed_name": "Tervon N",
            "initials": "N",
            "publication_range": "{2010,2019}",
            "name_variants": "[]",
            "subject_areas": "[]",
        }
    ).to_csv(matching_path, index=False)
    original_matches = matching_path.read_bytes()
    pd.DataFrame(
        {
            AUTHOR_ID: [10, 10, 20],
            "name": ["Tervon-Vasnek, Nora", "Vasnek-Tervon, Nora", "Tervon, Nora"],
            "surname": ["Tervon", repeated_surname, "Tervon"],
            "given_name": ["Nora", "Nora", "Nora"],
        }
    ).to_csv(candidate_path, index=False)
    pd.DataFrame({"eid": ["A", "B"], "author_ids": ["10;30", "20;40"]}).to_csv(
        article_path, index=False
    )
    pd.DataFrame(columns=["citing_eid", "cited_eid"]).to_csv(reference_path, index=False)
    outputs = NameDisambiguationOutputs(tmp_path / "outputs")
    config = NameDisambiguationConfig(
        matching_output=matching_path,
        article_author_file_path=article_path,
        article_reference_file_path=reference_path,
        outputs=outputs,
        enable_reporting=False,
        candidate_authors_file=candidate_path,
    )

    run_name_disambiguation(config)

    decisions = pd.read_csv(outputs.pair_decisions)
    assert decisions.loc[0, "left_canonical_surname"] == "tervon vasnek"
    components = literal_eval(decisions.loc[0, "components"])
    entry = next(c for c in components if c["label"] == SHORTENED_PRIMARY_SURNAME_LABEL)
    assert entry["weight"] == expected_weight
    source = (
        "identical original structured Scopus surname"
        if expected_weight == 0
        else ("matcher-derived")
    )
    assert source in entry["reason"]
    assert source in outputs.report_txt.read_text(encoding="utf-8")
    report = json.loads(outputs.report_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert entry in json.loads(report["report"])["pairs"][0]["components"]
    assert matching_path.read_bytes() == original_matches


def test_workflow_uses_preferred_surnames_only_from_the_matching_artifact(
    tmp_path: Path,
) -> None:
    """Keep the upstream file intact and explain the new penalty in all pair reports."""
    matching = tmp_path / "matching.csv"
    articles = tmp_path / "articles.csv"
    references = tmp_path / "references.csv"
    candidates = tmp_path / "candidates.csv"
    rows = pd.DataFrame(
        {
            RESEARCHER_ID: [1, 1],
            AUTHOR_ID: [101, 102],
            "priority": [1, 1],
            "eid": ["fictional-profile-a", "fictional-profile-b"],
            "researcher_name": "Farnvick Merrow, Tavian",
            "name": "Farnvick, Tavian",
            "author_name": "Farnvick, Tavian",
            "surname": "Farnvick",
            "given_name": "Tavian",
            "indexed_name": "Farnvick T.",
            "initials": "T.",
            "publication_range": "[2020,2024]",
            "name_variants": "[]",
            "subject_areas": "[]",
            "affiliation_ids_current": "[901]",
        }
    )
    pd.DataFrame({AUTHOR_ID: [101, 102], "surname": ["Farnvick", "Farnvick"]}).to_csv(
        candidates, index=False
    )
    pd.DataFrame({"eid": ["fictional-a", "fictional-b"], "author_ids": ["101", "102"]}).to_csv(
        articles, index=False
    )
    pd.DataFrame(columns=["citing_eid", "cited_eid"]).to_csv(references, index=False)
    scores = {}
    for mode in ("legacy", "preferred"):
        artifact = rows.copy()
        if mode == "preferred":
            artifact[SURNAME_PREFERRED] = ["Farnvick-Merrow", "Farnvick"]
        artifact.to_csv(matching, index=False)
        original = matching.read_bytes()
        outputs = NameDisambiguationOutputs(tmp_path / mode)
        config = NameDisambiguationConfig(
            matching_output=matching,
            article_author_file_path=articles,
            article_reference_file_path=references,
            candidate_authors_file=candidates,
            outputs=outputs,
            enable_reporting=False,
        )
        run_name_disambiguation(config)
        assert matching.read_bytes() == original
        assert all(path.is_file() for path in outputs.all_paths())
        pair = pd.read_csv(outputs.pair_decisions).iloc[0]
        scores[mode] = pair["raw_score"]
        items = {c["label"]: c for c in literal_eval(pair["components"])}
        if mode == "legacy":
            assert SHORTENED_PRIMARY_SURNAME_LABEL not in items
            assert "surname_exact" in items
        else:
            assert "surname_exact" not in items
            assert items["surname_variant_exact"]["weight"] == 0.0
            penalty = items[SHORTENED_PRIMARY_SURNAME_LABEL]
            assert penalty["weight"] == -3.0
            assert "preferred Scopus surnames" in penalty["reason"]
            assert penalty["reason"] in outputs.report_txt.read_text(encoding="utf-8")
            report = json.loads(outputs.report_jsonl.read_text(encoding="utf-8").splitlines()[0])
            assert penalty in json.loads(report["report"])["pairs"][0]["components"]
    assert scores["preferred"] == scores["legacy"] - 3.0


@pytest.mark.parametrize(
    ("left_orcids", "right_orcid", "weight"),
    [
        ([" 0000-0000-0000-000x ", "0000-0000-0000-000X"], "0000-0000-0000-000X", 100.0),
        (["0000-0000-0000-000X"], "0000-0000-0000-0001", -100.0),
        (["0000-0000-0000-000X"], None, 0.0),
        ([None], "0000-0000-0000-000X", 0.0),
        ([None], None, 0.0),
        (["not-an-id"], "0000-0000-0000-000X", 0.0),
        (["0000-0000-0000-000X", "0000-0000-0000-0001"], "0000-0000-0000-000X", 0.0),
    ],
    ids=["equal", "different", "left-only", "right-only", "both-missing", "invalid", "ambiguous"],
)
def test_workflow_scores_candidate_orcids_without_using_staff_orcids(
    tmp_path: Path, left_orcids: list[str | None], right_orcid: str | None, weight: float
) -> None:
    """Use only candidate identifiers and prevent indirect merging across a conflict.

    :param tmp_path: Isolated temporary workspace.
    :param left_orcids: Synthetic source values across rows for the first profile.
    :param right_orcid: Synthetic source value for the second profile.
    :param weight: Expected contribution of candidate ORCID evidence.
    """
    matching_path = tmp_path / "matching.csv"
    candidate_path = tmp_path / "candidates.csv"
    article_path = tmp_path / "articles.csv"
    reference_path = tmp_path / "references.csv"
    pd.DataFrame(
        {
            RESEARCHER_ID: 1,
            AUTHOR_ID: [10, 20, 30],
            "priority": 1,
            "eid": ["P1", "P2", "P3"],
            "researcher_name": "Velkort, Nora",
            "author_name": "Velkort, Nora",
            "name": "Velkort, Nora",
            "surname": "Velkort",
            "given_name": "Nora",
            "indexed_name": "Velkort N",
            "initials": "N",
            "publication_range": "{2020,2024}",
            "name_variants": "[]",
            "subject_areas": "[]",
            "affiliation_ids_current": "[9001]",
            "orcid": "0000-0000-0000-0002",
        }
    ).to_csv(matching_path, index=False)
    original_matches = matching_path.read_bytes()
    pd.DataFrame(
        {
            AUTHOR_ID: [10] * len(left_orcids) + [20, 30],
            "orcid": [*left_orcids, right_orcid, None],
        }
    ).to_csv(candidate_path, index=False, encoding="utf-16")
    pd.DataFrame({"eid": ["P1", "P2", "P3"], "author_ids": ["10", "20", "30"]}).to_csv(
        article_path, index=False
    )
    pd.DataFrame(columns=["citing_eid", "cited_eid"]).to_csv(reference_path, index=False)
    outputs = NameDisambiguationOutputs(tmp_path / "outputs")
    config = NameDisambiguationConfig(
        matching_output=matching_path,
        article_author_file_path=article_path,
        article_reference_file_path=reference_path,
        outputs=outputs,
        enable_reporting=False,
        candidate_authors_file=candidate_path,
        candidate_authors_encoding="utf-16",
    )

    run_name_disambiguation(config)

    decisions = pd.read_csv(outputs.pair_decisions)
    assert len(decisions) == 3
    for decision in decisions.itertuples(index=False):
        pair = {decision.left_author_id, decision.right_author_id}
        orcid_components = {
            c["label"]: c["weight"]
            for c in literal_eval(decision.components)
            if c["label"].startswith("orcid_")
        }
        if pair == {10, 20} and weight:
            label = "orcid_match" if weight > 0 else "orcid_conflict"
            assert orcid_components == {label: weight}
            assert decision.label == ("same_author" if weight > 0 else "distinct")
            assert label in outputs.report_txt.read_text(encoding="utf-8")
        else:
            assert orcid_components == {}
            assert decision.label == "same_author"

    clusters = pd.read_csv(outputs.clusters).set_index(AUTHOR_ID)
    assert (clusters.loc[10, "cluster_id"] == clusters.loc[20, "cluster_id"]) == (weight >= 0)
    assert "0000-0000-0000-0002" not in clusters["orcid"].values
    assert matching_path.read_bytes() == original_matches


@pytest.mark.parametrize("workers", [1, 2])
def test_workflow_propagates_weighted_asjc_configuration(tmp_path: Path, workers: int) -> None:
    """Apply the configured publication gate and merge threshold in each worker."""
    matched = pd.DataFrame(
        [
            {
                RESEARCHER_ID: staff_id,
                AUTHOR_ID: author_id,
                "priority": 1,
                "eid": f"P{author_id}-0",
                "researcher_name": "Varnelis, Aelira",
                "author_name": "Varnelis, Aelira",
                "name": "Varnelis, Aelira",
                "surname": "Varnelis",
                "given_name": "Aelira",
                "indexed_name": "Varnelis A",
                "initials": "A",
                "publication_range": "{2020,2024}",
                "name_variants": "[]",
                "subject_areas": '[{"code": 3312}]',
                "affiliation_ids_current": "[990000099]",
            }
            for staff_id, authors in [(901, (990000011, 990000012)), (902, (990000013, 990000014))]
            for author_id in authors
        ]
    )
    articles = pd.DataFrame(
        [
            {
                "eid": f"P{author_id}-{i}",
                "author_ids": str(author_id),
                "subject_areas": '[{"code": 1202}]' if i == 0 else "[]",
            }
            for author_id in matched[AUTHOR_ID]
            for i in range(2)
        ]
    )
    inputs = prepare_name_disambiguation_inputs(
        matched, articles, pd.DataFrame(columns=["citing_eid", "cited_eid"])
    )
    config = NameDisambiguationConfig(
        matching_output=tmp_path / "matching.csv",
        article_author_file_path=tmp_path / "articles.csv",
        article_reference_file_path=tmp_path / "references.csv",
        outputs=NameDisambiguationOutputs(directory=tmp_path / "outputs"),
        max_workers=workers,
        weighted_asjc_min_publications=2,
        weighted_asjc_merge_threshold=20.0,
    )

    result = compute_name_disambiguation(inputs, config)

    assert result.pair_decisions[DECISION_LABEL].tolist() == ["possible_same_author"] * 2
    assert result.clusters.groupby(RESEARCHER_ID)[DISAMBIGUATED_CLUSTER_ID].nunique().tolist() == [
        2,
        2,
    ]
    for components in result.pair_decisions["components"]:
        assert [c["weight"] for c in components if c["label"] == SUBJECT_AREA_OVERLAP_LABEL] == [
            1.5
        ]


def test_workflow_exports_preferred_specific_publication_selection(tmp_path: Path) -> None:
    """Keep distinct clusters while exporting the specific-evidence selection.

    :param tmp_path: Isolated location for generated artifacts.
    """
    matched = pd.DataFrame(
        [
            {
                RESEARCHER_ID: 1,
                AUTHOR_ID: author_id,
                "priority": 1,
                "eid": f"profile-{author_id}",
                "researcher_name": "Aldrevik, Tamira",
                "author_name": "Aldrevik, Tamira",
                "name": "Aldrevik, Tamira",
                "surname": "Aldrevik",
                "given_name": "Tamira",
                "indexed_name": "Aldrevik T.",
                "initials": "T",
                "publication_range": "[2020, 2024]",
                "name_variants": "[]",
                "subject_areas": '[{"code":1300}]',
                "affiliation_ids_current": "[60011394]",
                "university_name": "MEDUNI Wien",
                "organization": "Institut für Physiologie",
            }
            for author_id in (11, 22)
        ]
    )
    articles = pd.DataFrame(
        {
            "eid": [f"fictional-{i}" for i in range(6)],
            "author_ids": ["11"] * 3 + ["22"] * 3,
            "subject_areas": ['[{"code":1314}]'] * 3 + ['[{"code":1300}]'] * 3,
        }
    )
    inputs = prepare_name_disambiguation_inputs(
        matched, articles, pd.DataFrame(columns=["citing_eid", "cited_eid"])
    )
    config = NameDisambiguationConfig(
        matching_output=tmp_path / "matching.csv",
        article_author_file_path=tmp_path / "articles.csv",
        article_reference_file_path=tmp_path / "references.csv",
        outputs=NameDisambiguationOutputs(directory=tmp_path / "outputs"),
        max_workers=1,
        same_author_score_threshold=30.0,
    )

    result = compute_name_disambiguation(inputs, config)
    save_name_disambiguation_results(result, config)

    assert result.clusters[DISAMBIGUATED_CLUSTER_ID].nunique() == 2
    final = pd.read_csv(config.outputs.final_author_selection).iloc[0]
    assert literal_eval(final["selected_author_ids"]) == ["11"]
    assert final["status"] == "assigned_by_article_asjc"
    assert "exact specific staff ASJC" in final["reason"]
    scores = pd.read_csv(config.outputs.final_author_selection_scores).set_index("author_ids")
    assert scores["selection_plausibility"].to_dict() == {
        "['11']": "eligible",
        "['22']": "eligible",
    }
    assert scores["specific_publication_match_count"].to_dict() == {"['11']": 3, "['22']": 0}
    assert scores["broad_publication_match_count"].to_dict() == {"['11']": 3, "['22']": 3}


def test_compute_from_memory_does_not_persist_until_explicit_save(tmp_path: Path) -> None:
    """Compute from supplied frames without requiring generated input artifacts.

    :param tmp_path: Isolated temporary workspace supplied by pytest.
    """
    matched_researchers = pd.DataFrame(
        [
            {
                RESEARCHER_ID: 1,
                AUTHOR_ID: author_id,
                "priority": 1,
                "eid": eid,
                "researcher_name": "Mürvane, Tarven",
                "author_name": "Mürvane, Tarven",
                "name": "Mürvane, Tarven",
                "surname": "Mürvane",
                "given_name": "Tarven",
                "indexed_name": "Mürvane T",
                "initials": "T",
                "publication_range": "{2020,2024}",
                "name_variants": "[]",
                "subject_areas": '[{"area":"Software","code":1712}]',
                "affiliation_id": 60018163,
                "affiliation_ids_current": "[60018163]",
                "affiliation_id_parent": parent_id,
                "person_title": "Prof.",
                "university_name": "TU Wien",
            }
            for author_id, eid, parent_id in (
                (10, "P1", 60018163),
                (20, "P2", pd.NA),
            )
        ]
    )
    article_authors = pd.DataFrame(
        [
            {"eid": "P1", "author_ids": "10", "subject_areas": "[]"},
            {"eid": "P2", "author_ids": "20", "subject_areas": "[]"},
        ]
    )
    article_references = pd.DataFrame(columns=["citing_eid", "cited_eid"])
    inputs = prepare_name_disambiguation_inputs(
        matched_researchers,
        article_authors,
        article_references,
    )
    output_directory = tmp_path / "outputs"
    outputs = NameDisambiguationOutputs(directory=output_directory)
    config = NameDisambiguationConfig(
        matching_output=tmp_path / "matching-artifact-not-required.csv",
        article_author_file_path=tmp_path / "article-file-not-required.csv",
        article_reference_file_path=tmp_path / "reference-file-not-required.csv",
        outputs=outputs,
        enable_reporting=False,
        require_staff_asjc=False,
    )

    result = compute_name_disambiguation(inputs, config)

    assert result.final_author_selection["status"].tolist() == ["assigned_single_cluster"]
    assert result.pair_decisions[DECISION_LABEL].tolist() == ["same_author"]
    assert result.clusters[DISAMBIGUATED_CLUSTER_ID].nunique() == 1
    assert len(result.final_author_selection_scores) == 1
    assert not output_directory.exists()

    save_name_disambiguation_results(result, config)

    assert all(path.is_file() and path.stat().st_size > 0 for path in outputs.all_paths())
    persisted_decisions = pd.read_csv(outputs.pair_decisions)
    persisted_selections = pd.read_csv(outputs.final_author_selection)
    assert (
        persisted_decisions[DECISION_LABEL].tolist()
        == result.pair_decisions[DECISION_LABEL].tolist()
    )
    assert (
        persisted_selections["status"].tolist() == result.final_author_selection["status"].tolist()
    )


def test_explicit_cli_builds_missing_matcher_and_reuses_existing_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invoke disambiguation from another directory with real synthetic inputs.

    :param tmp_path: Isolated location for the configuration and generated files.
    :param monkeypatch: Restores the working directory and command arguments.
    """
    config_path = tmp_path / "pipeline.toml"
    contents = (PROJECT_ROOT / "config/pipeline_synthetic.toml").read_text(encoding="utf-8")
    for stage in ("name_matching", "name_disambiguation", "mobility"):
        contents = contents.replace(
            f'"data/output/synthetic/{stage}"', f'"{(tmp_path / stage).as_posix()}"'
        )
    config_path.write_text(contents, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    args = ["acib-name-disambiguation", "--config", str(config_path)]
    monkeypatch.setattr("sys.argv", args)
    matching = load_name_matching_config(config_path)
    disambiguation = load_name_disambiguation_config(config_path)
    matcher_artifact = matching.outputs.resolved_researchers
    assert disambiguation.matching_output == matcher_artifact
    assert disambiguation.article_author_file_path == (
        PROJECT_ROOT / "data/test/synthetic/article_authors.csv"
    )
    assert disambiguation.author_affiliations_file_path == (
        PROJECT_ROOT / "data/test/synthetic/author_affiliations.gpkg"
    )
    assert disambiguation.candidate_authors_file == matching.candidate_authors_file
    assert disambiguation.candidate_authors_encoding == matching.encoding
    assert not matcher_artifact.exists()
    assert not disambiguation.outputs.directory.exists()

    disambiguation_main()

    assert matcher_artifact.is_file()
    assert all(path.is_file() for path in disambiguation.outputs.all_paths())
    assert not (tmp_path / "mobility").exists()
    original_timestamp = matcher_artifact.stat().st_mtime_ns
    original_matches = matcher_artifact.read_bytes()

    monkeypatch.setattr("sys.argv", [*args, "--overwrite"])
    disambiguation_main()

    assert matcher_artifact.stat().st_mtime_ns == original_timestamp
    assert matcher_artifact.read_bytes() == original_matches

    # Presence is not validity: the existing producer artifact must be validated, not rebuilt.
    matcher_artifact.write_text("invalid_column\nvalue\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid name-matching upstream artifact"):
        disambiguation_main()
    assert matcher_artifact.read_text(encoding="utf-8") == "invalid_column\nvalue\n"

    # Missing external evidence must fail before the absent producer can run.
    matcher_artifact.unlink()
    config_path.write_text(
        contents.replace(
            "data/test/synthetic/article_authors.csv", (tmp_path / "missing.csv").as_posix()
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="article_author_file_path"):
        disambiguation_main()
    assert not matcher_artifact.exists()

    assert matching.candidate_authors_file.is_relative_to(PROJECT_ROOT)
    contents_without_geopackage = "\n".join(
        line
        for line in contents.splitlines()
        if not line.startswith("author_affiliations_file_path")
    )
    config_path.write_text(
        contents_without_geopackage.replace(
            matching.candidate_authors_file.relative_to(PROJECT_ROOT).as_posix(),
            (tmp_path / "missing-candidates.csv").as_posix(),
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="candidate_authors_file"):
        disambiguation_main()
    assert not matcher_artifact.exists()

    invalid_geopackage = tmp_path / "lookup.gpkg"
    config_path.write_text(
        contents.replace(
            "data/test/synthetic/author_affiliations.gpkg", invalid_geopackage.as_posix()
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="author_affiliations_file_path"):
        disambiguation_main()
    assert not matcher_artifact.exists()
    invalid_geopackage.write_text("not a GeoPackage", encoding="utf-8")
    matcher_artifact.write_bytes(original_matches)
    with pytest.raises(ValueError, match="Invalid author-affiliation GeoPackage"):
        disambiguation_main()
    assert matcher_artifact.read_bytes() == original_matches
