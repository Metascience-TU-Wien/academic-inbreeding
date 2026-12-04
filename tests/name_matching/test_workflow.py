# Copyright © 2026 TU Wien

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from acib.constants import (
    AFFILIATION_ID,
    AFFILIATION_ID_PARENT,
    AFFILIATION_IDS_CURRENT,
    AFFILIATION_IDS_CURRENT_PARENT,
    AUTHOR_ID,
)
from acib.name_matching.config import (
    PROJECT_ROOT,
    load_name_matching_config,
)
from acib.name_matching.constants import SCOPUS_ID_MAPPING
from acib.name_matching.workflow import (
    add_inferred_asjc_columns,
    prepare_scopus_author_affiliations,
    split_researchers_with_existing_scopus_ids,
)


def test_split_researchers_with_existing_ids_normalizes_ids_and_priority() -> None:
    researchers = pd.DataFrame(
        [
            {"sc_id": 1, "scopus_author_id": "12345"},
            {"sc_id": 2, "scopus_author_id": ""},
            {"sc_id": 3, "scopus_author_id": 67890.0},
            {"sc_id": 4, "scopus_author_id": pd.NA},
        ]
    )

    to_match, pre_resolved = split_researchers_with_existing_scopus_ids(
        researchers, "scopus_author_id"
    )

    assert to_match["sc_id"].tolist() == [2, 4]
    assert pre_resolved["sc_id"].tolist() == [1, 3]
    assert pre_resolved[AUTHOR_ID].tolist() == ["12345", "67890"]
    assert pre_resolved["priority"].tolist() == [0, 0]
    assert "scopus_author_id" not in pre_resolved


def test_split_without_existing_id_column_keeps_rows() -> None:
    researchers = pd.DataFrame({"sc_id": [1]})

    to_match, pre_resolved = split_researchers_with_existing_scopus_ids(researchers, None)

    pd.testing.assert_frame_equal(to_match, researchers)
    assert pre_resolved.empty


def test_split_rejects_missing_configured_id_column() -> None:
    with pytest.raises(KeyError, match="scopus_author_id"):
        split_researchers_with_existing_scopus_ids(pd.DataFrame({"sc_id": [1]}), "scopus_author_id")


def test_prepare_scopus_author_affiliations_prefers_parent_and_tracks_current_ids() -> None:
    authors = pd.DataFrame(
        [
            {
                "author_id": 10,
                "affiliation_id": 107244059,
                "affiliation_id_parent": 101928095,
                "current_affiliation": True,
            },
            {
                "author_id": 10,
                "affiliation_id": 60025988,
                "affiliation_id_parent": pd.NA,
                "current_affiliation": False,
            },
            {
                "author_id": 20,
                "affiliation_id": 60025988,
                "affiliation_id_parent": pd.NA,
                "current_affiliation": False,
            },
        ]
    )

    result = prepare_scopus_author_affiliations(authors)

    assert result.loc[0, AFFILIATION_ID_PARENT] == 101928095
    assert result.loc[0, AFFILIATION_ID] == 101928095
    assert result.loc[0, "affiliation_ids_current"] == [101928095]
    assert result.loc[2, "affiliation_ids_current"] == []
    assert result.loc[2, "affiliation_id_current"] == -9999


def test_prepare_scopus_author_affiliations_requires_affiliation_id() -> None:
    with pytest.raises(KeyError, match="affiliation_id"):
        prepare_scopus_author_affiliations(pd.DataFrame({AUTHOR_ID: [1]}))


def test_current_parent_ids_preserve_precedence_without_direct_id_fallback() -> None:
    """Include explicit parents on current rows only, in sorted unique order."""
    authors = pd.DataFrame(
        {
            AUTHOR_ID: [10] * 8 + [20],
            AFFILIATION_ID: list(range(401, 410)),
            "current_affiliation": [True] * 7 + [False, True],
            "affiliation_id_parent_chatgpt": [905, None, None, None, None, 905, None, 901, None],
            AFFILIATION_ID_PARENT: [990, 904, None, None, None, None, None, None, None],
            "parent": [991, 991, 903, None, None, None, None, None, None],
            "affiliation_id_parent_splink_chatgpt": [
                992,
                992,
                992,
                902,
                None,
                None,
                None,
                None,
                None,
            ],
            "umbrella_id": [993, 993, 993, 993, 901, None, None, None, None],
        }
    ).convert_dtypes()
    authors.loc[7, "affiliation_id_parent_chatgpt"] = 900

    result = prepare_scopus_author_affiliations(authors)

    assert result.loc[0, AFFILIATION_IDS_CURRENT_PARENT] == [901, 902, 903, 904, 905]
    assert result.loc[0, AFFILIATION_IDS_CURRENT] == [407, 901, 902, 903, 904, 905]
    assert result.loc[8, AFFILIATION_IDS_CURRENT_PARENT] == []
    assert result.loc[8, AFFILIATION_IDS_CURRENT] == [409]


def test_scopus_mapping_contains_expected_university_ids() -> None:
    assert SCOPUS_ID_MAPPING["TU Wien"] == [60018163]


def test_inferred_asjc_maps_organization_instead_of_using_existing_codes() -> None:
    researchers = pd.DataFrame(
        [
            {"sc_id": 1, "organization": "Fakultät Wirtschaft"},
            {
                "sc_id": 2,
                "organization": "Fakultät Wirtschaft",
                "inferred_asjc_codes": "2700",
                "inferred_asjc_labels": "Medicine",
            },
        ]
    )

    result = add_inferred_asjc_columns(researchers)

    assert result.loc[0, "inferred_asjc_codes"] == "1400"
    assert result.loc[0, "inferred_asjc_labels"] == "Business, Management and Accounting"
    assert result.loc[1, "inferred_asjc_codes"] == "1400"
    assert result.loc[1, "inferred_asjc_labels"] == "Business, Management and Accounting"


def test_inferred_asjc_recompute_refreshes_codes_and_labels() -> None:
    researchers = pd.DataFrame(
        {
            "organization": ["Angewandte Pflegewissenschaft", "[]"],
            "inferred_asjc_codes": ["2700,2900,3600", "2700"],
            "inferred_asjc_labels": ["Old subject labels", "Medicine"],
        }
    )
    original = researchers.copy()

    result = add_inferred_asjc_columns(researchers)

    assert result["inferred_asjc_codes"].tolist() == ["2900", ""]
    assert result["inferred_asjc_labels"].tolist() == ["Nursing", ""]
    pd.testing.assert_frame_equal(researchers, original)


@pytest.mark.parametrize(
    ("organization", "expected_codes"),
    [
        ("Applied Life Sciences", "1300,1500,1700,2300,2400,2500"),
        ("Angewandte Pflegewissenschaft", "2900"),
        ("Sozialwissenschaften", "3300"),
        ("Technik", "2200"),
    ],
)
def test_fh_campus_wien_department_asjc_inference(organization: str, expected_codes: str) -> None:
    researcher = pd.DataFrame(
        [
            {
                "sc_id": 1,
                "university_name": "FH Campus Wien",
                "organization": f'[{{"type":"unordered","value":["{organization}"]}}]',
            }
        ]
    )

    result = add_inferred_asjc_columns(researcher)

    assert result.loc[0, "inferred_asjc_codes"] == expected_codes


def test_fh_department_codes_union_and_deduplicate_across_organizations() -> None:
    researcher = pd.DataFrame(
        [
            {
                "sc_id": 1,
                "university_name": "FH Campus Wien",
                "organization": (
                    '[{"type":"unordered","value":["Applied Life Sciences","Technik","Technik"]}]'
                ),
            }
        ]
    )

    result = add_inferred_asjc_columns(researcher)

    assert result.loc[0, "inferred_asjc_codes"] == "1300,1500,1700,2200,2300,2400,2500"


def test_inferred_asjc_uses_each_rows_institution_for_scoped_rules() -> None:
    researchers = pd.DataFrame(
        {
            "organization": ["Institut für Humangenetik"] * 2,
            "university_name": ["MEDUNI Innsbruck", "FH Salzburg"],
        }
    )

    result = add_inferred_asjc_columns(researchers)

    assert result.loc[0, "inferred_asjc_codes"] == "2716"
    assert "2716" not in result.loc[1, "inferred_asjc_codes"].split(",")


def test_fh_department_without_organization_gets_no_asjc_evidence() -> None:
    researcher = pd.DataFrame([{"sc_id": 1, "organization": "[]"}])

    result = add_inferred_asjc_columns(researcher)

    assert result.loc[0, "inferred_asjc_codes"] == ""
    assert result.loc[0, "inferred_asjc_labels"] == ""


def test_name_matching_config_resolves_paths_and_preserves_defaults(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    researcher_path = tmp_path / "researchers.csv"
    authors_path = tmp_path / "authors.csv"
    config_path.write_text(
        "\n".join(
            [
                "[data]",
                f'researcher_file_path = "{researcher_path}"',
                f'candidate_authors_file = "{authors_path}"',
                "",
                "[name_matching]",
                "[name_matching.outputs]",
                'directory = "results"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_name_matching_config(config_path)

    assert config.researcher_file_path == researcher_path
    assert config.candidate_authors_file == authors_path
    assert config.outputs.resolved_researchers == PROJECT_ROOT / "results/resolved_researchers.csv"
    assert config.enable_given_name_aliases is True
    assert config.enable_organisation_filter is True
    assert config.max_workers == 3
    assert config.encoding == "utf-8-sig"


def test_name_matching_output_directory_accepts_absolute_path_and_rejects_legacy_file(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        f"""[data]
researcher_file_path = "researchers.csv"
candidate_authors_file = "authors.csv"

[name_matching]
[name_matching.outputs]
directory = "{tmp_path / 'absolute-output'}"
""",
        encoding="utf-8",
    )

    config = load_name_matching_config(config_path)
    assert config.outputs.directory == tmp_path / "absolute-output"
    assert config.outputs.resolved_researchers == (
        tmp_path / "absolute-output" / "resolved_researchers.csv"
    )

    legacy_config = config_path.read_text(encoding="utf-8").replace(
        "[name_matching]\n", '[name_matching]\nresolved_matches_output_file_path = "old.csv"\n'
    )
    config_path.write_text(legacy_config, encoding="utf-8")
    with pytest.raises(ValueError, match="resolved_matches_output_file_path"):
        load_name_matching_config(config_path)


def test_name_matching_config_rejects_duplicate_stage_input_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        """[data]
researcher_file_path = "/tmp/researchers.csv"
candidate_authors_file = "/tmp/authors.csv"

[name_matching]
researcher_file_path = "/tmp/duplicate-researchers.csv"

[name_matching.outputs]
directory = "/tmp/matches"
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must not duplicate"):
        load_name_matching_config(config_path)


def test_name_matching_config_loads_explicit_scopus_options(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        "\n".join(
            [
                "[data]",
                f'researcher_file_path = "{tmp_path / "researchers.csv"}"',
                f'candidate_authors_file = "{tmp_path / "authors.csv"}"',
                "",
                "[name_matching]",
                "enable_given_name_aliases = false",
                "enable_organisation_filter = false",
                "max_workers = 5",
                'encoding = "utf-8"',
                "[name_matching.outputs]",
                f'directory = "{tmp_path / "matches"}"',
            ]
        ),
        encoding="utf-8",
    )

    config = load_name_matching_config(config_path)

    assert config.enable_given_name_aliases is False
    assert config.enable_organisation_filter is False
    assert config.max_workers == 5
    assert config.encoding == "utf-8"


@pytest.mark.parametrize("max_workers", [0, -1, True, "2"])
def test_name_matching_config_rejects_invalid_worker_counts(
    tmp_path: Path, max_workers: int | bool | str
) -> None:
    value = f'"{max_workers}"' if isinstance(max_workers, str) else str(max_workers).lower()
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        "\n".join(
            [
                "[data]",
                'researcher_file_path = "/tmp/researchers.csv"',
                'candidate_authors_file = "/tmp/authors.csv"',
                "",
                "[name_matching]",
                f"max_workers = {value}",
                "[name_matching.outputs]",
                'directory = "/tmp/matches"',
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="max_workers"):
        load_name_matching_config(config_path)
