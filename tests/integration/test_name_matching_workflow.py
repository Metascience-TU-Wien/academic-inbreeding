# Copyright © 2026 TU Wien

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
import pytest

from acib.constants import (
    AFFILIATION_ID,
    AFFILIATION_ID_PARENT,
    AFFILIATION_IDS_CURRENT,
    AFFILIATION_IDS_CURRENT_PARENT,
    AUTHOR_ID,
    GIVEN_NAME_PREFERRED,
    RESEARCHER_ID,
)
from acib.name_disambiguation.input.loading import validate_matching_artifact
from acib.name_matching.config import NameMatchingConfig, NameMatchingOutputs
from acib.name_matching.constants import SURNAME_PREFERRED
from acib.name_matching.input import prepare_name_matching_inputs
from acib.name_matching.output import save_name_matching_results
from acib.name_matching.results import NameMatchingResult
from acib.name_matching.workflow import compute_name_matching, run_name_matching
from acib.schemas import MatchingOutputSchema


def test_matching_affiliation_ids_round_trip_without_float_inference(tmp_path: Path) -> None:
    """Preserve nullable large IDs in the CSV and its downstream reader."""
    frame = pd.DataFrame(
        {
            "sc_id": [1, 2],
            "author_id": [101, 102],
            "priority": [1, 0],
            **dict.fromkeys(
                MatchingOutputSchema.to_schema().columns.keys()
                - {"sc_id", "author_id", "priority", AFFILIATION_ID, AFFILIATION_ID_PARENT},
                None,
            ),
            AFFILIATION_ID: pd.array([2**53 + 1, None], dtype="Int64"),
            AFFILIATION_ID_PARENT: pd.array([2**63 - 1, None], dtype="Int64"),
        }
    )
    config = NameMatchingConfig(
        researcher_file_path=tmp_path / "researchers.csv",
        candidate_authors_file=tmp_path / "authors.csv",
        outputs=NameMatchingOutputs(directory=tmp_path),
    )

    save_name_matching_results(NameMatchingResult(frame), config)
    loaded = validate_matching_artifact(config.outputs.resolved_researchers)
    pd.testing.assert_frame_equal(
        loaded[[AFFILIATION_ID, AFFILIATION_ID_PARENT]],
        frame[[AFFILIATION_ID, AFFILIATION_ID_PARENT]],
    )


def test_run_name_matching_restores_metadata_and_preserves_matches(tmp_path: Path) -> None:
    researchers = pd.DataFrame(
        [
            {
                "sc_id": 1,
                "person_name": "Anna",
                "person_surname": "Smith",
                "person_fullname": "Anna Smith",
                "university_name": "TU Wien",
                "scopus_author_id": "",
                "researcher_metadata": "preserve-me",
                "organization": "Institut für Mathematik",
                "inferred_asjc_codes": "2700",
                "inferred_asjc_parent_codes_json": "[2700]",
                "has_inferred_asjc": True,
            },
            {
                "sc_id": 2,
                "person_name": "Known",
                "person_surname": "Researcher",
                "person_fullname": "Known Researcher",
                "university_name": "BOKU Wien",
                "scopus_author_id": "999",
                "researcher_metadata": "also-preserve",
            },
            {
                "sc_id": 3,
                "person_name": "Nobody",
                "person_surname": "Matches",
                "person_fullname": "Nobody Matches",
                "university_name": "TU Wien",
                "scopus_author_id": "",
                "researcher_metadata": "not-resolved",
            },
            {
                "sc_id": 4,
                "person_name": "Maria",
                "person_surname": "Jones",
                "person_fullname": "Maria Jones",
                "university_name": "TU Wien",
                "scopus_author_id": "",
                "researcher_metadata": "fallback-match",
            },
        ]
    )
    authors = pd.DataFrame(
        [
            {
                "author_id": 10,
                "eid": "E1",
                "author_name": "smith, anna",
                "indexed_name": "Smith A.",
                "initials": "A.",
                "given_name": "Anna",
                "surname": "Smith",
                "publication_range": "2020-2024",
                "name_variants": "[]",
                "subject_areas": "[]",
                "affiliation_id": 60018163,
                "affiliation_id_parent": "60018163.0",
            },
            {
                "author_id": 11,
                "eid": "E2",
                "author_name": "",
                "name": "Jones, Maria",
                "indexed_name": "Jones M.",
                "initials": "M.",
                "given_name": "",
                "surname": "",
                "publication_range": "2021-2024",
                "name_variants": "[]",
                "subject_areas": "[]",
                "affiliation_id": 60018163,
                "affiliation_id_parent": "60018163.0",
            },
        ]
    )
    researcher_path = tmp_path / "researchers.csv"
    author_path = tmp_path / "authors.csv"
    output_path = tmp_path / "resolved_researchers.csv"
    researchers.to_csv(researcher_path, index=False)
    authors.to_csv(author_path, index=False)
    config = NameMatchingConfig(
        researcher_file_path=researcher_path,
        candidate_authors_file=author_path,
        outputs=NameMatchingOutputs(directory=output_path.parent),
        existing_scopus_author_id_column="scopus_author_id",
    )

    output = run_name_matching(config)

    assert output_path.exists()
    assert len(output) == 3
    assert output[RESEARCHER_ID].notna().all()
    assert output[RESEARCHER_ID].tolist() == [1, 2, 4]
    matched = output.loc[output["priority"].eq(1)].iloc[0]
    assert matched[AUTHOR_ID] == 10
    assert matched["researcher_name"] == "smith, anna"
    assert matched["author_name"] == "smith, anna"
    assert matched["person_name"] == "Anna"
    assert matched["person_surname"] == "Smith"
    assert matched["person_fullname"] == "Anna Smith"
    assert matched["researcher_metadata"] == "preserve-me"
    assert matched["organization"] == "Institut für Mathematik"
    saved_columns = pd.read_csv(output_path, nrows=0).columns
    for column in ("inferred_asjc_codes", "inferred_asjc_parent_codes_json", "has_inferred_asjc"):
        assert column not in output.columns
        assert column not in saved_columns
    assert not any(column.endswith("_researcher_metadata") for column in output.columns)
    assert matched["affiliation_id_parent"] == 60018163
    passthrough = output.loc[output["priority"].eq(0)].iloc[0]
    assert passthrough[AUTHOR_ID] == 999
    assert "scopus_author_id" not in output.columns
    assert passthrough["researcher_metadata"] == "also-preserve"
    fallback = output.loc[output[RESEARCHER_ID].eq(4)].iloc[0]
    assert fallback[AUTHOR_ID] == 11
    assert fallback["researcher_name"] == "jones, maria"
    assert fallback["author_name"] == "jones, maria"
    assert output_path.stat().st_size > 0


def test_compute_name_matching_is_in_memory_and_persistence_is_explicit(
    tmp_path: Path,
) -> None:
    researchers = pd.DataFrame(
        [
            {
                "sc_id": 11,
                "person_name": "Anna",
                "person_surname": "Smith",
                "person_fullname": "Anna Smith",
                "university_name": "TU Wien",
                "source_note": "preserved",
                "scopus_author_id": float("nan"),
            }
        ]
    )
    authors = pd.DataFrame(
        [
            {
                "author_id": 101,
                "eid": "E-11",
                "author_name": "smith, anna",
                "indexed_name": "Smith A.",
                "initials": "A.",
                "given_name": "Anna",
                "surname": "Smith",
                "publication_range": "2020-2024",
                "name_variants": "[]",
                "subject_areas": "[]",
                "affiliation_id": 60018163,
                "affiliation_id_parent": "60018163.0",
            }
        ]
    )
    inputs = prepare_name_matching_inputs(researchers, authors)
    output_directory = tmp_path / "not-created-by-computation"
    config = NameMatchingConfig(
        researcher_file_path=tmp_path / "unused-researchers.csv",
        candidate_authors_file=tmp_path / "unused-authors.csv",
        outputs=NameMatchingOutputs(directory=output_directory),
        enable_organisation_filter=False,
        existing_scopus_author_id_column="scopus_author_id",
    )

    result = compute_name_matching(inputs, config)

    assert result.resolved_researchers[[RESEARCHER_ID, AUTHOR_ID, "priority"]].to_dict(
        "records"
    ) == [{RESEARCHER_ID: 11, AUTHOR_ID: 101, "priority": 1}]
    assert result.resolved_researchers.loc[0, "source_note"] == "preserved"
    assert result.matching_details is not None
    assert not output_directory.exists()

    save_name_matching_results(result, config)
    persisted = pd.read_csv(config.outputs.resolved_researchers)
    pd.testing.assert_frame_equal(
        persisted[[RESEARCHER_ID, AUTHOR_ID, "priority", "source_note"]],
        result.resolved_researchers[[RESEARCHER_ID, AUTHOR_ID, "priority", "source_note"]],
        check_dtype=False,
    )
    with pytest.raises(FileExistsError, match="overwrite=True"):
        save_name_matching_results(result, config)


def test_preferred_names_do_not_replace_search_names(tmp_path: Path) -> None:
    """Keep the original candidate fields alongside the search names."""
    researchers = pd.DataFrame(
        [
            {
                RESEARCHER_ID: 1,
                "person_fullname": "Nella Vossel",
                "person_name": "Nella",
                "person_surname": "Vossel",
                "scopus_author_id": float("nan"),
            }
        ]
    )
    authors = pd.DataFrame(
        [
            {
                AUTHOR_ID: 101,
                "eid": "E-101",
                "name": "Vossel, N.",
                "surname": "Vossel-Darwen",
                "given_name": "Nella",
                "indexed_name": "Vossel-Darwen N.",
                "initials": "N.",
                "publication_range": "2021-2024",
                "name_variants": "[]",
                "subject_areas": "[]",
                "affiliation_id": 91,
            }
        ]
    )
    staff_path, authors_path = tmp_path / "staff.csv", tmp_path / "authors.csv"
    researchers.to_csv(staff_path, index=False)
    authors.to_csv(authors_path, index=False)
    outputs = NameMatchingOutputs(directory=tmp_path / "matching")
    project_root = Path(__file__).resolve().parents[2]
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        f"""[data]
researcher_file_path = {json.dumps(os.path.relpath(staff_path, project_root))}
candidate_authors_file = {json.dumps(str(authors_path))}
[name_matching]
enable_organisation_filter = false
existing_scopus_author_id_column = "scopus_author_id"
[name_matching.outputs]
directory = {json.dumps(str(outputs.directory))}
""",
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "acib.name_matching",
            "--config",
            str(config_path),
            "--validate-paths",
        ],
        cwd=tmp_path,
        check=True,
    )
    output = pd.read_csv(outputs.resolved_researchers)
    assert output.columns[-2:].tolist() == [SURNAME_PREFERRED, GIVEN_NAME_PREFERRED]
    columns = [
        RESEARCHER_ID,
        AUTHOR_ID,
        "priority",
        "surname",
        SURNAME_PREFERRED,
        GIVEN_NAME_PREFERRED,
    ]
    assert output[columns].to_dict("records") == [
        {
            RESEARCHER_ID: 1,
            AUTHOR_ID: 101,
            "priority": 1,
            "surname": "Vossel",
            SURNAME_PREFERRED: "Vossel-Darwen",
            GIVEN_NAME_PREFERRED: "Nella",
        }
    ]

    pd.testing.assert_frame_equal(MatchingOutputSchema.validate(output), output, check_dtype=False)
    legacy = output.drop(columns=[SURNAME_PREFERRED, GIVEN_NAME_PREFERRED])
    pd.testing.assert_frame_equal(MatchingOutputSchema.validate(legacy), legacy, check_dtype=False)
    with pytest.raises(pa.errors.SchemaError, match=SURNAME_PREFERRED):
        MatchingOutputSchema.validate(output.assign(surname_preferred=123))
    with pytest.raises(pa.errors.SchemaError, match=GIVEN_NAME_PREFERRED):
        MatchingOutputSchema.validate(output.assign(given_name_preferred=123))


@pytest.mark.parametrize(
    ("source_values", "expected"),
    [
        (["Farnwick-Merrow", "  Farnwick-Merrow  ", None, " "], "Farnwick-Merrow"),
        (["Farnwick-Merrow", "Merrow"], None),
        ([" ", None], None),
        (None, None),
    ],
    ids=["repeated-with-blanks", "conflict", "only-blanks", "no-source-column"],
)
def test_preferred_surname_on_passthrough_rows(
    tmp_path: Path,
    source_values: list[str | None] | None,
    expected: str | None,
) -> None:
    researchers = pd.DataFrame(
        {
            RESEARCHER_ID: [1, 2, 3],
            "person_fullname": ["Tavian Farnwick", "Brenna Harlowe", "Marit Abberley"],
            "person_surname": ["Farnwick", "Harlowe", "Abberley"],
            "person_name": ["Tavian", "Brenna", "Marit"],
            "scopus_author_id": [101.0, 999.0, float("nan")],
        }
    )
    affiliations = range(91, 91 + len(source_values or [None]))
    authors = pd.DataFrame(
        {
            AUTHOR_ID: 101,
            "eid": "E-101",
            "name": "Farnwick, Tavian",
            "indexed_name": "Farnwick T.",
            "initials": "T.",
            "publication_range": "2021-2024",
            "name_variants": "[]",
            "subject_areas": "[]",
            "affiliation_id": list(affiliations),
            "affiliation_id_parent": 81,
            "current_affiliation": True,
        }
    )
    if source_values is not None:
        authors["surname"] = source_values
        authors["given_name"] = [
            (
                {"Farnwick-Merrow": "Tavian Edrin", "Merrow": "Tavian", "": ""}[value.strip()]
                if value is not None
                else None
            )
            for value in source_values
        ]
    regular_candidate = authors.iloc[[0]].assign(
        author_id=102,
        eid="E-102",
        name="Abberley, Marit",
        indexed_name="Abberley M.",
        initials="M.",
        affiliation_id_parent=82,
    )
    if source_values is not None:
        regular_candidate["surname"] = "Abberley"
        regular_candidate["given_name"] = "Marit"
    authors = pd.concat(
        [authors, regular_candidate],
        ignore_index=True,
    )
    config = NameMatchingConfig(
        researcher_file_path=tmp_path / "unused-staff.csv",
        candidate_authors_file=tmp_path / "unused-authors.csv",
        outputs=NameMatchingOutputs(directory=tmp_path),
        existing_scopus_author_id_column="scopus_author_id",
        enable_organisation_filter=False,
    )

    result = compute_name_matching(prepare_name_matching_inputs(researchers, authors), config)
    save_name_matching_results(result, config)
    output = pd.read_csv(config.outputs.resolved_researchers)
    validated = MatchingOutputSchema.validate(output)
    assert output[[AUTHOR_ID, "priority"]].values.tolist() == [[101, 0], [999, 0], [102, 1]]
    assert output[AFFILIATION_IDS_CURRENT_PARENT].tolist() == ["[81]", "[]", "[82]"]
    assert output[AFFILIATION_IDS_CURRENT].tolist()[2] == "[82]"
    old_contract = output.drop(columns=AFFILIATION_IDS_CURRENT_PARENT)
    pd.testing.assert_frame_equal(
        MatchingOutputSchema.validate(old_contract),
        validated.drop(columns=AFFILIATION_IDS_CURRENT_PARENT),
    )
    assert output.loc[:1, "surname"].isna().all()
    assert pd.isna(output.loc[1, SURNAME_PREFERRED])
    assert pd.isna(output.loc[1, GIVEN_NAME_PREFERRED])
    if expected is None:
        assert pd.isna(output.loc[0, SURNAME_PREFERRED])
        assert pd.isna(output.loc[0, GIVEN_NAME_PREFERRED])
    else:
        assert output.loc[0, SURNAME_PREFERRED] == expected
        assert output.loc[0, GIVEN_NAME_PREFERRED] == "Tavian Edrin"


@pytest.mark.parametrize(
    "researchers",
    [
        pd.DataFrame({"person_name": ["Missing ID"]}),
        pd.DataFrame(
            {
                "sc_id": [1, 1],
                "person_name": ["First", "Duplicate"],
                "person_surname": ["Example", "Example"],
            }
        ),
        pd.DataFrame(
            {
                "sc_id": [pd.NA],
                "person_name": ["Missing"],
                "person_surname": ["ID"],
            }
        ),
    ],
    ids=["missing-column", "duplicate-id", "missing-id"],
)
def test_run_name_matching_rejects_invalid_researcher_ids(
    tmp_path: Path, researchers: pd.DataFrame
) -> None:
    researcher_path = tmp_path / "researchers.csv"
    author_path = tmp_path / "authors.csv"
    output_path = tmp_path / "resolved.csv"
    researchers.to_csv(researcher_path, index=False)
    pd.DataFrame(
        [{"author_id": 10, "author_name": "smith, anna", "affiliation_id": 60018163}]
    ).to_csv(author_path, index=False)
    config = NameMatchingConfig(
        researcher_file_path=researcher_path,
        candidate_authors_file=author_path,
        outputs=NameMatchingOutputs(directory=output_path.parent),
        existing_scopus_author_id_column=None,
    )

    with pytest.raises(pa.errors.SchemaErrors, match="sc_id"):
        run_name_matching(config)
    assert not output_path.exists()
