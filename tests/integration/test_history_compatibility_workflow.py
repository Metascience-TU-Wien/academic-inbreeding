# Copyright © 2026 TU Wien

"""Exercise serialized History fallback evidence through the disambiguation CLI."""

import json
from pathlib import Path

import pandas as pd
import pytest

from acib.name_disambiguation.cli import main
from acib.pipeline.config import load_name_disambiguation_config


def test_cli_applies_only_explicitly_configured_compatibility_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the matcher artifact and persist approved and rejected picker outcomes.

    :param tmp_path: Isolated location for configured research inputs and outputs.
    :param monkeypatch: Restores the working directory and CLI arguments.
    """
    candidate_path = tmp_path / "candidates.csv"
    articles_path = tmp_path / "articles.csv"
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        f"""
[data]
researcher_file_path = "data/test/synthetic/researchers.csv"
candidate_authors_file = "{candidate_path.as_posix()}"
article_author_file_path = "{articles_path.as_posix()}"
article_reference_file_path = "data/test/synthetic/article_references.csv"

[name_matching.outputs]
directory = "{(tmp_path / 'matching').as_posix()}"

[name_disambiguation]
enable_reporting = false

[name_disambiguation.outputs]
directory = "{(tmp_path / 'disambiguation').as_posix()}"
""",
        encoding="utf-8",
    )
    config = load_name_disambiguation_config(config_path)
    researchers = [
        (41, 9411, "Tavrenel", "Rinola"),
        (42, 9421, "Tavrenes", "Rinova"),
        (43, 9431, "Tavrener", "Rinove"),
        (44, 9441, "Tavrenet", "Rinora"),
    ]
    matching = pd.DataFrame(
        [
            {
                "sc_id": staff_id,
                "author_id": author_id,
                "researcher_name": f"{surname}, {given}",
                "person_title": "Prof.",
                "priority": 1,
                "eid": f"fictional-profile-{author_id}",
                "name": f"{surname}, {given}",
                "author_name": f"{surname}, {given}",
                "surname": surname,
                "given_name": given,
                "indexed_name": f"{surname} R.",
                "initials": "R",
                "publication_range": "[2001, 2001]",
                "name_variants": "[]",
                "subject_areas": '[{"code":3300}]',
                "organization": "Institut für Geschichte",
                "university_name": "Karl Franzens Uni Graz",
                "affiliation_ids_current": "[60022457]",
            }
            for staff_id, author_id, surname, given in researchers
        ]
    )
    config.matching_output.parent.mkdir()
    matching.to_csv(config.matching_output, index=False)
    matching[["author_id", "given_name", "surname"]].to_csv(candidate_path, index=False)
    pd.DataFrame(
        [
            {
                "eid": f"fictional-work-{author_id}",
                "author_ids": f"{author_id};9499",
                "author_afids": "60022457;90000099",
                "subject_areas": json.dumps(subjects),
            }
            for author_id, subjects in (
                (9411, [["Social Sciences", "SOCI", 3300]]),
                (9421, [["Law", "SOCI", 3308]]),
                (9431, [["Demography", "SOCI", 3317]]),
                (9441, [["Library and Information Sciences", "SOCI", 3309]]),
            )
        ]
    ).to_csv(articles_path, index=False)
    before = config.matching_output.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["disambiguate-author-names", "--config", str(config_path)])

    main()

    selection = pd.read_csv(config.outputs.final_author_selection).set_index("sc_id")
    assert selection.loc[41, "status"] == "assigned_by_specific_asjc_compatibility"
    assert selection.loc[41, "selected_author_ids"] == "['9411']"
    assert selection.loc[42, "status"] == "manual_selection_required"
    assert selection.loc[42, "selected_author_ids"] == "[]"
    scores = pd.read_csv(config.outputs.final_author_selection_scores).set_index("sc_id")
    assert scores.loc[41, "asjc_compatibility_pairs"] == "[(1202, 3300)]"
    assert scores.loc[42, "asjc_compatibility_pairs"] == "[]"
    assert selection.loc[43, "status"] == "assigned_by_specific_asjc_compatibility"
    assert selection.loc[43, "selected_author_ids"] == "['9431']"
    assert scores.loc[43, "asjc_compatibility_pairs"] == "[(1202, 3317)]"
    assert selection.loc[44, "status"] == "manual_selection_required"
    assert selection.loc[44, "selected_author_ids"] == "[]"
    assert scores.loc[44, "asjc_compatibility_pairs"] == "[]"
    assert all(path.is_file() for path in config.outputs.all_paths())
    assert config.matching_output.read_bytes() == before
