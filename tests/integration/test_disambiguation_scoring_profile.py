# Copyright © 2026 TU Wien

"""Check configured pair scoring through the disambiguation CLI."""

import sys
from ast import literal_eval
from pathlib import Path

import pandas as pd
import pytest

from acib.constants import GIVEN_NAME_PREFERRED, SURNAME_PREFERRED
from acib.name_disambiguation.cli import main
from acib.name_matching.config import NameMatchingConfig
from acib.name_matching.constants import RESEARCHER_GIVEN_NAME, RESEARCHER_SURNAME
from acib.pipeline.config import PROJECT_ROOT, load_name_disambiguation_config

_DEFAULT_PROFILE = "config/name_disambiguation_scoring.toml"


@pytest.fixture
def configured_pairs(tmp_path: Path) -> Path:
    """Provide five fictional batches and the matching producer's output.

    :param tmp_path: Isolated workspace.
    :return: Path to an inline/default pipeline configuration.
    """
    matching = tmp_path / "matching"
    matching.mkdir()
    pd.DataFrame(
        [
            {
                "sc_id": sc_id,
                "author_id": author_id,
                "priority": 1,
                "eid": f"profile-{author_id}",
                "researcher_name": "Kelvane, Tarina",
                "author_name": "Kelvane, Tarina",
                "name": "Kelvane, Tarina",
                "surname": "Kelvane",
                "given_name": "Tarina",
                "indexed_name": "Kelvane T.",
                "initials": "T",
                "publication_range": "[2020, 2024]",
                "name_variants": "[]",
                "subject_areas": "[]",
                "affiliation_ids_current": "[901]",
            }
            for sc_id in range(1, 6)
            for author_id in (sc_id * 100 + 1, sc_id * 100 + 2)
        ]
    ).to_csv(matching / "resolved_researchers.csv", index=False)
    pd.DataFrame(columns=["author_id"]).to_csv(tmp_path / "candidates.csv", index=False)
    pd.DataFrame({"eid": ["article-1"], "author_ids": ["101"]}).to_csv(
        tmp_path / "articles.csv", index=False
    )
    pd.DataFrame(columns=["citing_eid", "cited_eid"]).to_csv(
        tmp_path / "references.csv", index=False
    )
    config = tmp_path / "pipeline.toml"
    config.write_text(
        f"""
[data]
researcher_file_path = "{tmp_path.as_posix()}/unused-researchers.csv"
candidate_authors_file = "{tmp_path.as_posix()}/candidates.csv"
article_author_file_path = "{tmp_path.as_posix()}/articles.csv"
article_reference_file_path = "{tmp_path.as_posix()}/references.csv"

[name_matching.outputs]
directory = "{matching.as_posix()}"

[name_disambiguation]
enable_reporting = false

[name_disambiguation.outputs]
directory = "{tmp_path.as_posix()}/results"
""",
        encoding="utf-8",
    )
    return config


def _configure(config: Path, settings: str) -> None:
    text = config.read_text(encoding="utf-8")
    config.write_text(
        text.replace("enable_reporting = false", f"enable_reporting = false\n{settings}"),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("override", "anchor", "expected_score", "expected_label"),
    [
        (None, False, 6.0, "same_author"),
        (0.0, False, 5.0, "possible_same_author"),
        (2.5, False, 7.5, "same_author"),
        (None, True, 6.0, "possible_same_author"),
    ],
)
def test_cli_configures_exact_single_initial_bonus(
    configured_pairs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    override: float | None,
    anchor: bool,
    expected_score: float,
    expected_label: str,
) -> None:
    """Apply the configured bonus to abbreviated names while preserving the name safeguard."""
    profile = tmp_path / "scoring.toml"
    extra = "" if override is None else f"shared_initials_one_exact_surname = {override}\n"
    profile.write_text(
        f"[weights]\ncurrent_affiliation_id_match = 5.0\n{extra}"
        "[rules]\n"
        f"require_strong_anchor_for_initial_only_given_name_match = {str(anchor).lower()}\n",
        encoding="utf-8",
    )
    _configure(configured_pairs, f'scoring_file = "{profile.as_posix()}"')
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    resolved["given_name"] = resolved["author_id"].mod(100).map({1: "T.", 2: "Tarina"})
    resolved["name"] = "Kelvane, " + resolved["given_name"]
    resolved["author_name"] = resolved["name"]
    resolved.to_csv(config.matching_output, index=False)
    upstream = config.matching_output.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    decisions = pd.read_csv(config.outputs.pair_decisions)
    assert decisions["raw_score"].tolist() == [expected_score] * 5
    assert decisions["label"].tolist() == [expected_label] * 5
    clusters = pd.read_csv(config.outputs.clusters)
    assert clusters["cluster_size"].tolist() == [2 if expected_label == "same_author" else 1] * 10
    assert config.matching_output.read_bytes() == upstream


def test_cli_waives_leading_von_penalty_without_rewriting_names(
    configured_pairs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Merge a corroborated particle-only pair and preserve the matching artifact."""
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    pair = resolved.loc[resolved["sc_id"] == 1].copy()
    pair[SURNAME_PREFERRED] = ["Kelvane", "von Kelvane"]
    pair[GIVEN_NAME_PREFERRED] = "Tarina"
    pair.to_csv(config.matching_output, index=False)
    upstream = config.matching_output.read_bytes()
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    decision = pd.read_csv(config.outputs.pair_decisions).iloc[0]
    weights = {c["label"]: c["weight"] for c in literal_eval(decision["components"])}
    assert weights["shortened_primary_surname"] == 0.0
    assert decision["label"] == "same_author"
    assert pd.read_csv(config.outputs.clusters)["cluster_size"].tolist() == [2, 2]
    assert config.matching_output.read_bytes() == upstream


def test_cli_preferred_given_name_variant_does_not_restore_exact_name_weight(
    configured_pairs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep an additional identity signal necessary at the merge boundary."""
    profile = tmp_path / "scoring.toml"
    profile.write_text(
        "[thresholds]\nsame_author_score_threshold = 6.0\n"
        "[weights]\ncurrent_affiliation_id_match = 3.0\njournal_match = 5.0\n",
        encoding="utf-8",
    )
    _configure(configured_pairs, f'scoring_file = "{profile.as_posix()}"')
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    pair = resolved.loc[resolved["sc_id"] == 1].copy()
    pair["given_name"] = "Bernhard"
    pair["name"] = "Kelvane, Bernhard"
    pair["author_name"] = pair["name"]
    pair["initials"] = "B"
    pair["indexed_name"] = "Kelvane B."
    pair[GIVEN_NAME_PREFERRED] = ["Bernhard", "Bernd"]
    pair.to_csv(config.matching_output, index=False)
    upstream = config.matching_output.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    decision = pd.read_csv(config.outputs.pair_decisions).iloc[0]
    weights = {c["label"]: c["weight"] for c in literal_eval(decision["components"])}
    assert weights["given_name_variant_match"] == 0.0
    assert "shared_first_name_general" not in weights
    assert decision["raw_score"] == 3.0
    assert decision["label"] == "possible_same_author"
    clusters = pd.read_csv(config.outputs.clusters)
    assert clusters["cluster_id"].nunique() == 2
    assert config.matching_output.read_bytes() == upstream


def test_default_profile_reproduces_legacy_artifacts(
    configured_pairs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load a root-relative profile from another CWD and preserve all artifacts."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )
    config = load_name_disambiguation_config(configured_pairs)
    upstream = config.matching_output.read_bytes()
    main()
    baseline = {path: path.read_bytes() for path in config.outputs.all_paths()}
    assert pd.read_csv(config.outputs.pair_decisions)["raw_score"].tolist() == [7.0] * 5

    _configure(configured_pairs, f'scoring_file = "{_DEFAULT_PROFILE}"')
    assert (PROJECT_ROOT / _DEFAULT_PROFILE).is_file()
    assert load_name_disambiguation_config(configured_pairs) == config
    monkeypatch.setattr("sys.argv", [*sys.argv, "--overwrite"])
    main()
    assert baseline == {path: path.read_bytes() for path in config.outputs.all_paths()}
    assert config.matching_output.read_bytes() == upstream


@pytest.mark.parametrize(
    ("workers", "threshold", "label"),
    [
        (1, 6.0, "possible_same_author"),
        (2, 6.0, "possible_same_author"),
        (1, 5.0, "same_author"),
    ],
)
def test_profile_weights_and_thresholds_reach_cli_workers(
    configured_pairs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers: int,
    threshold: float,
    label: str,
) -> None:
    """Apply one weight override and check the inclusive merge boundary."""
    profile = tmp_path / "scoring.toml"
    profile.write_text(
        f"[thresholds]\nsame_author_score_threshold = {threshold}\n"
        "[weights]\ncurrent_affiliation_id_match = 2.0\n",
        encoding="utf-8",
    )
    _configure(configured_pairs, f'scoring_file = "{profile.as_posix()}"\nmax_workers = {workers}')
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )
    main()

    config = load_name_disambiguation_config(configured_pairs)
    decisions = pd.read_csv(config.outputs.pair_decisions)
    assert decisions["raw_score"].tolist() == [5.0] * 5
    assert decisions["label"].tolist() == [label] * 5
    for cell in decisions["components"]:
        weights = {item["label"]: item["weight"] for item in literal_eval(cell)}
        assert weights["current_affiliation_id_match"] == 2.0
        assert weights["shared_first_name_general"] == 3.0
    clusters = pd.read_csv(config.outputs.clusters)
    assert clusters["cluster_size"].tolist() == [2 if label == "same_author" else 1] * 10


@pytest.mark.parametrize(
    ("workers", "rule", "label"),
    [
        (1, "", "possible_same_author"),
        (1, "true", "possible_same_author"),
        (1, "false", "same_author"),
        (2, "false", "same_author"),
    ],
)
def test_initial_only_anchor_rule_reaches_cli_workers(
    configured_pairs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers: int,
    rule: str,
    label: str,
) -> None:
    """Keep the pair score at the merge boundary and vary only the safeguard."""
    profile = tmp_path / "scoring.toml"
    rules = f"[rules]\nrequire_strong_anchor_for_initial_only_given_name_match = {rule}\n"
    profile.write_text(
        "[weights]\ncurrent_affiliation_id_match = 6.0\n" + (rules if rule else ""),
        encoding="utf-8",
    )
    _configure(configured_pairs, f'scoring_file = "{profile.as_posix()}"\nmax_workers = {workers}')
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    abbreviated = resolved["author_id"].mod(100).eq(2)
    resolved.loc[abbreviated, ["given_name", "name", "author_name"]] = [
        "T.",
        "Kelvane, T.",
        "Kelvane, T.",
    ]
    resolved.to_csv(config.matching_output, index=False)
    upstream = config.matching_output.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    decisions = pd.read_csv(config.outputs.pair_decisions)
    assert decisions["raw_score"].tolist() == [7.0] * 5
    assert decisions["label"].tolist() == [label] * 5
    assert decisions["components"].str.contains("initial_only_given_name_match").all()
    clusters = pd.read_csv(config.outputs.clusters)
    assert clusters["cluster_size"].tolist() == [2 if label == "same_author" else 1] * 10
    assert config.matching_output.read_bytes() == upstream


@pytest.mark.parametrize(
    ("weight", "score", "label"),
    [
        (None, 3.0, "possible_same_author"),
        (0.0, 3.0, "possible_same_author"),
        (2.0, 5.0, "possible_same_author"),
        (3.0, 6.0, "same_author"),
    ],
)
def test_cli_exact_swap_bonus_reaches_merge_boundary(
    configured_pairs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    weight: float | None,
    score: float,
    label: str,
) -> None:
    """Keep the original swap diagnostic while an optional bonus changes the cluster."""
    profile = tmp_path / "scoring.toml"
    override = "" if weight is None else f"exact_transposed_name_match = {weight}\n"
    profile.write_text("[weights]\n" + override, encoding="utf-8")
    _configure(configured_pairs, f'scoring_file = "{profile.as_posix()}"')
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    pair = resolved.loc[resolved["sc_id"].eq(1)].copy()
    pair["surname"] = ["Kelvane", "Tarina"]
    pair["given_name"] = ["Tarina", "Kelvane"]
    pair[SURNAME_PREFERRED] = pair["surname"]
    pair[GIVEN_NAME_PREFERRED] = pair["given_name"]
    pair["name"] = ["Kelvane, Tarina", "Tarina, Kelvane"]
    pair["author_name"] = pair["name"]
    pair["indexed_name"] = ["Kelvane T.", "Tarina K."]
    pair["initials"] = ["T", "K"]
    pair["subject_areas"] = '[{"code":2720}]'
    pair["affiliation_ids_current"] = ["[901]", "[902]"]
    pair.to_csv(config.matching_output, index=False)
    upstream = config.matching_output.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    decision = pd.read_csv(config.outputs.pair_decisions).iloc[0]
    components = {c["label"]: c["weight"] for c in literal_eval(decision["components"])}
    assert components["transposed_name_fields"] == 0.0
    assert components.get("exact_transposed_name_match") == (weight if weight else None)
    assert decision["raw_score"] == score
    assert decision["label"] == label
    assert pd.read_csv(config.outputs.clusters)["cluster_id"].nunique() == (
        1 if label == "same_author" else 2
    )
    assert config.matching_output.read_bytes() == upstream


@pytest.mark.parametrize(
    ("limit", "gap", "dates_available", "workers", "merge"),
    [
        (None, 26, True, 1, False),
        (26, 26, True, 2, True),
        (26, 30, True, 1, False),
        (30, 30, True, 2, True),
        (None, 26, False, 1, False),
        (26, 26, False, 1, True),
    ],
)
def test_cli_applies_configured_publication_gap_to_dated_and_undated_merges(
    configured_pairs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: int | None,
    gap: int,
    dates_available: bool,
    workers: int,
    merge: bool,
) -> None:
    """Keep pair scores and labels unchanged while moving the inclusive gap boundary."""
    profile = tmp_path / "scoring.toml"
    setting = f"max_publication_gap_years = {limit}\n" if limit is not None else ""
    profile.write_text("[rules]\n" + setting, encoding="utf-8")
    _configure(configured_pairs, f'scoring_file = "{profile.as_posix()}"\nmax_workers = {workers}')
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    years = resolved["author_id"].mod(100).eq(2).map({False: 1990, True: 1990 + gap})
    resolved["publication_range"] = years.map(lambda year: f"[{year}, {year}]")
    resolved.to_csv(config.matching_output, index=False)
    upstream = config.matching_output.read_bytes()
    if dates_available:
        pd.DataFrame(
            {
                "eid": resolved["eid"],
                "author_ids": resolved["author_id"].astype(str),
                "cover_date": years.map(lambda year: f"{year}-03-01"),
            }
        ).to_csv(tmp_path / "articles.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    decisions = pd.read_csv(config.outputs.pair_decisions)
    assert decisions["raw_score"].tolist() == [7.0] * 5
    assert decisions["label"].tolist() == ["same_author"] * 5
    for cell in decisions["components"]:
        weights = {item["label"]: item["weight"] for item in literal_eval(cell)}
        assert weights.get("publication_range_gap_conflict") == (None if merge else 0.0)
    clusters = pd.read_csv(config.outputs.clusters)
    assert clusters["cluster_size"].tolist() == [2 if merge else 1] * 10
    assert config.matching_output.read_bytes() == upstream


@pytest.mark.parametrize(
    ("parents_present", "expected_label"),
    [(False, "possible_same_author"), (True, "same_author")],
)
def test_cli_uses_current_parent_match_from_optional_matching_column(
    configured_pairs: Path,
    monkeypatch: pytest.MonkeyPatch,
    parents_present: bool,
    expected_label: str,
) -> None:
    """Keep the legacy score and include explicit parents in new picker evidence."""
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    resolved["affiliation_ids_current"] = (
        resolved["author_id"].mod(100).map({1: "[901]", 2: "[902]"})
    )
    if parents_present:
        resolved["affiliation_ids_current_parent"] = "[950]"
    resolved.to_csv(config.matching_output, index=False)
    upstream = config.matching_output.read_bytes()
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    decisions = pd.read_csv(config.outputs.pair_decisions)
    assert decisions["raw_score"].tolist() == [7.0 if parents_present else 3.0] * 5
    assert decisions["label"].tolist() == [expected_label] * 5
    clusters = pd.read_csv(config.outputs.clusters)
    assert clusters["cluster_size"].tolist() == [2 if parents_present else 1] * 10
    scores = pd.read_csv(config.outputs.final_author_selection_scores)
    expected_current: set[tuple[str, ...]] = (
        {("901", "902", "950")} if parents_present else {("901",), ("902",)}
    )
    assert set(scores["cluster_current_affiliation_ids"].map(literal_eval).map(tuple)) == (
        expected_current
    )
    assert config.matching_output.read_bytes() == upstream


@pytest.mark.parametrize(
    ("profile_text", "inline", "exception", "message"),
    [
        (None, "", FileNotFoundError, "scoring.toml"),
        ("[weights]\n", "same_author_score_threshold = 6", ValueError, "inline settings"),
        ("[weights]\nunknown = 2", "", ValueError, "Unknown disambiguation scoring weights"),
        ("[weights]\ncurrent_affiliation_id_match = true", "", ValueError, "finite positive"),
        ("[weights]\norcid_conflict = 0", "", ValueError, "finite negative"),
        ("[weights]\npreferred_given_name_conflict = 15", "", ValueError, "finite negative"),
        ("[weights]\nexact_transposed_name_match = -1", "", ValueError, "finite nonnegative"),
        ("[weights]\nexact_transposed_name_match = inf", "", ValueError, "finite nonnegative"),
        ("[weights]\nexact_transposed_name_match = true", "", ValueError, "finite nonnegative"),
        ("[weights]\nco_citation = [2,3]", "", ValueError, "five positive score bins"),
        ("[thresholds]\nsame_author_score_threshold = nan", "", ValueError, "must be finite"),
        ("[thresholds]\nweighted_asjc_min_publications = 0", "", ValueError, "positive integer"),
        ("[thresholds]\nunknown = 2", "", ValueError, "Unknown disambiguation thresholds"),
        ("[thresholds]\npossible_author_score_threshold = 7", "", ValueError, "less than"),
        ("[rules]\nunknown = false", "", ValueError, "Unknown disambiguation scoring rules"),
        ("[rules]\nmax_publication_gap_years = 0", "", ValueError, "positive integer"),
        ("[rules]\nmax_publication_gap_years = 26.0", "", ValueError, "positive integer"),
        ("[rules]\nmax_publication_gap_years = true", "", ValueError, "positive integer"),
        (
            "[rules]\n",
            "max_publication_gap_years = 30",
            ValueError,
            r"belongs in the scoring file's \[rules\]",
        ),
        (
            '[rules]\nrequire_strong_anchor_for_initial_only_given_name_match = "false"',
            "",
            TypeError,
            "must be a TOML boolean",
        ),
        (
            "[rules]\n",
            "require_strong_anchor_for_initial_only_given_name_match = false",
            ValueError,
            r"belongs in the scoring file's \[rules\]",
        ),
    ],
)
def test_invalid_profile_is_a_configuration_error(
    configured_pairs: Path,
    tmp_path: Path,
    profile_text: str | None,
    inline: str,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject missing, invalid, and duplicate scoring configuration."""
    profile = tmp_path / "scoring.toml"
    if profile_text is not None:
        profile.write_text(profile_text, encoding="utf-8")
    _configure(configured_pairs, f'scoring_file = "{profile.as_posix()}"\n{inline}')
    with pytest.raises(exception, match=message):
        load_name_disambiguation_config(configured_pairs)


@pytest.mark.parametrize(
    ("right_given", "expected_component", "weight", "score", "label"),
    [
        ("Tarina Elira Irel", "preferred_given_name_conflict", -20.0, -16.0, "distinct"),
        (
            "Tarina Elira Orel",
            "preferred_given_name_initial_overlap",
            0.0,
            4.0,
            "possible_same_author",
        ),
    ],
)
def test_preferred_conflict_weight_reaches_cli_output(
    configured_pairs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    right_given: str,
    expected_component: str,
    weight: float,
    score: float,
    label: str,
) -> None:
    """Apply the TOML override only for a conflict, without altering Matching."""
    profile = tmp_path / "scoring.toml"
    profile.write_text("[weights]\npreferred_given_name_conflict = -20.0\n", encoding="utf-8")
    _configure(configured_pairs, f'scoring_file = "{profile.as_posix()}"')
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    pair = resolved.loc[resolved["sc_id"] == 1].copy()
    pair[GIVEN_NAME_PREFERRED] = ["Tarina Elira Osven", right_given]
    pair["initials"] = "TEO"
    pair.to_csv(config.matching_output, index=False)
    upstream = config.matching_output.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    decision = pd.read_csv(config.outputs.pair_decisions).iloc[0]
    weights = {c["label"]: c["weight"] for c in literal_eval(decision["components"])}
    assert {k: v for k, v in weights.items() if k.startswith("preferred_given_name_")} == {
        expected_component: weight
    }
    assert not {"shared_initials_2", "shared_initials_gt2"} & weights.keys()
    assert decision["raw_score"] == score
    assert decision["label"] == label
    assert pd.read_csv(config.outputs.clusters)["cluster_id"].nunique() == 2
    assert expected_component in config.outputs.report_txt.read_text(encoding="utf-8")
    assert config.matching_output.read_bytes() == upstream


@pytest.mark.parametrize(
    ("left_given", "left_preferred"),
    [("Tarina", "Tarina E."), ("T.", "T.")],
)
def test_cli_preserves_swapped_candidate_with_preferred_initial(
    configured_pairs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    left_given: str,
    left_preferred: str,
) -> None:
    """Keep both candidate IDs after a supported swap with abbreviated given names."""
    _configure(
        configured_pairs, "same_author_score_threshold = 4.0\npicker.require_staff_asjc = false"
    )
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    pair = resolved.loc[resolved["sc_id"] == 1].copy()
    pair["surname"] = ["Kelvane", "Tarina"]
    pair["university_name"] = "TU Wien"
    pair["affiliation_ids_current"] = "[60018163]"
    pair["given_name"] = [left_given, "Kelvane"]
    pair["name"] = [f"Kelvane, {left_given}", "Tarina, Kelvane"]
    pair["author_name"] = pair["name"]
    pair["indexed_name"] = ["Kelvane T.", "Tarina K."]
    pair["initials"] = ["T", "K"]
    pair[SURNAME_PREFERRED] = pair["surname"]
    pair[GIVEN_NAME_PREFERRED] = [left_preferred, "Kelvane"]
    pair.to_csv(config.matching_output, index=False)
    upstream = config.matching_output.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    decision = pd.read_csv(config.outputs.pair_decisions).iloc[0]
    weights = {c["label"]: c["weight"] for c in literal_eval(decision["components"])}
    assert weights["transposed_name_fields"] == 0.0
    assert not {"preferred_given_name_conflict", "initials_conflict"} & weights.keys()
    assert decision["label"] == "same_author"
    clusters = pd.read_csv(config.outputs.clusters)
    assert clusters["cluster_id"].nunique() == 1
    assert set(clusters["author_id"]) == {101, 102}
    selection = pd.read_csv(config.outputs.final_author_selection).iloc[0]
    assert set(literal_eval(selection["selected_author_ids"])) == {"101", "102"}
    assert config.matching_output.read_bytes() == upstream


@pytest.mark.parametrize("use_staff_fields", [False, True])
def test_cli_corroborates_displaced_surname_before_selecting_cluster(
    configured_pairs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    use_staff_fields: bool,
) -> None:
    """Use staff fields or a same-batch witness without modifying the input artifact."""
    _configure(configured_pairs, "picker.require_staff_asjc = false")
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    profiles = resolved.loc[resolved["sc_id"] == 1].copy()
    if not use_staff_fields:
        witness = profiles.iloc[[0]].assign(author_id=103, eid="profile-103")
        profiles = pd.concat([profiles, witness], ignore_index=True)
    profiles["university_name"] = "TU Wien"
    profiles["affiliation_ids_current"] = "[60018163]"
    profiles[SURNAME_PREFERRED] = ["Kelvane", "Dravell"] + (
        [] if use_staff_fields else ["Dravell-Kelvane"]
    )
    profiles[GIVEN_NAME_PREFERRED] = ["Tarina Dravell", "Tarina O."] + (
        [] if use_staff_fields else ["Tarina"]
    )
    if use_staff_fields:
        profiles[RESEARCHER_SURNAME] = "Dravell-Kelvane"
        profiles[RESEARCHER_GIVEN_NAME] = "Tarina"
    profiles.to_csv(config.matching_output, index=False)
    upstream = config.matching_output.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    decisions = pd.read_csv(config.outputs.pair_decisions)
    pair = decisions.loc[
        (decisions["left_author_id"] == 101) & (decisions["right_author_id"] == 102)
    ].iloc[0]
    evidence = {c["label"]: c for c in literal_eval(pair["components"])}
    alignment = evidence["preferred_surname_field_alignment"]
    assert alignment["weight"] == 0.0
    assert "dravell" in alignment["reason"]
    assert ("staff fields" if use_staff_fields else "profile(s): 103") in alignment["reason"]
    assert "initials_conflict" not in evidence
    assert pair["label"] == "same_author"
    clusters = pd.read_csv(config.outputs.clusters)
    assert clusters.loc[clusters["author_id"].isin([101, 102]), "cluster_id"].nunique() == 1
    selection = pd.read_csv(config.outputs.final_author_selection).iloc[0]
    assert {"101", "102"} <= set(literal_eval(selection["selected_author_ids"]))
    assert config.matching_output.read_bytes() == upstream


@pytest.mark.parametrize("cover_date", ["2000-03-20", "2020-03-20", None])
def test_cli_uses_publication_dates_for_cluster_merges(
    configured_pairs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cover_date: str | None,
) -> None:
    """Keep gap diagnostics while dated authorship determines the final cluster."""
    _configure(configured_pairs, "picker.require_staff_asjc = false")
    config = load_name_disambiguation_config(configured_pairs)
    candidates = pd.read_csv(config.matching_output)
    candidates = candidates.loc[candidates["sc_id"] == 1].copy()
    extra = candidates.iloc[[0]].assign(author_id=103, eid="profile-103")
    candidates = pd.concat([candidates, extra], ignore_index=True)
    candidates["publication_range"] = ["[1980, 1980]", "[2020, 2020]", "[2000, 2000]"]
    candidates["university_name"] = "TU Wien"
    candidates["affiliation_ids_current"] = "[60018163]"
    candidates.to_csv(config.matching_output, index=False)
    pd.DataFrame(
        {
            "eid": ["article-1", "article-2", "article-3"],
            "author_ids": ["101", "102", "103"],
            "cover_date": ["1980-03-01", "2020-03-02", cover_date],
        }
    ).to_csv(tmp_path / "articles.csv", index=False)
    upstream = config.matching_output.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    pairs = pd.read_csv(config.outputs.pair_decisions)
    distant = pairs.loc[(pairs["left_author_id"] == 101) & (pairs["right_author_id"] == 102)]
    decision = distant.iloc[0]
    assert decision["label"] == "same_author"
    assert "publication_range_gap_conflict" in decision["components"]
    clusters = pd.read_csv(config.outputs.clusters)
    members = {frozenset(group["author_id"]) for _, group in clusters.groupby("cluster_id")}
    selection = pd.read_csv(config.outputs.final_author_selection).iloc[0]
    if cover_date != "2000-03-20":
        expected = (
            {frozenset({101, 103}), frozenset({102})}
            if cover_date is None
            else {frozenset({101}), frozenset({102, 103})}
        )
        assert members == expected
        assert set(literal_eval(selection["selected_author_ids"])) != {"101", "102", "103"}
    else:
        assert members == {frozenset({101, 102, 103})}
        assert set(literal_eval(selection["selected_author_ids"])) == {"101", "102", "103"}
    assert config.matching_output.read_bytes() == upstream


@pytest.mark.parametrize("ambiguous_source", [False, True])
def test_cli_merges_listed_variants_only_with_unambiguous_source_names(
    configured_pairs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ambiguous_source: bool,
) -> None:
    """Resolve structured names and apply the configured shared-journal score."""
    profile = tmp_path / "scoring.toml"
    profile.write_text(
        "[thresholds]\nsame_author_score_threshold = 6.0\n"
        "[weights]\ncurrent_affiliation_id_match = 2.0\njournal_match = 5.0\n",
        encoding="utf-8",
    )
    _configure(
        configured_pairs,
        f'scoring_file = "{profile.as_posix()}"\npicker.require_staff_asjc = false',
    )
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    resolved = resolved.loc[resolved["sc_id"] == 1].copy()
    resolved["researcher_name"] = "Kelvane, Johann"
    resolved["university_name"] = "TU Wien"
    resolved["affiliation_ids_current"] = "[60018163]"
    resolved["given_name"] = ["Johann", "Hans"]
    resolved["initials"] = ["J", "H"]
    resolved["indexed_name"] = ["Kelvane J.", "Kelvane H."]
    resolved["name"] = ["Kelvane, Johann", "Kelvane, Hans"]
    resolved["author_name"] = resolved["name"]
    resolved.to_csv(config.matching_output, index=False)
    originals = resolved[["author_id", "surname", "given_name"]].copy()
    if ambiguous_source:
        originals.loc[len(originals)] = [102, "Kelvane", "Hector"]
    originals.to_csv(tmp_path / "candidates.csv", index=False)
    pd.DataFrame(
        {
            "eid": ["article-1", "article-2"],
            "author_ids": ["101", "102"],
            "publication_name": ["Journal of Fictional Metrics"] * 2,
        }
    ).to_csv(tmp_path / "articles.csv", index=False)
    upstream = config.matching_output.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    decisions = pd.read_csv(config.outputs.pair_decisions)
    weights = {c["label"]: c["weight"] for c in literal_eval(decisions.loc[0, "components"])}
    assert weights["journal_match"] == 5.0
    assert weights["current_affiliation_id_match"] == 2.0
    assert decisions.loc[0, "raw_score"] == (-18.0 if ambiguous_source else 7.0)
    assert decisions.loc[0, "label"] == ("distinct" if ambiguous_source else "same_author")
    assert ("given_name_variant_match" in weights) != ambiguous_source
    assert pd.read_csv(config.outputs.clusters)["cluster_id"].nunique() == (
        2 if ambiguous_source else 1
    )
    selection = pd.read_csv(config.outputs.final_author_selection)
    if not ambiguous_source:
        assert set(literal_eval(selection.loc[0, "selected_author_ids"])) == {"101", "102"}
    assert config.matching_output.read_bytes() == upstream


@pytest.mark.parametrize(
    ("require_asjc", "organization", "affiliation", "subjects", "plausibility", "selected"),
    [
        (True, "", 60018163, "[]", "staff_asjc_required", False),
        (False, "", 60018163, "[]", "eligible", True),
        (True, "", 901, '[{"code":1700}]', "staff_asjc_required", False),
        (True, "Wirtschaft", 60018163, "[]", "scopus_asjc_unavailable", False),
        (True, "Wirtschaft", 60018163, '[{"code":1700}]', "no_broad_asjc_overlap", False),
    ],
    ids=["strict", "legacy", "no-staff-support", "asjc-unavailable", "asjc-mismatch"],
)
def test_cli_applies_plausibility_to_a_single_candidate(
    configured_pairs: Path,
    monkeypatch: pytest.MonkeyPatch,
    require_asjc: bool,
    organization: str,
    affiliation: int,
    subjects: str,
    plausibility: str,
    selected: bool,
) -> None:
    """Keep a singleton in cluster and score outputs even when selection is manual."""
    _configure(configured_pairs, f"picker.require_staff_asjc = {str(require_asjc).lower()}")
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    resolved.loc[resolved["author_id"].eq(101)].assign(
        university_name="TU Wien",
        organization=organization,
        affiliation_ids_current=f"[{affiliation}]",
        subject_areas=subjects,
    ).to_csv(config.matching_output, index=False)
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    assert pd.read_csv(config.outputs.pair_decisions).empty
    clusters = pd.read_csv(config.outputs.clusters)
    assert clusters[["author_id", "cluster_size"]].values.tolist() == [[101, 1]]
    selection = pd.read_csv(config.outputs.final_author_selection)
    assert selection["status"].tolist() == [
        "assigned_single_candidate" if selected else "manual_selection_required"
    ]
    assert selection["selected_author_ids"].map(literal_eval).tolist() == [
        ["101"] if selected else []
    ]
    assert selection["possible_clusters"].map(literal_eval).tolist() == [[["101"]]]
    scores = pd.read_csv(config.outputs.final_author_selection_scores)
    assert scores["author_ids"].map(literal_eval).tolist() == [["101"]]
    assert scores["selection_plausibility"].tolist() == [plausibility]
    assert scores["current_affiliation_overlap_count"].tolist() == [int(affiliation == 60018163)]
    publication_counts = scores[
        ["specific_publication_match_count", "broad_publication_match_count"]
    ]
    assert publication_counts.values.tolist() == [[0, 0]]


@pytest.mark.parametrize("valid_profile", [True, False])
def test_cli_runs_missing_producer_only_after_loading_profile(
    configured_pairs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, valid_profile: bool
) -> None:
    """Run the matcher when its artifact is missing, but not for a missing profile."""
    config = load_name_disambiguation_config(configured_pairs)
    original = config.matching_output.read_bytes()
    config.matching_output.unlink()
    profile = tmp_path / "scoring.toml"
    if valid_profile:
        profile.write_text("[weights]\ncurrent_affiliation_id_match = 2.0\n", encoding="utf-8")
    _configure(configured_pairs, f'scoring_file = "{profile.as_posix()}"')
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )
    calls: list[Path] = []

    def produce(matching: NameMatchingConfig) -> None:
        calls.append(matching.outputs.resolved_researchers)
        matching.outputs.resolved_researchers.write_bytes(original)

    monkeypatch.setattr("acib.name_matching.workflow.run_name_matching", produce)
    if valid_profile:
        main()
        assert calls == [config.matching_output]
        assert pd.read_csv(config.outputs.pair_decisions)["raw_score"].tolist() == [5.0] * 5
        assert (
            pd.read_csv(config.outputs.final_author_selection)["status"].tolist()
            == ["manual_selection_required"] * 5
        )
    else:
        with pytest.raises(FileNotFoundError, match="scoring.toml"):
            main()
        assert not calls
        assert not config.outputs.final_author_selection.exists()


@pytest.mark.parametrize("require_asjc", [True, False])
def test_picker_policy_reaches_cli_workers(
    configured_pairs: Path, monkeypatch: pytest.MonkeyPatch, require_asjc: bool
) -> None:
    """Apply the configured rule inside workers, not just for singleton batches."""
    _configure(
        configured_pairs,
        f"max_workers = 2\npicker.require_staff_asjc = {str(require_asjc).lower()}",
    )
    config = load_name_disambiguation_config(configured_pairs)
    resolved = pd.read_csv(config.matching_output)
    resolved.assign(university_name="TU Wien", affiliation_ids_current="[60018163]").to_csv(
        config.matching_output, index=False
    )
    monkeypatch.setattr(
        "sys.argv", ["disambiguate-author-names", "--config", str(configured_pairs)]
    )

    main()

    selection = pd.read_csv(config.outputs.final_author_selection)
    assert (
        selection["status"].tolist()
        == ["manual_selection_required" if require_asjc else "assigned_single_cluster"] * 5
    )
    assert (
        selection["selected_author_ids"].map(literal_eval).map(len).tolist()
        == [0 if require_asjc else 2] * 5
    )
