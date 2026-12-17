# Copyright © 2026 TU Wien

from pathlib import Path

import pytest

from acib.pipeline.config import load_name_disambiguation_config


def write_pipeline_config(path: Path, *, section_options: list[str] | None = None) -> None:
    """Write a dependency-aware pipeline configuration for loader tests.

    :param path: Temporary TOML destination.
    :param section_options: Optional extra disambiguation settings.
    """
    options = section_options or []
    path.write_text(
        "\n".join(
            [
                "[data]",
                'researcher_file_path = "data/researchers.csv"',
                'candidate_authors_file = "data/authors.csv"',
                'article_author_file_path = "tmp/article_author.csv"',
                'article_reference_file_path = "tmp/article_reference.parquet"',
                "",
                "[name_matching]",
                "[name_matching.outputs]",
                'directory = "tmp/name-matching"',
                "",
                "[name_disambiguation]",
                *options,
                "",
                "[name_disambiguation.outputs]",
                'directory = "tmp/disambiguation"',
            ]
        ),
        encoding="utf-8",
    )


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
    tmp_path: Path,
    profile_text: str | None,
    inline: str,
    exception: type[Exception],
    message: str,
) -> None:
    """Reject invalid scoring settings without requiring any producer artifacts."""
    profile = tmp_path / "scoring.toml"
    if profile_text is not None:
        profile.write_text(profile_text, encoding="utf-8")
    config_path = tmp_path / "pipeline.toml"
    write_pipeline_config(
        config_path, section_options=[f'scoring_file = "{profile.as_posix()}"', inline]
    )
    with pytest.raises(exception, match=message):
        load_name_disambiguation_config(config_path)


def test_config_resolves_shared_inputs_and_six_output_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    write_pipeline_config(
        config_path,
        section_options=[
            "enable_reporting = false",
            "same_author_score_threshold = 5.0",
            "possible_author_score_threshold = 2.5",
            "weighted_asjc_min_publications = 21",
            "weighted_asjc_merge_threshold = 9.5",
        ],
    )
    config = load_name_disambiguation_config(config_path)
    assert config.matching_output.name == "resolved_researchers.csv"
    assert config.article_author_file_path.name == "article_author.csv"
    assert config.article_reference_file_path.name == "article_reference.parquet"
    assert config.enable_reporting is False
    assert config.same_author_score_threshold == 5.0
    assert config.possible_author_score_threshold == 2.5
    assert config.weighted_asjc_min_publications == 21
    assert config.weighted_asjc_merge_threshold == 9.5
    assert [path.name for path in config.outputs.all_paths()] == [
        "pair_decisions.csv",
        "clusters.csv",
        "final_author_selection.csv",
        "final_author_selection_scores.csv",
        "report.txt",
        "report.jsonl",
    ]


def test_disambiguation_config_preserves_defaults(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    write_pipeline_config(config_path)
    config = load_name_disambiguation_config(config_path)
    assert config.enable_reporting is True
    assert config.same_author_score_threshold == 6.0
    assert config.possible_author_score_threshold == 3.0
    assert config.weighted_asjc_min_publications == 8
    assert config.weighted_asjc_merge_threshold == 8.0
    assert config.max_workers == 1
    assert config.require_staff_asjc is True
    assert not config.manual_review_sc_ids


@pytest.mark.parametrize(
    ("setting", "expected"),
    [
        ("[101, 202]", frozenset({"101", "202"})),
        ("[]", frozenset()),
        ("101", None),
        ("[true]", None),
        ('["101"]', None),
        ("[0]", None),
        ("[-2]", None),
        ("[1.5]", None),
    ],
)
def test_picker_manual_review_requires_positive_integer_staff_ids(
    tmp_path: Path, setting: str, expected: frozenset[str] | None
) -> None:
    """Validate the run-specific Staff hold without requiring any external data."""
    config_path = tmp_path / "pipeline.toml"
    write_pipeline_config(config_path, section_options=[f"picker.manual_review_sc_ids = {setting}"])
    if expected is None:
        with pytest.raises(ValueError, match="manual_review_sc_ids"):
            load_name_disambiguation_config(config_path)
    else:
        config = load_name_disambiguation_config(config_path)
        assert config.manual_review_sc_ids == expected


@pytest.mark.parametrize(
    ("setting", "expected"), [("true", True), ("false", False), ('"false"', None), ("0", None)]
)
def test_picker_policy_requires_a_toml_boolean(
    tmp_path: Path, setting: str, expected: bool | None
) -> None:
    """Load only Boolean overrides for the stage-owned picker rule."""
    config_path = tmp_path / "pipeline.toml"
    write_pipeline_config(config_path, section_options=[f"picker.require_staff_asjc = {setting}"])
    if expected is None:
        with pytest.raises(TypeError, match="require_staff_asjc"):
            load_name_disambiguation_config(config_path)
    else:
        assert load_name_disambiguation_config(config_path).require_staff_asjc is expected


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("weighted_asjc_min_publications", "0"),
        ("weighted_asjc_min_publications", "true"),
        ("weighted_asjc_min_publications", "14.5"),
        ("weighted_asjc_merge_threshold", "nan"),
        ("weighted_asjc_merge_threshold", "inf"),
        ("weighted_asjc_merge_threshold", "2.5"),
    ],
)
def test_config_rejects_invalid_weighted_asjc_limits(tmp_path: Path, key: str, value: str) -> None:
    """Reject nonpositive counts and unusable merge thresholds."""
    config_path = tmp_path / "pipeline.toml"
    write_pipeline_config(config_path, section_options=[f"{key} = {value}"])
    with pytest.raises(ValueError, match=key):
        load_name_disambiguation_config(config_path)


def test_disambiguation_config_rejects_duplicate_upstream_and_external_paths(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "pipeline.toml"
    write_pipeline_config(
        config_path,
        section_options=['author_file_path = "tmp/duplicate-matches.csv"'],
    )

    with pytest.raises(ValueError, match="must not duplicate"):
        load_name_disambiguation_config(config_path)


def test_disambiguation_config_rejects_possible_threshold_above_same_threshold(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "pipeline.toml"
    write_pipeline_config(
        config_path,
        section_options=[
            "same_author_score_threshold = 2.0",
            "possible_author_score_threshold = 3.0",
        ],
    )
    with pytest.raises(ValueError, match="possible_author_score_threshold"):
        load_name_disambiguation_config(config_path)


def test_output_directory_is_resolved_and_artifacts_are_derived(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    entries = [
        "[data]",
        'researcher_file_path = "/tmp/researchers.csv"',
        'candidate_authors_file = "/tmp/authors.csv"',
        'article_author_file_path = "/tmp/articles.csv"',
        'article_reference_file_path = "/tmp/references.parquet"',
        "",
        "[name_matching]",
        "[name_matching.outputs]",
        'directory = "/tmp/name-matching"',
        "",
        "[name_disambiguation]",
        "[name_disambiguation.outputs]",
        f'directory = "{tmp_path / "outputs"}"',
    ]
    config_path.write_text("\n".join(entries), encoding="utf-8")
    config = load_name_disambiguation_config(config_path)
    assert config.outputs.all_paths() == (
        tmp_path / "outputs/pair_decisions.csv",
        tmp_path / "outputs/clusters.csv",
        tmp_path / "outputs/final_author_selection.csv",
        tmp_path / "outputs/final_author_selection_scores.csv",
        tmp_path / "outputs/report.txt",
        tmp_path / "outputs/report.jsonl",
    )


def test_shared_data_inputs_resolve_matcher_and_article_paths(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        """[data]
researcher_file_path = "data/researchers.csv"
candidate_authors_file = "data/authors.csv"
article_author_file_path = "data/article.csv"
article_reference_file_path = "data/references.parquet"

[name_matching]
[name_matching.outputs]
directory = "tmp/name-matching"

[name_disambiguation.outputs]
directory = "tmp/disambiguation"
""",
        encoding="utf-8",
    )

    config = load_name_disambiguation_config(config_path)

    assert config.matching_output.name == "resolved_researchers.csv"
    assert config.article_author_file_path.name == "article.csv"
    assert config.article_reference_file_path.name == "references.parquet"
    assert config.outputs.pair_decisions.name == "pair_decisions.csv"


def test_disambiguation_config_checks_external_inputs_and_output_overwrite(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.toml"
    config_path.write_text(
        "\n".join(
            [
                "[data]",
                'researcher_file_path = "/tmp/researchers.csv"',
                'candidate_authors_file = "/tmp/authors.csv"',
                f'article_author_file_path = "{tmp_path / "missing-articles.csv"}"',
                f'article_reference_file_path = "{tmp_path / "missing-references.parquet"}"',
                "",
                "[name_matching]",
                "[name_matching.outputs]",
                'directory = "/tmp/name-matching"',
                "",
                "[name_disambiguation]",
                "",
                "[name_disambiguation.outputs]",
                f'directory = "{tmp_path / "outputs"}"',
            ]
        ),
        encoding="utf-8",
    )
    config = load_name_disambiguation_config(config_path)
    with pytest.raises(FileNotFoundError, match="Missing name-disambiguation external inputs"):
        config.check_external_inputs_exist()
    output_path = config.outputs.pair_decisions
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.touch()
    with pytest.raises(FileExistsError, match="outputs already exist"):
        config.check_output_paths()
    config.check_output_paths(overwrite=True)


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_disambiguation_config_rejects_invalid_worker_count(
    tmp_path: Path, workers: object
) -> None:
    config_path = tmp_path / "pipeline.toml"
    value = str(workers).lower() if isinstance(workers, bool) else str(workers)
    write_pipeline_config(config_path, section_options=[f"max_workers = {value}"])
    with pytest.raises((ValueError, TypeError), match="max_workers"):
        load_name_disambiguation_config(config_path)
