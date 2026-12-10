# Copyright © 2026 TU Wien

"""Configuration for the independently executable disambiguation stage."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from acib.name_disambiguation.constants import (
    CLUSTERS_FILENAME,
    DEFAULT_REQUIRE_STAFF_ASJC,
    DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD,
    DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS,
    FINAL_AUTHOR_SELECTION_FILENAME,
    FINAL_AUTHOR_SELECTION_SCORES_FILENAME,
    PAIR_DECISIONS_FILENAME,
    REPORT_JSONL_FILENAME,
    REPORT_TXT_FILENAME,
    TEMPORAL_HARD_GAP_YEARS,
)
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR,
    PairScoringWeights,
    validate_max_publication_gap_years,
)


@dataclass(frozen=True, slots=True)
class NameDisambiguationOutputs:
    """Output directory with canonical paths for six disambiguation artifacts."""

    directory: Path

    @property
    def pair_decisions(self) -> Path:
        """Return the pairwise-decision CSV path."""
        return self.directory / PAIR_DECISIONS_FILENAME

    @property
    def clusters(self) -> Path:
        """Return the cluster-membership CSV path."""
        return self.directory / CLUSTERS_FILENAME

    @property
    def final_author_selection(self) -> Path:
        """Return the final researcher-selection CSV path."""
        return self.directory / FINAL_AUTHOR_SELECTION_FILENAME

    @property
    def final_author_selection_scores(self) -> Path:
        """Return the candidate-cluster score CSV path."""
        return self.directory / FINAL_AUTHOR_SELECTION_SCORES_FILENAME

    @property
    def report_txt(self) -> Path:
        """Return the human-readable report path."""
        return self.directory / REPORT_TXT_FILENAME

    @property
    def report_jsonl(self) -> Path:
        """Return the JSON-lines report path."""
        return self.directory / REPORT_JSONL_FILENAME

    def all_paths(self) -> tuple[Path, ...]:
        """Return output paths in write order.

        :return: Configured artifact paths in persistence order.
        """
        return (
            self.pair_decisions,
            self.clusters,
            self.final_author_selection,
            self.final_author_selection_scores,
            self.report_txt,
            self.report_jsonl,
        )


@dataclass(frozen=True, slots=True)
class NameDisambiguationConfig:
    """Resolved upstream/data inputs and scoring options for one run.

    :param matching_output: Resolved name-matching artifact.
    :param article_author_file_path: Article-author evidence dataset.
    :param article_reference_file_path: Citation-edge evidence dataset.
    :param outputs: Paths for all disambiguation artifacts.
    :param enable_reporting: Whether to print reports to standard output.
    :param same_author_score_threshold: Minimum same-author pair score.
    :param possible_author_score_threshold: Minimum possible-match pair score.
    :param weighted_asjc_min_publications: Minimum distinct publications required per profile.
    :param weighted_asjc_merge_threshold: Minimum same-author score for eligible pairs.
    :param scoring_weights: Numeric weights for pair evidence.
    :param require_initial_only_anchor: Require strong evidence for an initial-only name match.
    :param max_publication_gap_years: Maximum newly introduced publication gap during clustering.
    :param require_staff_asjc: Require staff subject evidence for automatic final selection.
    :param max_workers: Maximum batch worker processes.
    :param candidate_authors_file: Original candidate CSV with structured names and direct IDs.
    :param author_affiliations_file_path: Optional GeoPackage enabling author address evidence.
    :param candidate_authors_encoding: Encoding already configured for the original candidate CSV.
    :param manual_review_sc_ids: Staff IDs excluded from automatic final selection.
    """

    matching_output: Path
    article_author_file_path: Path
    article_reference_file_path: Path
    outputs: NameDisambiguationOutputs
    enable_reporting: bool = True
    same_author_score_threshold: float = 6.0
    possible_author_score_threshold: float = 3.0
    max_workers: int = 1
    candidate_authors_file: Path | None = None
    author_affiliations_file_path: Path | None = None
    candidate_authors_encoding: str = "utf-8-sig"
    weighted_asjc_min_publications: int = DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS
    weighted_asjc_merge_threshold: float = DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD
    scoring_weights: PairScoringWeights = DEFAULT_PAIR_SCORING_WEIGHTS
    require_initial_only_anchor: bool = DEFAULT_REQUIRE_INITIAL_ONLY_ANCHOR
    max_publication_gap_years: int = TEMPORAL_HARD_GAP_YEARS
    require_staff_asjc: bool = DEFAULT_REQUIRE_STAFF_ASJC
    manual_review_sc_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """Enforce scoring and worker constraints.

        :raises ValueError: If thresholds or worker count are invalid.
        :raises TypeError: If the staff ASJC requirement is not a Boolean.
        """
        if not isinstance(self.require_staff_asjc, bool):
            raise TypeError("name_disambiguation.picker.require_staff_asjc must be a Boolean")
        validate_max_publication_gap_years(self.max_publication_gap_years)
        if self.same_author_score_threshold < 0:
            raise ValueError("same_author_score_threshold must be nonnegative")
        if self.possible_author_score_threshold < 0:
            raise ValueError("possible_author_score_threshold must be nonnegative")
        if self.possible_author_score_threshold > self.same_author_score_threshold:
            raise ValueError(
                "possible_author_score_threshold must be less than or equal to "
                "same_author_score_threshold"
            )
        if (
            not isinstance(self.weighted_asjc_min_publications, int)
            or isinstance(self.weighted_asjc_min_publications, bool)
            or self.weighted_asjc_min_publications < 1
        ):
            raise ValueError("weighted_asjc_min_publications must be a positive integer")
        if (
            isinstance(self.weighted_asjc_merge_threshold, bool)
            or not isfinite(self.weighted_asjc_merge_threshold)
            or self.weighted_asjc_merge_threshold < self.possible_author_score_threshold
        ):
            raise ValueError(
                "weighted_asjc_merge_threshold must be finite and at least "
                "possible_author_score_threshold"
            )
        if (
            not isinstance(self.max_workers, int)
            or isinstance(self.max_workers, bool)
            or self.max_workers < 1
        ):
            raise ValueError("max_workers must be a positive integer")
        if self.author_affiliations_file_path is not None and self.candidate_authors_file is None:
            raise ValueError("Author affiliation lookup requires the original candidate CSV")

    def external_inputs(self) -> tuple[tuple[str, Path], ...]:
        """List the canonical external inputs consumed by this configuration.

        :return: TOML keys and resolved paths for required datasets.
        """
        inputs: tuple[tuple[str, Path], ...] = (
            ("[data].article_author_file_path", self.article_author_file_path),
            ("[data].article_reference_file_path", self.article_reference_file_path),
        )
        if self.candidate_authors_file is not None:
            inputs += (("[data].candidate_authors_file", self.candidate_authors_file),)
        if self.author_affiliations_file_path is not None:
            inputs += (
                ("[data].author_affiliations_file_path", self.author_affiliations_file_path),
            )
        return inputs

    def check_external_inputs_exist(self) -> None:
        """Verify required external evidence inputs.

        :raises FileNotFoundError: If an enabled external input is absent.
        """
        missing = [f"{key}: {path}" for key, path in self.external_inputs() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing name-disambiguation external inputs: " + ", ".join(missing)
            )

    def check_output_paths(self, *, overwrite: bool = False) -> None:
        """Reject existing artifacts unless replacement was explicitly requested.

        :param overwrite: Permit replacement of existing stage outputs.
        :raises FileExistsError: If any output exists and overwrite is disabled.
        """
        existing = [path for path in self.outputs.all_paths() if path.exists()]
        if existing and not overwrite:
            raise FileExistsError(
                "Name-disambiguation outputs already exist; use --overwrite to replace: "
                + ", ".join(map(str, existing))
            )


def load_name_disambiguation_config(path: str | Path) -> NameDisambiguationConfig:
    """Load disambiguation settings through the shared pipeline loader.

    :param path: Pipeline TOML path.
    :return: Resolved stage configuration.
    :raises KeyError: If the disambiguation stage is not configured.
    """
    from acib.pipeline.config import load_name_disambiguation_config as load_config

    return load_config(path)
