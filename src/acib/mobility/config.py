# Copyright © 2026 TU Wien

"""Configuration models for academic mobility analysis."""

from dataclasses import dataclass
from pathlib import Path

from acib.mobility.constants import (
    AUTHOR_AFFILIATIONS_FILENAME,
    AUTHOR_ARTICLES_FILENAME,
    AUTHOR_INBREEDING_PROXY_FILENAME,
    EARLY_AFFILIATION_METHODS,
)


@dataclass(frozen=True, slots=True)
class MobilityOutputs:
    """Configured artifacts produced by the mobility stage.

    :param directory: Directory containing the mobility CSV artifacts.
    """

    directory: Path

    @property
    def author_affiliations(self) -> Path:
        """Return the author-affiliations artifact path."""
        return self.directory / AUTHOR_AFFILIATIONS_FILENAME

    @property
    def author_inbreeding_proxy(self) -> Path:
        """Return the author-inbreeding-proxy artifact path."""
        return self.directory / AUTHOR_INBREEDING_PROXY_FILENAME

    @property
    def author_articles(self) -> Path:
        """Return the profile-author articles artifact path."""
        return self.directory / AUTHOR_ARTICLES_FILENAME

    def all_paths(self) -> tuple[Path, ...]:
        """Return mobility artifact paths in source write order.

        :return: Configured output paths.
        """
        return (
            self.author_affiliations,
            self.author_inbreeding_proxy,
            self.author_articles,
        )


@dataclass(frozen=True, slots=True)
class MobilityConfig:
    """Resolved mobility dependencies, outputs, and source-compatible options.

    :param authors: Final author-selection artifact from name disambiguation.
    :param researcher_metadata: Researcher metadata artifact from name matching.
    :param article_author: External article-author evidence dataset.
    :param affiliations: External GeoPackage affiliation dataset.
    :param outputs: Explicit paths for the mobility artifacts.
    :param enable_university_affiliation_inbreeding_detection: Use the stricter
        university/early-affiliation inbreeding rule.
    :param enable_coaffiliated_professor_merge: Merge professor rows for the
        same selected author profile in memory.
    :param professor_title_pattern: Raw title pattern for professor filtering.
    :param first_affiliation_publication_count: Number of early publications
        considered by the publication-count method.
    :param early_affiliation_method: Early-affiliation estimation method.
    :param inbreeding_detection_method: Selected inbreeding classification rule.
    :param institution_publication_share_threshold: Strict institution-share cutoff.
    :param min_qualifying_institutions: Minimum institutions above the cutoff.
    :param first_affiliation_year_count: Number of years in the early window.
    :param min_publication_history_years: Optional minimum history length.
    :param max_workers: Maximum preprocessing/analysis worker processes.
    """

    authors: Path
    researcher_metadata: Path
    article_author: Path
    affiliations: Path
    outputs: MobilityOutputs
    enable_university_affiliation_inbreeding_detection: bool = False
    enable_coaffiliated_professor_merge: bool = False
    professor_title_pattern: str = "prof"
    first_affiliation_publication_count: int = 3
    early_affiliation_method: str = "first_n_publications"
    inbreeding_detection_method: str = "existing"
    institution_publication_share_threshold: float = 0.10
    min_qualifying_institutions: int = 2
    first_affiliation_year_count: int = 2
    min_publication_history_years: int | None = None
    max_workers: int = 3

    def __post_init__(self) -> None:
        """Validate mobility options without changing source defaults.

        :raises ValueError: If an option is outside the source-supported range.
        """
        if self.early_affiliation_method not in EARLY_AFFILIATION_METHODS:
            raise ValueError(
                "early_affiliation_method must be 'first_n_publications' or 'first_n_years'"
            )
        if self.inbreeding_detection_method not in {
            "existing",
            "institution_publication_share",
        }:
            raise ValueError(
                "inbreeding_detection_method must be 'existing' or "
                "'institution_publication_share'"
            )
        if not 0 < self.institution_publication_share_threshold < 1:
            raise ValueError("institution_publication_share_threshold must be between 0 and 1")
        if self.min_qualifying_institutions < 1:
            raise ValueError("min_qualifying_institutions must be at least one")
        if self.first_affiliation_publication_count < 1:
            raise ValueError("first_affiliation_publication_count must be at least one")
        if self.first_affiliation_year_count < 1:
            raise ValueError("first_affiliation_year_count must be at least one")
        if (
            self.min_publication_history_years is not None
            and self.min_publication_history_years < 0
        ):
            raise ValueError("min_publication_history_years must be nonnegative or None")
        if self.max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        if len(set(self.outputs.all_paths())) != len(self.outputs.all_paths()):
            raise ValueError("Mobility output paths must be distinct")

    def check_input_paths(self) -> None:
        """Verify all mobility inputs and identify each artifact's producer.

        :raises FileNotFoundError: If a required external input or upstream
            artifact is absent.
        """
        inputs = (
            (
                "[name_disambiguation.outputs].final_author_selection",
                "name_disambiguation",
                self.authors,
            ),
            (
                "[name_matching.outputs].resolved_researchers",
                "name_matching",
                self.researcher_metadata,
            ),
            ("[data].article_author_file_path", "external dataset", self.article_author),
            (
                "[data].author_affiliations_file_path",
                "external dataset",
                self.affiliations,
            ),
        )
        missing = [
            f"{key} (producer: {producer}): {path}"
            for key, producer, path in inputs
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError("Missing required mobility inputs:\n- " + "\n- ".join(missing))
