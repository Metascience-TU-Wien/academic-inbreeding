# Copyright © 2026 TU Wien

"""Assemble the shared pipeline configuration across configured stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from acib.mobility.config import MobilityConfig
from acib.name_disambiguation.config import NameDisambiguationConfig
from acib.name_matching.config import NameMatchingConfig
from acib.regression.config import RegressionConfig
from acib.statistical_matching.config import StatisticalMatchingConfig

from ._toml import (
    _data_path,
    _read_config,
    _table,
)
from .disambiguation import load_name_disambiguation_config
from .mobility import load_mobility_config
from .name_matching import load_name_matching_config
from .regression import load_regression_config
from .statistical_matching import load_statistical_matching_config


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Paths to external datasets shared across pipeline stages."""

    researcher_file_path: Path
    candidate_authors_file: Path
    article_author_file_path: Path | None = None
    article_reference_file_path: Path | None = None
    author_affiliations_file_path: Path | None = None
    article_impact_file_path: Path | None = None
    disruption_indicator_file_path: Path | None = None


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Configurations for the independently invoked migrated pipeline stages."""

    data: DataConfig
    name_matching: NameMatchingConfig
    name_disambiguation: NameDisambiguationConfig | None = None
    mobility: MobilityConfig | None = None
    regression: RegressionConfig | None = None
    statistical_matching: StatisticalMatchingConfig | None = None


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    """Load configuration and dependencies for the migrated pipeline stages.

    :param path: Pipeline TOML file.
    :return: Centralized data paths and configured stage settings.
    """
    raw = _read_config(path)
    data = _table(raw, "data", required=False)
    _table(raw, "name_matching", required=True)
    disambiguation_section = _table(raw, "name_disambiguation", required=False)
    researchers = _data_path(data, "researcher_file_path", required=True)
    scopus_authors = _data_path(data, "candidate_authors_file", required=True)
    article_author = _data_path(
        data, "article_author_file_path", required=bool(disambiguation_section)
    )
    article_reference = _data_path(
        data, "article_reference_file_path", required=bool(disambiguation_section)
    )
    author_affiliations = _data_path(data, "author_affiliations_file_path", required=False)
    article_impact = _data_path(data, "article_impact_file_path", required=False)
    disruption_indicators = _data_path(data, "disruption_indicator_file_path", required=False)
    assert researchers is not None and scopus_authors is not None
    data_config = DataConfig(
        researchers,
        scopus_authors,
        article_author,
        article_reference,
        author_affiliations,
        article_impact,
        disruption_indicators,
    )
    matching_config = load_name_matching_config(path)
    disambiguation_config = (
        load_name_disambiguation_config(path) if disambiguation_section else None
    )
    mobility_config = load_mobility_config(path) if "mobility" in raw else None
    regression_config = load_regression_config(path) if "regression" in raw else None
    statistical_matching_config = (
        load_statistical_matching_config(path) if "statistical_matching" in raw else None
    )
    return PipelineConfig(
        data_config,
        matching_config,
        disambiguation_config,
        mobility_config,
        regression_config,
        statistical_matching_config,
    )
