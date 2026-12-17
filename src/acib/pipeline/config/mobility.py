# Copyright © 2026 TU Wien

"""Load mobility settings and producer-owned artifact paths."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from acib.mobility.config import (
    MobilityConfig,
    MobilityOutputs,
)

from ._toml import (
    _data_path,
    _positive_integer,
    _read_config,
    _reject_stage_path_duplicates,
    _table,
)
from .disambiguation import _load_disambiguation_outputs
from .name_matching import load_name_matching_config
from .paths import resolve_config_path


def load_mobility_config(path: str | Path) -> MobilityConfig:
    """Load mobility inputs from their shared or producing-stage declarations.

    :param path: Pipeline TOML file.
    :return: Mobility configuration.
    :raises KeyError: If required dependencies, datasets, or outputs are absent.
    :raises TypeError: If a setting has the wrong TOML type.
    :raises ValueError: If obsolete mobility-owned input paths are present.
    """
    raw = _read_config(path)
    section = _table(raw, "mobility", required=True)
    data = _table(raw, "data", required=False)
    duplicate_path_keys = {
        "author_file_path",
        "researcher_metadata_file_path",
        "article_author_file_path",
        "article_reference_file_path",
        "author_affiliations_file_path",
        "mobility_results_path",
    }
    duplicates = sorted(duplicate_path_keys.intersection(section))
    if duplicates:
        raise ValueError(
            "Mobility paths must use their authoritative [data] or producing-stage "
            "declarations; remove [mobility]." + ", [mobility].".join(duplicates)
        )

    matching = load_name_matching_config(path)
    disambiguation_section = _table(raw, "name_disambiguation", required=True)
    _reject_stage_path_duplicates(
        disambiguation_section,
        "name_disambiguation",
        (
            "author_file_path",
            "article_author_file_path",
            "article_reference_file_path",
            "candidate_authors_file",
            "author_affiliations_file_path",
            "disambiguated_author_path",
        ),
    )
    disambiguation_outputs = _load_disambiguation_outputs(disambiguation_section)
    authors = disambiguation_outputs.final_author_selection
    articles = _data_path(data, "article_author_file_path", required=True)
    assert articles is not None
    gpkg = _data_path(data, "author_affiliations_file_path", required=True)
    assert gpkg is not None
    detect = section.get("enable_university_affiliation_inbreeding_detection", False)
    merge_professors = section.get("enable_coaffiliated_professor_merge", False)
    title_pattern = section.get("professor_title_pattern", "prof")
    method = section.get("early_affiliation_method", "first_n_publications")
    inbreeding_method = section.get("inbreeding_detection_method", "existing")
    share_threshold = section.get("institution_publication_share_threshold", 0.10)
    min_qualifying = _positive_integer(section, "min_qualifying_institutions", 2)
    if not isinstance(detect, bool) or not isinstance(merge_professors, bool):
        raise TypeError("Mobility detection and professor-merge options must be TOML booleans")
    if not isinstance(title_pattern, str) or not isinstance(method, str):
        raise TypeError("Mobility title pattern and early-affiliation method must be strings")
    if not isinstance(inbreeding_method, str):
        raise TypeError("Mobility inbreeding_detection_method must be a string")
    if (
        not isinstance(share_threshold, (int, float))
        or isinstance(share_threshold, bool)
        or not 0 < share_threshold < 1
    ):
        raise ValueError("institution_publication_share_threshold must be between 0 and 1")
    outputs_section = section.get("outputs")
    if not isinstance(outputs_section, dict):
        raise KeyError("Missing required [mobility.outputs] table")
    outputs = _load_mobility_outputs(outputs_section)
    min_history = section.get("min_publication_history_years")
    if min_history is not None and (
        not isinstance(min_history, int) or isinstance(min_history, bool) or min_history < 0
    ):
        raise ValueError("min_publication_history_years must be a nonnegative integer or null")
    return MobilityConfig(
        authors=authors,
        researcher_metadata=matching.outputs.resolved_researchers,
        article_author=articles,
        affiliations=gpkg,
        outputs=outputs,
        enable_university_affiliation_inbreeding_detection=detect,
        enable_coaffiliated_professor_merge=merge_professors,
        professor_title_pattern=title_pattern,
        first_affiliation_publication_count=_positive_integer(
            section, "first_affiliation_publication_count", 3
        ),
        early_affiliation_method=method,
        inbreeding_detection_method=inbreeding_method,
        institution_publication_share_threshold=float(share_threshold),
        min_qualifying_institutions=min_qualifying,
        first_affiliation_year_count=_positive_integer(section, "first_affiliation_year_count", 2),
        min_publication_history_years=min_history,
        max_workers=_positive_integer(section, "max_workers", 3),
    )


def _load_mobility_outputs(section: Mapping[str, Any]) -> MobilityOutputs:
    """Resolve the four explicitly owned mobility output artifacts.

    :param section: The ``[mobility.outputs]`` TOML table.
    :return: Resolved mobility output paths.
    :raises KeyError: If an output declaration is missing.
    :raises TypeError: If an output path is not a string.
    """
    if set(section) != {"directory"}:
        raise ValueError("[mobility.outputs] must contain only 'directory'")
    value = section["directory"]
    if not isinstance(value, str):
        raise TypeError("[mobility.outputs].directory must be a path string")
    return MobilityOutputs(directory=resolve_config_path(value))
