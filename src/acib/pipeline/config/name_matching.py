# Copyright © 2026 TU Wien

"""Load settings and paths for name matching."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from acib.name_matching.config import (
    NameMatchingConfig,
    NameMatchingOutputs,
)

from ._toml import (
    _data_path,
    _positive_integer,
    _read_config,
    _reject_stage_path_duplicates,
    _table,
)
from .paths import resolve_config_path


def load_name_matching_config(path: str | Path) -> NameMatchingConfig:
    """Load the matching stage and its centralized external input paths.

    :param path: Pipeline TOML file.
    :return: Name-matching configuration.
    :raises KeyError: If required sections or paths are missing.
    :raises ValueError: If duplicated legacy and shared paths conflict.
    """
    raw = _read_config(path)
    section = _table(raw, "name_matching", required=True)
    _reject_stage_path_duplicates(
        section,
        "name_matching",
        (
            "researcher_file_path",
            "candidate_authors_file",
            "resolved_matches_output_file_path",
        ),
    )
    data = _table(raw, "data", required=False)
    researchers = _data_path(data, "researcher_file_path", required=True)
    authors = _data_path(data, "candidate_authors_file", required=True)
    assert researchers is not None and authors is not None
    aliases = section.get("enable_given_name_aliases", True)
    organization_filter = section.get("enable_organisation_filter", True)
    encoding = section.get("encoding", "utf-8-sig")
    if not isinstance(aliases, bool) or not isinstance(organization_filter, bool):
        raise TypeError("Name-matching flags must be TOML booleans")
    if not isinstance(encoding, str) or not encoding:
        raise ValueError("name_matching.encoding must be a nonempty string")
    return NameMatchingConfig(
        researcher_file_path=researchers,
        candidate_authors_file=authors,
        outputs=_load_name_matching_outputs(raw),
        enable_given_name_aliases=aliases,
        enable_organisation_filter=organization_filter,
        existing_scopus_author_id_column=section.get("existing_scopus_author_id_column"),
        max_workers=_positive_integer(section, "max_workers", 3),
        encoding=encoding,
    )


def _load_name_matching_outputs(raw: Mapping[str, Any]) -> NameMatchingOutputs:
    """Load the required matching output directory."""
    section = _table(_table(raw, "name_matching", required=True), "outputs", required=True)
    if set(section) != {"directory"}:
        raise ValueError("[name_matching.outputs] must contain only 'directory'")
    directory = section["directory"]
    if not isinstance(directory, str):
        raise TypeError("[name_matching.outputs].directory must be a path string")
    return NameMatchingOutputs(directory=resolve_config_path(directory))
