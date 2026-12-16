# Copyright © 2026 TU Wien

"""Load disambiguation settings, paths, and optional scoring profiles."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from typing import Any

from acib.name_disambiguation.config import (
    NameDisambiguationConfig,
    NameDisambiguationOutputs,
)
from acib.name_disambiguation.constants import (
    DEFAULT_REQUIRE_STAFF_ASJC,
    DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD,
    DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS,
)
from acib.name_disambiguation.scoring_config import (
    DEFAULT_PAIR_SCORING_WEIGHTS,
    SCORING_RULE_KEYS,
    PairScoringRules,
    PairScoringWeights,
    parse_pair_scoring_rules,
    parse_pair_scoring_weights,
)

from ._toml import (
    _data_path,
    _nonnegative_number,
    _positive_integer,
    _read_config,
    _reject_stage_path_duplicates,
    _table,
)
from .name_matching import load_name_matching_config
from .paths import resolve_config_path

_DISAMBIGUATION_THRESHOLD_KEYS = frozenset(
    {
        "same_author_score_threshold",
        "possible_author_score_threshold",
        "weighted_asjc_min_publications",
        "weighted_asjc_merge_threshold",
    }
)


def load_name_disambiguation_config(path: str | Path) -> NameDisambiguationConfig:
    """Load disambiguation, its matching dependency, and centralized evidence inputs.

    :param path: Pipeline TOML file.
    :return: Disambiguation configuration.
    :raises KeyError: If required inputs, outputs, or stage sections are missing.
    :raises ValueError: If stage dependencies or legacy path declarations conflict.
    """
    raw = _read_config(path)
    section = _table(raw, "name_disambiguation", required=True)
    _reject_stage_path_duplicates(
        section,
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
    matching = load_name_matching_config(path)
    data = _table(raw, "data", required=False)
    article_author = _data_path(data, "article_author_file_path", required=True)
    article_reference = _data_path(data, "article_reference_file_path", required=True)
    assert article_author is not None and article_reference is not None
    reporting = section.get("enable_reporting", True)
    if not isinstance(reporting, bool):
        raise TypeError("name_disambiguation.enable_reporting must be a TOML boolean")
    thresholds, weights, rules = _load_disambiguation_scoring(section)
    if "require_staff_asjc" in section:
        raise ValueError("require_staff_asjc belongs in [name_disambiguation.picker]")
    picker = _table(section, "picker", required=False)
    if unknown := picker.keys() - {"require_staff_asjc", "manual_review_sc_ids"}:
        raise ValueError(f"Unknown disambiguation picker settings: {', '.join(sorted(unknown))}")
    manual_review_ids = picker.get("manual_review_sc_ids", [])
    if not isinstance(manual_review_ids, list) or any(
        type(value) is not int or value < 1 for value in manual_review_ids
    ):
        raise ValueError("name_disambiguation.picker.manual_review_sc_ids must list positive IDs")
    return NameDisambiguationConfig(
        matching_output=matching.outputs.resolved_researchers,
        article_author_file_path=article_author,
        article_reference_file_path=article_reference,
        outputs=_load_disambiguation_outputs(section),
        enable_reporting=reporting,
        same_author_score_threshold=_nonnegative_number(
            thresholds, "same_author_score_threshold", 6.0
        ),
        possible_author_score_threshold=_nonnegative_number(
            thresholds, "possible_author_score_threshold", 3.0
        ),
        weighted_asjc_min_publications=_positive_integer(
            thresholds, "weighted_asjc_min_publications", DEFAULT_WEIGHTED_ASJC_MIN_PUBLICATIONS
        ),
        weighted_asjc_merge_threshold=_nonnegative_number(
            thresholds, "weighted_asjc_merge_threshold", DEFAULT_WEIGHTED_ASJC_MERGE_THRESHOLD
        ),
        scoring_weights=weights,
        require_initial_only_anchor=rules.require_initial_only_anchor,
        max_publication_gap_years=rules.max_publication_gap_years,
        require_staff_asjc=picker.get("require_staff_asjc", DEFAULT_REQUIRE_STAFF_ASJC),
        manual_review_sc_ids=frozenset(map(str, manual_review_ids)),
        max_workers=_positive_integer(section, "max_workers", 1),
        candidate_authors_file=matching.candidate_authors_file,
        candidate_authors_encoding=matching.encoding,
        author_affiliations_file_path=_data_path(
            data, "author_affiliations_file_path", required=False
        ),
    )


def _load_disambiguation_scoring(
    section: Mapping[str, Any],
) -> tuple[Mapping[str, Any], PairScoringWeights, PairScoringRules]:
    """Resolve the single owner of pair-scoring settings.

    :param section: Pipeline's disambiguation table.
    :return: Threshold values, resolved weights, and resolved merge safeguards.
    :raises FileNotFoundError: If the configured scoring profile is absent.
    :raises ValueError: If the profile is invalid or duplicates inline settings.
    :raises TypeError: If the anchor rule is not a boolean.
    """
    path = section.get("scoring_file")
    if "weights" in section or "thresholds" in section:
        raise ValueError("Disambiguation [thresholds] and [weights] belong in the scoring file")
    if "rules" in section or SCORING_RULE_KEYS.intersection(section):
        raise ValueError("Each disambiguation rule belongs in the scoring file's [rules] table")
    if path is None:
        return (
            section,
            DEFAULT_PAIR_SCORING_WEIGHTS,
            PairScoringRules(),
        )
    if not isinstance(path, str) or not path.strip():
        raise ValueError("name_disambiguation.scoring_file must be a nonempty TOML path")
    if duplicates := _DISAMBIGUATION_THRESHOLD_KEYS.intersection(section):
        raise ValueError(
            "Disambiguation scoring_file cannot be combined with inline settings: "
            + ", ".join(sorted(duplicates))
        )
    profile = _read_config(path)
    if unknown := profile.keys() - {"thresholds", "weights", "rules"}:
        raise ValueError(f"Unknown disambiguation scoring tables: {', '.join(sorted(unknown))}")
    thresholds = _table(profile, "thresholds", required=False)
    if unknown := thresholds.keys() - _DISAMBIGUATION_THRESHOLD_KEYS:
        raise ValueError(f"Unknown disambiguation thresholds: {', '.join(sorted(unknown))}")
    for key in thresholds.keys() - {"weighted_asjc_min_publications"}:
        if not isfinite(_nonnegative_number(thresholds, key, 0.0)):
            raise ValueError(f"{key} must be finite")
    return (
        thresholds,
        parse_pair_scoring_weights(_table(profile, "weights", required=False)),
        parse_pair_scoring_rules(_table(profile, "rules", required=False)),
    )


def _load_disambiguation_outputs(section: Mapping[str, Any]) -> NameDisambiguationOutputs:
    outputs = section.get("outputs")
    if outputs is None:
        raise KeyError("Missing required [name_disambiguation.outputs] table")
    if not isinstance(outputs, dict):
        raise TypeError("[name_disambiguation.outputs] must be a TOML table")
    if set(outputs) != {"directory"}:
        raise ValueError("[name_disambiguation.outputs] must contain only 'directory'")
    value = outputs["directory"]
    if not isinstance(value, str):
        raise TypeError("[name_disambiguation.outputs].directory must be a path string")
    return NameDisambiguationOutputs(directory=resolve_config_path(value))
