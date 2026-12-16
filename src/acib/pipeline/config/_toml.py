# Copyright © 2026 TU Wien

"""Read canonical pipeline TOML and validate shared declarations."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .paths import resolve_config_path


def _read_config(path: str | Path) -> dict[str, Any]:
    config_path = resolve_config_path(path)
    with config_path.open("rb") as stream:
        raw = tomllib.load(stream)
    return raw


def _table(raw: Mapping[str, Any], name: str, *, required: bool) -> Mapping[str, Any]:
    value = raw.get(name)
    if value is None and not required:
        return {}
    if not isinstance(value, dict):
        raise KeyError(f"Missing or invalid config section [{name}]")
    return value


def _data_path(data: Mapping[str, Any], key: str, *, required: bool) -> Path | None:
    """Resolve one canonical external dataset declaration.

    :param data: The shared ``[data]`` TOML table.
    :param key: Canonical external dataset key.
    :param required: Whether the key must be configured.
    :return: Resolved project-root-relative or absolute path.
    :raises KeyError: If a required key is absent.
    :raises TypeError: If a configured key is not a string or path.
    """
    value = data.get(key)
    if value is None:
        if required:
            raise KeyError(f"Missing required external dataset path: [data].{key}")
        return None
    if not isinstance(value, str):
        raise TypeError(f"[data].{key} must be a path string")
    return resolve_config_path(value)


def _reject_stage_path_duplicates(
    section: Mapping[str, Any], stage: str, keys: tuple[str, ...]
) -> None:
    """Reject stage-local path declarations owned by shared or producer config.

    :param section: Stage TOML table.
    :param stage: Stage name used in the error message.
    :param keys: Forbidden redundant path keys.
    :raises ValueError: If any redundant path key is present.
    """
    duplicates = sorted(set(keys).intersection(section))
    if duplicates:
        raise ValueError(
            f"[{stage}] must not duplicate shared or upstream paths; remove: "
            + ", ".join(f"[{stage}].{key}" for key in duplicates)
        )


def _positive_integer(section: Mapping[str, Any], key: str, default: int) -> int:
    value = section.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _nonnegative_number(section: Mapping[str, Any], key: str, default: float) -> float:
    value = section.get(key, default)
    if not isinstance(value, (float, int)) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{key} must be a nonnegative number")
    return float(value)
