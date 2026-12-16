# Copyright © 2026 TU Wien

"""Resolve configuration and dataset paths from the repository root."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]


def resolve_config_path(value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    """Expand and resolve a config path against the project root.

    :param value: Absolute or project-relative path.
    :param base: Base directory for relative paths.
    :return: Resolved absolute path.
    """
    expanded = Path(os.path.expandvars(str(value))).expanduser()
    return expanded.resolve() if expanded.is_absolute() else (base / expanded).resolve()
