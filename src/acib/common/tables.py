# Copyright © 2026 TU Wien

"""Shared CSV and Parquet table loading."""

from pathlib import Path

import pandas as pd


def read_table(
    path: str | Path,
    *,
    dtype: dict[str, str] | None = None,
    low_memory: bool = True,
    case_insensitive_suffix: bool = False,
) -> pd.DataFrame:
    """Read a table using the caller's existing format and CSV inference policy.

    :param path: Configured table path.
    :param dtype: Optional column dtypes for CSV input only.
    :param low_memory: Whether CSV parsing uses chunk-based dtype inference.
    :param case_insensitive_suffix: Whether to match the Parquet extension case-insensitively.
    :return: Loaded table.
    """
    table_path = Path(path)
    suffix = table_path.suffix.casefold() if case_insensitive_suffix else table_path.suffix
    if suffix == ".parquet":
        return pd.read_parquet(table_path)
    return pd.read_csv(table_path, low_memory=low_memory, dtype=dtype)
