# Copyright © 2026 TU Wien

"""Characterize the table readers' stage-specific file and dtype policies."""

from pathlib import Path

import pandas as pd
import pytest

from acib.mobility.input.loading import _read_mobility_dataframe
from acib.name_disambiguation.input.loading import read_dataframe
from acib.regression.input import read_table


@pytest.mark.parametrize("suffix", [".csv", ".CSV", ".txt"])
def test_csv_dispatch_and_identifier_dtypes(tmp_path: Path, suffix: str) -> None:
    """Keep lexical IDs only on request, and enforce Disambiguation's suffix policy."""
    path = tmp_path / f"evidence{suffix}"
    path.write_text("identifier,count\n000101,2\n", encoding="utf-8")
    expected = pd.DataFrame({"identifier": [101], "count": [2]})
    pd.testing.assert_frame_equal(read_table(str(path)), expected)
    lexical = expected.assign(identifier=pd.Series(["000101"], dtype="string"))
    pd.testing.assert_frame_equal(
        _read_mobility_dataframe(path, dtype={"identifier": "string"}), lexical
    )
    if suffix == ".txt":
        with pytest.raises(ValueError, match="Unsupported input format"):
            read_dataframe(path)
    else:
        pd.testing.assert_frame_equal(read_dataframe(path), expected)


def test_parquet_dtype_and_case_insensitive_disambiguation(tmp_path: Path) -> None:
    """Mobility's CSV dtype override must not affect Parquet."""
    expected = pd.DataFrame({"identifier": pd.Series(["000101", None], dtype="string")})
    path = tmp_path / "evidence.parquet"
    expected.to_parquet(path, index=False)
    pd.testing.assert_frame_equal(read_table(path), expected)
    pd.testing.assert_frame_equal(
        _read_mobility_dataframe(path, dtype={"identifier": "int64"}), expected
    )
    upper = path.rename(tmp_path / "evidence.PARQUET")
    pd.testing.assert_frame_equal(read_dataframe(upper), expected)


def test_only_disambiguation_wraps_read_errors(tmp_path: Path) -> None:
    """Preserve each stage's exception type for absent evidence."""
    path = tmp_path / "absent.csv"
    for reader in (read_table, _read_mobility_dataframe):
        with pytest.raises(FileNotFoundError):
            reader(path)
    with pytest.raises(ValueError, match="Could not read configured input") as error:
        read_dataframe(path)
    assert isinstance(error.value.__cause__, FileNotFoundError)
