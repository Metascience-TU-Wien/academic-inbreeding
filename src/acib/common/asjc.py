# Copyright © 2026 TU Wien

"""Shared scalar parsing of ASJC article evidence."""

import pandas as pd


def parse_subject_area_code(value: object) -> int | None:
    """Parse one finite, nonzero integral code through its text representation.

    :param value: Candidate scalar code.
    :return: Integer code, or ``None`` for a missing or invalid value.
    """
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        numeric = float(str(value).strip())
    except ValueError:
        return None
    # float.is_integer() also rejects NaN and infinity.
    if not numeric.is_integer():
        return None
    code = int(numeric)
    return code if code != 0 else None
