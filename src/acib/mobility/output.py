# Copyright © 2026 TU Wien

"""Mobility output functions."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from acib.mobility.config import (
    MobilityOutputs,
)

from .models import (
    InbreedingResult,
)


def write_inbreeding_outputs(result: InbreedingResult, outputs: MobilityOutputs) -> None:
    """Write the three mobility analysis artifacts to CSV files.

    :param result: Tabular analysis outputs.
    :param outputs: Explicit paths for the three mobility artifacts.
    """
    artifacts = (
        (result.author_affiliations, outputs.author_affiliations),
        (result.author_summary, outputs.author_inbreeding_proxy),
        (result.author_articles, outputs.author_articles),
    )
    for frame, path in artifacts:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)


def write_unique_affiliation_chunks(
    affiliations: pd.DataFrame,
    output_path: Path,
    *,
    chunk_size: int = 1000,
) -> None:
    """Write affiliation rows as numbered CSV chunks.

    :param affiliations: Rows to write.
    :param output_path: Base path used to derive numbered chunk filenames.
    :param chunk_size: Maximum rows per output file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for chunk_index in range(math.ceil(len(affiliations) / chunk_size)):
        chunk = affiliations.iloc[chunk_index * chunk_size : (chunk_index + 1) * chunk_size]
        chunk.to_csv(output_path.with_stem(f"{output_path.stem}_{chunk_index + 1}"), index=False)
