# Copyright © 2026 TU Wien

"""Read and validate the configured Mobility inputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from acib.common.tables import read_table
from acib.mobility.config import MobilityConfig
from acib.mobility.schemas import (
    MobilityAffiliationSchema,
    MobilityArticleAuthorSchema,
)
from acib.schemas.matching import (
    MATCHING_AFFILIATION_ID_DTYPES,
    validate_matching_csv_rows,
)
from acib.schemas.researchers import ResearcherDisambiguationSelectionSchema

_RESEARCHER_METADATA_STRING_DTYPES = {
    **MATCHING_AFFILIATION_ID_DTYPES,
    "person_functions": "string",
    "institute_link": "string",
    "person_location_link": "string",
    "orcid": "string",
}


@dataclass(frozen=True, slots=True)
class MobilityInputs:
    """Validated in-memory inputs for mobility analysis.

    :param authors: Final researcher-author selections.
    :param researcher_metadata: Matching output with researcher metadata.
    :param articles: Article-author evidence rows.
    :param affiliations: Geospatial affiliation crosswalk.
    """

    authors: pd.DataFrame
    researcher_metadata: pd.DataFrame
    articles: pd.DataFrame
    affiliations: pd.DataFrame


def load_mobility_inputs(config: MobilityConfig) -> MobilityInputs:
    """Load configured mobility inputs and validate their stage contracts.

    :param config: Resolved canonical mobility paths.
    :return: Validated in-memory mobility inputs.
    :raises FileNotFoundError: If any configured input is absent.
    :raises ImportError: If GeoPandas is unavailable for the GeoPackage input.
    """
    config.check_input_paths()
    authors = ResearcherDisambiguationSelectionSchema.validate(
        _read_mobility_dataframe(config.authors), lazy=True
    )
    researcher_metadata = validate_matching_csv_rows(
        _read_mobility_dataframe(
            config.researcher_metadata,
            dtype=_RESEARCHER_METADATA_STRING_DTYPES,
        )
    )
    articles = MobilityArticleAuthorSchema.validate(
        _read_mobility_dataframe(config.article_author), lazy=True
    )
    affiliations = _read_mobility_geodataframe(config.affiliations)
    affiliation_attributes = pd.DataFrame(
        affiliations.drop(columns=[affiliations.geometry.name], errors="ignore")
    )
    MobilityAffiliationSchema.validate(affiliation_attributes, lazy=True)
    return MobilityInputs(
        authors=authors,
        researcher_metadata=researcher_metadata,
        articles=articles,
        affiliations=affiliations,
    )


def _read_mobility_dataframe(
    path: Path,
    *,
    dtype: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Read a configured mobility CSV or Parquet table.

    :param path: Input file path.
    :param dtype: Optional CSV column dtypes.
    :return: Loaded table.
    """
    return read_table(path, low_memory=False, dtype=dtype)


def _read_mobility_geodataframe(path: Path) -> pd.DataFrame:
    """Read the configured affiliation GeoPackage.

    :param path: GeoPackage path.
    :return: Geospatial affiliation records.
    :raises ImportError: If GeoPandas is unavailable.
    """
    try:
        import geopandas as gpd
    except ImportError as exc:
        raise ImportError("geopandas is required to read mobility affiliation files") from exc
    return gpd.read_file(path)
