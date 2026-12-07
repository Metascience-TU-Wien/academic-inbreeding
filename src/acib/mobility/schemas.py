# Copyright © 2026 TU Wien

"""Stage-local contracts for mobility publication and affiliation inputs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing import Series

from acib.constants import (
    AFFILIATION_ID,
    AFFILIATION_ID_PARENT,
    AFFILIATION_ID_PARENT_CHATGPT,
    AFFILIATION_ID_PARENT_SPLINK_CHATGPT,
    AFFILIATION_NAME,
    AFFILIATION_PARENT_SOURCE,
    AFFILIATION_UMBRELLA_ID,
    EID,
)
from acib.mobility.constants import (
    AFFILIATION_ADDRESS,
    AFFILIATION_PREFERRED_NAME,
    AFFILIATION_TYPE,
    ARTICLE_AFFILIATION_ID,
    ARTICLE_COVER_DATE,
    ARTICLE_SUBTYPE,
    AUTHOR_AFFILIATION_TYPE,
    CITY,
    COUNTRY,
    IS_INBREEDING_PROXY,
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    MOBILITY_AUTHOR_PROFILE_ID,
    N_AUTHOR_AWAY_YEARS_ABROAD,
    N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
    N_AWAY_YEARS_ABROAD_PERIOD,
    N_AWAY_YEARS_DOMESTIC_PERIOD,
    UNMAPPED_AFFILIATION_ID,
)
from acib.name_disambiguation.constants import (
    AUTHOR_IDS,
    SELECTED_AUTHOR_IDS,
    SELECTED_HISTORY,
)


class MobilityArticleAuthorSchema(pa.DataFrameModel):
    """Validate article-author-affiliation rows used by mobility processing.

    Unlike the disambiguation evidence contract, this input must preserve each
    publication's affiliation list alongside its author list and cover date.
    Additional article metadata remains available to the mobility algorithms.
    """

    eid: Series[Any] = pa.Field(alias=EID, nullable=True)
    author_ids: Series[Any] = pa.Field(alias=AUTHOR_IDS, nullable=True)
    author_afids: Series[Any] = pa.Field(alias=ARTICLE_AFFILIATION_ID, nullable=True)
    cover_date: Series[Any] = pa.Field(alias=ARTICLE_COVER_DATE, nullable=True)

    class Config:
        """Keep source serialization and extra article metadata unchanged."""

        strict = False
        coerce = False


class MobilityAffiliationSchema(pa.DataFrameModel):
    """Validate the tabular contract of the mobility GeoPackage.

    Geometry is validated and retained by GeoPandas outside this column
    contract. This schema deliberately differs from Scopus author-affiliation
    rows: it has no author ID and supplies institution-level address metadata.
    """

    affiliation_id: Series[int] = pa.Field(alias=AFFILIATION_ID, nullable=False)
    affiliation_id_parent: Series[Any] | None = pa.Field(alias=AFFILIATION_ID_PARENT, nullable=True)
    affiliation_id_parent_chatgpt: Series[Any] | None = pa.Field(
        alias=AFFILIATION_ID_PARENT_CHATGPT, nullable=True
    )
    affiliation_id_parent_splink_chatgpt: Series[Any] | None = pa.Field(
        alias=AFFILIATION_ID_PARENT_SPLINK_CHATGPT, nullable=True
    )
    parent: Series[Any] | None = pa.Field(alias=AFFILIATION_PARENT_SOURCE, nullable=True)
    umbrella_id: Series[Any] | None = pa.Field(alias=AFFILIATION_UMBRELLA_ID, nullable=True)
    affiliation_name: Series[Any] | None = pa.Field(alias=AFFILIATION_NAME, nullable=True)
    preferred_name: Series[Any] | None = pa.Field(alias=AFFILIATION_PREFERRED_NAME, nullable=True)
    type: Series[Any] | None = pa.Field(alias=AFFILIATION_TYPE, nullable=True)
    address_part: Series[Any] | None = pa.Field(alias=AFFILIATION_ADDRESS, nullable=True)
    city: Series[Any] | None = pa.Field(alias=CITY, nullable=True)
    country: Series[Any] | None = pa.Field(alias=COUNTRY, nullable=True)

    class Config:
        """Preserve additional institution and geometry metadata."""

        strict = False
        coerce = False


class MobilityAuthorAffiliationsOutputSchema(pa.DataFrameModel):
    """Validate per-author mobility affiliation-history output rows."""

    author_ids: Series[int] = pa.Field(alias=AUTHOR_IDS, nullable=False)
    affiliation_id: Series[int] = pa.Field(alias=AFFILIATION_ID, nullable=False)
    affiliation_type: Series[Any] | None = pa.Field(alias=AUTHOR_AFFILIATION_TYPE, nullable=True)
    affiliation_id_parent: Series[Any] | None = pa.Field(alias=AFFILIATION_ID_PARENT, nullable=True)

    class Config:
        """Retain all additional history fields without coercion."""

        strict = False
        coerce = False


class MobilityAuthorInbreedingOutputSchema(pa.DataFrameModel):
    """Validate author-level inbreeding and mobility summary rows."""

    author_ids: Series[int] = pa.Field(alias=AUTHOR_IDS, nullable=False)
    selected_history: Series[Any] | None = pa.Field(alias=SELECTED_HISTORY, nullable=True)
    is_inbreeding_proxy: Series[Any] | None = pa.Field(alias=IS_INBREEDING_PROXY, nullable=True)
    median_coauthors_per_publication: Series[Any] | None = pa.Field(
        alias=MEDIAN_COAUTHORS_PER_PUBLICATION,
        nullable=True,
    )
    n_away_years_abroad_period: Series[int] = pa.Field(
        alias=N_AWAY_YEARS_ABROAD_PERIOD,
        ge=0,
        nullable=False,
    )
    n_away_years_domestic_period: Series[int] = pa.Field(
        alias=N_AWAY_YEARS_DOMESTIC_PERIOD,
        ge=0,
        nullable=False,
    )
    n_author_away_years_abroad: Series[int] = pa.Field(
        alias=N_AUTHOR_AWAY_YEARS_ABROAD,
        ge=0,
        nullable=False,
    )
    n_author_away_years_abroad_period: Series[int] = pa.Field(
        alias=N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
        ge=0,
        nullable=False,
    )
    n_author_away_years_domestic: Series[int] = pa.Field(
        alias=N_AUTHOR_AWAY_YEARS_DOMESTIC,
        ge=0,
        nullable=False,
    )
    n_author_away_years_domestic_period: Series[int] = pa.Field(
        alias=N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
        ge=0,
        nullable=False,
    )

    @pa.check(IS_INBREEDING_PROXY)
    @classmethod
    def proxy_values_are_boolean(cls, values: pd.Series) -> pd.Series:
        """Allow only boolean inbreeding decisions or missing classifications.

        :param values: Author-level classification values.
        :return: Row-wise validity mask.
        """
        return values.map(lambda value: pd.isna(value) or isinstance(value, (bool, np.bool_)))

    class Config:
        """Retain scientific diagnostics without coercion."""

        strict = False
        coerce = False


class MobilityAuthorArticlesOutputSchema(pa.DataFrameModel):
    """Validate profile-article rows with grouped and selected author identifiers."""

    eid: Series[Any] = pa.Field(alias=EID, nullable=False)
    author_ids: Series[int] = pa.Field(alias=AUTHOR_IDS, nullable=False)
    author_afids: Series[str] = pa.Field(alias=ARTICLE_AFFILIATION_ID, nullable=False)
    unmapped_id: Series[str] = pa.Field(alias=UNMAPPED_AFFILIATION_ID, nullable=False)
    mobility_author_profile_id: Series[int] = pa.Field(
        alias=MOBILITY_AUTHOR_PROFILE_ID, nullable=False
    )
    selected_author_ids: Series[Any] = pa.Field(alias=SELECTED_AUTHOR_IDS, nullable=True)
    subtype: Series[Any] = pa.Field(alias=ARTICLE_SUBTYPE, nullable=True)

    @pa.dataframe_check
    @classmethod
    def profile_article_pairs_are_unique(cls, frame: pd.DataFrame) -> bool:
        """Require one article row per mobility profile/EID pair.

        :param frame: Mobility author-article artifact.
        :return: Whether all profile/EID pairs are unique.
        """
        return not frame.duplicated([AUTHOR_IDS, EID]).any()

    class Config:
        """Retain article metadata without coercion."""

        strict = False
        coerce = False
