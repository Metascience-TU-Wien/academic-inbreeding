# Copyright © 2026 TU Wien

"""Build location evidence from original Scopus author-affiliation links."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import pandas as pd

from acib.common.geography import CityCountry, normalize_city_country
from acib.constants import (
    AFFILIATION_ID,
    AFFILIATION_PARENT_COLUMNS,
    ARTICLE_AFFILIATION_ID,
    AUTHOR_ID,
    EID,
)
from acib.name_disambiguation.constants import AUTHOR_IDS
from acib.name_disambiguation.scoring.common import normalize_identifier
from acib.schemas.affiliations import parse_nullable_affiliation_ids

_CITY = "city"
_COUNTRY = "country"
_NORMALIZED_ADDRESS = "_normalized_address"
_LOCATION_COLUMNS = (AFFILIATION_ID, _CITY, _COUNTRY)

type PublicationAddressRows = dict[str, list[tuple[str, str]]]


def read_affiliation_layer(path: Path) -> pd.DataFrame:
    """Load one unambiguous affiliation layer without reading its geometries.

    :param path: Configured affiliation GeoPackage.
    :return: Validated IDs, location fields, and available original parent fields.
    :raises ValueError: If the location layer is missing, ambiguous, or malformed.
    """
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            tables = db.execute(
                "SELECT table_name FROM gpkg_contents WHERE data_type IN ('features', 'attributes')"
            )
            layers = []
            for (name,) in tables:
                fields = {
                    row[0] for row in db.execute("SELECT name FROM pragma_table_info(?)", (name,))
                }
                if set(_LOCATION_COLUMNS).issubset(fields):
                    layers.append((name, fields))
            if len(layers) != 1:
                raise ValueError("Expected one layer with affiliation_id, city, and country")
            name, fields = layers[0]
            layer = name.replace('"', '""')
            parents = "".join(
                f', CAST("{column}" AS TEXT) AS "{column}"'
                for column in AFFILIATION_PARENT_COLUMNS
                if column in fields
            )
            locations = pd.read_sql_query(
                f'SELECT CAST("{AFFILIATION_ID}" AS TEXT) AS "{AFFILIATION_ID}", '
                f'"{_CITY}", "{_COUNTRY}"{parents} FROM "{layer}"',
                db,
            )
        locations[AFFILIATION_ID] = parse_nullable_affiliation_ids(locations[AFFILIATION_ID])
        ids = locations[AFFILIATION_ID]
        if ids.isna().any() or ids.le(0).any() or ids.duplicated().any():
            raise ValueError("Expected unique, positive affiliation IDs")
        for column in (_CITY, _COUNTRY):
            if pd.api.types.infer_dtype(locations[column], skipna=True) not in {"string", "empty"}:
                raise ValueError(f"Expected text or missing values in {column}")
    except (sqlite3.Error, pd.errors.DatabaseError, ValueError) as exc:
        raise ValueError(f"Invalid author-affiliation GeoPackage {path}: {exc}") from exc
    return locations


def build_address_indices(
    affiliation_path: Path,
    candidate_links: pd.DataFrame,
    *,
    affiliation_layer: pd.DataFrame | None = None,
) -> tuple[dict[str, frozenset[CityCountry]], dict[str, CityCountry]]:
    """Load normalized locations and join them to original direct author links.

    :param affiliation_path: External affiliation GeoPackage.
    :param candidate_links: Validated original direct affiliation links for matched authors.
    :param affiliation_layer: Already validated layer to reuse when available.
    :return: Direct address pairs keyed by Scopus ID and location pairs keyed by affiliation ID.
    :raises ValueError: If the configuration points to invalid input data.
    """
    layer = (
        read_affiliation_layer(affiliation_path) if affiliation_layer is None else affiliation_layer
    )
    locations = layer.dropna(subset=[_CITY, _COUNTRY])
    raw_columns = [_CITY, _COUNTRY]
    # Keep lookups for one country together so its city-alias index stays cached.
    addresses = locations[raw_columns].drop_duplicates().sort_values(_COUNTRY, kind="stable")
    addresses[_NORMALIZED_ADDRESS] = [
        normalize_city_country(city, country)
        for city, country in addresses.itertuples(index=False, name=None)
    ]
    normalized = locations.merge(addresses, on=raw_columns, validate="many_to_one").dropna(
        subset=[_NORMALIZED_ADDRESS]
    )[[AFFILIATION_ID, _NORMALIZED_ADDRESS]]
    links = candidate_links[[AUTHOR_ID, AFFILIATION_ID]]
    linked = (
        links.dropna()
        .drop_duplicates()
        .merge(normalized, on=AFFILIATION_ID, validate="many_to_one")
    )
    return (
        {
            str(author_id): frozenset(pairs)
            for author_id, pairs in linked.groupby(AUTHOR_ID, sort=False)[_NORMALIZED_ADDRESS]
        },
        {str(affiliation_id): pair for affiliation_id, pair in normalized.itertuples(index=False)},
    )


def index_publication_address_rows(frame: pd.DataFrame) -> PublicationAddressRows:
    """Index intact positional fields without combining different source rows.

    :param frame: Publication rows already filtered to the candidate corpus.
    :return: Distinct source field pairs keyed by EID.
    """
    columns = [EID, AUTHOR_IDS, ARTICLE_AFFILIATION_ID]
    if not set(columns).issubset(frame.columns):
        return {}
    index: PublicationAddressRows = defaultdict(list)
    for eid, authors, affiliations in (
        frame[columns].dropna().drop_duplicates().itertuples(index=False, name=None)
    ):
        if (
            (key := normalize_identifier(eid))
            and isinstance(authors, str)
            and isinstance(affiliations, str)
            and authors.count(";") == affiliations.count(";")
        ):
            index[key].append((authors, affiliations))
    return dict(index)


def coauthor_address_pairs(
    focal_id: str,
    other_id: str,
    article_ids: set[str],
    rows_by_eid: PublicationAddressRows,
    affiliation_addresses: dict[str, CityCountry],
    *,
    author_aliases: dict[str, str] | None = None,
) -> set[CityCountry]:
    """Collect addresses from positions owned by neither profile under comparison.

    :param focal_id: Profile whose publications supply evidence.
    :param other_id: Other profile under comparison, also excluded.
    :param article_ids: Article IDs indexed for the focal profile.
    :param rows_by_eid: Positional sources keyed by EID.
    :param affiliation_addresses: Normalized pairs keyed by direct affiliation ID.
    :param author_aliases: Canonical owners of historical IDs at source positions.
    :return: Complete address pairs attributable to identifiable coauthors.
    """
    aliases = author_aliases or {}
    pairs: set[CityCountry] = set()
    excluded = {focal_id, other_id}
    for eid in article_ids:
        for authors, affiliations in rows_by_eid.get(eid, ()):
            owners = [owner.strip() for owner in authors.split(";")]
            if aliases:
                owners = [aliases.get(owner, owner) for owner in owners]
            if focal_id not in owners:
                continue
            for owner, slot in zip(owners, affiliations.split(";"), strict=True):
                if owner in excluded or not owner.isascii() or not owner.isdecimal():
                    continue
                for affiliation in slot.split("-"):
                    if pair := affiliation_addresses.get(affiliation.strip()):
                        pairs.add(pair)
    return pairs
