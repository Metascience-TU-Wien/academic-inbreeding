# Copyright © 2026 TU Wien

"""Calculate fractional publication field shares and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from acib.constants import (
    DOMAIN_SHARE_COLUMNS,
    FIELD_SHARE_COLUMNS,
)
from acib.mobility.input import general_asjc_subject_area_dict

from .taxonomy import (
    ASJC_CODE_DOMAIN,
    ASJC_FIELD_NAMES,
    major_asjc_code,
)


@dataclass(frozen=True, slots=True)
class FieldShareResult:
    """Hold field-share output tables.

    :param shares: Professor-level field and domain shares.
    :param publication_contributions: Fractional publication-field records.
    :param diagnostics: Summary metrics for the calculated shares.
    """

    shares: pd.DataFrame
    publication_contributions: pd.DataFrame
    diagnostics: pd.DataFrame


def professor_field_shares(
    professor_articles: pd.DataFrame,
    *,
    group_column: str = "sc_id",
    publication_column: str = "eid",
    field_column: str = "article_general_asjc_subject_areas",
) -> FieldShareResult:
    """Calculate professor-level publication field shares and diagnostics.

    :param professor_articles: Article records with professor, publication, and field data.
    :param group_column: Column identifying a professor or other analysis group.
    :param publication_column: Column identifying a publication.
    :param field_column: Column containing publication ASJC subject areas.
    :return: Shares, publication contributions, and diagnostic metrics.
    """
    contributions = fractional_publication_field_contributions(
        professor_articles,
        group_column=group_column,
        publication_column=publication_column,
        field_column=field_column,
    )
    shares = aggregate_field_shares(contributions, group_column=group_column)
    diagnostics = field_share_diagnostics(
        shares=shares,
        contributions=contributions,
        group_column=group_column,
        publication_column=publication_column,
    )
    return FieldShareResult(
        shares=shares,
        publication_contributions=contributions,
        diagnostics=diagnostics,
    )


def fractional_publication_field_contributions(
    professor_articles: pd.DataFrame,
    *,
    group_column: str,
    publication_column: str,
    field_column: str,
) -> pd.DataFrame:
    """Assign fractional major-field weights to each unique publication.

    :param professor_articles: Article records to classify.
    :param group_column: Column identifying the analysis group.
    :param publication_column: Column identifying a publication.
    :param field_column: Column containing ASJC subject areas.
    :return: One row per publication and recognized major field.
    :raises KeyError: If a group or publication identifier is absent.
    """
    required = {group_column, publication_column}
    missing = required - set(professor_articles.columns)
    if missing:
        raise KeyError(f"Field-share input is missing required columns: {sorted(missing)}")

    columns = [group_column, publication_column]
    if field_column in professor_articles.columns:
        columns.append(field_column)
    publications = professor_articles[columns].drop_duplicates([group_column, publication_column])
    rows: list[dict[str, Any]] = []
    for row in publications.to_dict(orient="records"):
        raw_fields = row.get(field_column)
        field_codes = publication_major_codes(raw_fields)
        classified_codes = tuple(code for code in field_codes if code in ASJC_FIELD_NAMES)
        if not classified_codes:
            rows.append(
                {
                    group_column: row[group_column],
                    publication_column: row[publication_column],
                    "field_code": None,
                    "field": None,
                    "field_share_column": None,
                    "domain": None,
                    "domain_share_column": None,
                    "field_weight": 0.0,
                    "n_publication_fields": 0,
                    "is_unclassified": True,
                }
            )
            continue
        weight = 1.0 / len(classified_codes)
        for field_code in classified_codes:
            field = ASJC_FIELD_NAMES[field_code]
            domain = ASJC_CODE_DOMAIN.get(field_code) if field_code is not None else None
            rows.append(
                {
                    group_column: row[group_column],
                    publication_column: row[publication_column],
                    "field_code": field_code,
                    "field": field,
                    "field_share_column": f"{field}_share",
                    "domain": domain,
                    "domain_share_column": f"{domain}_share" if domain else None,
                    "field_weight": weight,
                    "n_publication_fields": len(classified_codes),
                    "is_unclassified": not publication_has_classified_field(raw_fields),
                }
            )
    return pd.DataFrame(rows)


def publication_field_names(value: Any) -> tuple[str, ...]:
    """Return sorted unique recognized major-field names for a publication.

    :param value: Parsed or serialized ASJC subject areas.
    :return: Recognized field abbreviations in sorted order.
    """
    fields = []
    for code in publication_major_codes(value):
        if code in ASJC_FIELD_NAMES:
            fields.append(ASJC_FIELD_NAMES[code])
    return tuple(sorted(set(fields)))


def publication_has_classified_field(value: Any) -> bool:
    """Return whether a publication contains a recognized major field.

    :param value: Parsed or serialized ASJC subject areas.
    :return: Whether at least one recognized major field is present.
    """
    return any(code in ASJC_FIELD_NAMES for code in publication_major_codes(value))


def publication_major_codes(value: Any) -> tuple[int, ...]:
    """Return sorted major ASJC codes parsed from publication subject areas.

    :param value: Parsed or serialized ASJC subject areas.
    :return: Unique major codes in ascending order.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return ()
    if isinstance(value, float) and np.isnan(value):
        return ()

    if isinstance(value, dict):
        codes = value.keys()
    else:
        codes = general_asjc_subject_area_dict(value).keys()
    return tuple(sorted({code for raw_code in codes if (code := major_asjc_code(raw_code))}))


def aggregate_field_shares(contributions: pd.DataFrame, *, group_column: str) -> pd.DataFrame:
    """Aggregate publication contributions into group-level field shares.

    :param contributions: Fractional publication-field contributions.
    :param group_column: Column identifying an analysis group.
    :return: Field/domain share table with effective field counts.
    """
    if contributions.empty:
        return pd.DataFrame(
            columns=[
                group_column,
                *FIELD_SHARE_COLUMNS,
                *DOMAIN_SHARE_COLUMNS,
                "effective_n_fields",
            ]
        )
    group_index = pd.Index(contributions[group_column].drop_duplicates())
    field_rows = contributions.dropna(subset=["field_share_column"])
    if field_rows.empty:
        counts = pd.DataFrame(index=group_index)
    else:
        field_group = [group_column, "field_share_column"]
        counts = (
            field_rows.groupby(field_group, dropna=False)["field_weight"]
            .sum()
            .unstack(fill_value=0.0)
        )
        counts = counts.reindex(group_index, fill_value=0.0)
    for column in FIELD_SHARE_COLUMNS:
        if column not in counts.columns:
            counts[column] = 0.0
    counts = counts.loc[:, list(FIELD_SHARE_COLUMNS)]
    totals = counts.sum(axis=1).replace(0, np.nan)
    domain_counts = aggregate_domain_counts(contributions, group_column=group_column)
    shares = counts.div(totals, axis=0).fillna(0.0)
    domain_shares = domain_counts.div(totals, axis=0).fillna(0.0)
    shares = shares.join(domain_shares)
    shares["effective_n_fields"] = 1.0 / shares.loc[:, list(FIELD_SHARE_COLUMNS)].pow(2).sum(
        axis=1
    ).replace(0, np.nan)
    return shares.reset_index()


def aggregate_domain_counts(contributions: pd.DataFrame, *, group_column: str) -> pd.DataFrame:
    """Aggregate fractional field contributions by group and domain.

    :param contributions: Fractional publication-field contributions.
    :param group_column: Column identifying an analysis group.
    :return: Group-indexed domain contribution table.
    """
    group_index = pd.Index(contributions[group_column].drop_duplicates())
    domain_rows = contributions.dropna(subset=["domain_share_column"])
    if domain_rows.empty:
        result = pd.DataFrame(index=group_index)
    else:
        result = (
            domain_rows.groupby([group_column, "domain_share_column"], dropna=False)["field_weight"]
            .sum()
            .unstack(fill_value=0.0)
        )
        result = result.reindex(group_index, fill_value=0.0)
    for column in DOMAIN_SHARE_COLUMNS:
        if column not in result.columns:
            result[column] = 0.0
    return result.loc[:, list(DOMAIN_SHARE_COLUMNS)]


def field_share_diagnostics(
    *,
    shares: pd.DataFrame,
    contributions: pd.DataFrame,
    group_column: str,
    publication_column: str,
) -> pd.DataFrame:
    """Build diagnostics for publication weights and group-level share totals.

    :param shares: Aggregated group-level shares.
    :param contributions: Publication-level field contributions.
    :param group_column: Column identifying an analysis group.
    :param publication_column: Column identifying a publication.
    :return: Two-column diagnostic metric table.
    """
    rows = []
    publication_weights = contributions.groupby([group_column, publication_column])[
        "field_weight"
    ].sum()
    share_sums = (
        shares.loc[:, list(FIELD_SHARE_COLUMNS)].sum(axis=1)
        if not shares.empty
        else pd.Series(dtype=float)
    )
    rows.append(metric_row("professors", len(shares)))
    rows.append(metric_row("professors_unique", shares[group_column].nunique(dropna=True)))
    rows.append(metric_row("publications", publication_weights.size))
    rows.append(metric_row("publication_weight_sum_min", publication_weights.min()))
    rows.append(metric_row("publication_weight_sum_max", publication_weights.max()))
    rows.append(
        metric_row("publication_weight_sum_off_one", (~np.isclose(publication_weights, 1.0)).sum())
    )
    rows.append(metric_row("professor_share_sum_min", share_sums.min()))
    rows.append(metric_row("professor_share_sum_max", share_sums.max()))
    rows.append(metric_row("professor_share_sum_off_one", (~np.isclose(share_sums, 1.0)).sum()))
    rows.append(
        metric_row(
            "unclassified_publications",
            unclassified_publication_count(
                contributions,
                group_column=group_column,
                publication_column=publication_column,
            ),
        )
    )
    rows.append(metric_row("unclassified_rule", "No detailed share bucket is created."))
    return pd.DataFrame(rows)


def metric_row(metric: str, value: Any) -> dict[str, Any]:
    """Create a diagnostic metric/value record.

    :param metric: Diagnostic metric name.
    :param value: Metric value.
    :return: Metric record.
    """
    return {"metric": metric, "value": value}


def unclassified_publication_count(
    contributions: pd.DataFrame,
    *,
    group_column: str,
    publication_column: str,
) -> int:
    """Count unique group-publication records without a classified field.

    :param contributions: Publication-level field contributions.
    :param group_column: Column identifying an analysis group.
    :param publication_column: Column identifying a publication.
    :return: Number of unclassified publications.
    """
    if contributions.empty:
        return 0
    publications = contributions.drop_duplicates([group_column, publication_column])
    return int(publications["is_unclassified"].sum())
