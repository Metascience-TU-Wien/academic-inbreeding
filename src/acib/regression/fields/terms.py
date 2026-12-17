# Copyright © 2026 TU Wien

"""Select ordered field and domain covariates and their reference categories."""

from __future__ import annotations

import pandas as pd

from acib.constants import (
    DOMAIN_SHARE_COLUMNS,
    FIELD_SHARE_COLUMNS,
)


def field_share_columns(data: pd.DataFrame) -> list[str]:
    """Return field-share columns present in a data frame, in canonical order.

    :param data: Data frame to inspect.
    :return: Present field-share columns.
    """
    return [column for column in FIELD_SHARE_COLUMNS if column in data.columns]


def domain_share_columns(data: pd.DataFrame) -> list[str]:
    """Return domain-share columns present in a data frame, in canonical order.

    :param data: Data frame to inspect.
    :return: Present domain-share columns.
    """
    return [column for column in DOMAIN_SHARE_COLUMNS if column in data.columns]


def omitted_reference_field(data: pd.DataFrame) -> str:
    """Choose the field with the largest total share as regression reference.

    :param data: Data frame containing field shares.
    :return: Omitted reference column, or an empty string if none are present.
    """
    columns = field_share_columns(data)
    if not columns:
        return ""
    totals = data[columns].sum(axis=0).sort_values(ascending=False)
    return str(totals.index[0])


def omitted_reference_domain(data: pd.DataFrame) -> str:
    """Choose the domain with the largest total share as regression reference.

    :param data: Data frame containing domain shares.
    :return: Omitted reference column, or an empty string if none are present.
    """
    columns = domain_share_columns(data)
    if not columns:
        return ""
    totals = data[columns].sum(axis=0).sort_values(ascending=False)
    return str(totals.index[0])


def included_field_share_terms(
    data: pd.DataFrame, *, reference_field: str | None = None
) -> tuple[str, ...]:
    """Return field-share terms excluding the reference field.

    :param data: Data frame containing field shares.
    :param reference_field: Optional reference column; inferred when omitted.
    :return: Included field-share column names.
    """
    reference = reference_field or omitted_reference_field(data)
    return tuple(column for column in field_share_columns(data) if column != reference)


def included_domain_share_terms(
    data: pd.DataFrame, *, reference_domain: str | None = None
) -> tuple[str, ...]:
    """Return domain-share terms excluding the reference domain.

    :param data: Data frame containing domain shares.
    :param reference_domain: Optional reference column; inferred when omitted.
    :return: Included domain-share column names.
    """
    reference = reference_domain or omitted_reference_domain(data)
    return tuple(column for column in domain_share_columns(data) if column != reference)
