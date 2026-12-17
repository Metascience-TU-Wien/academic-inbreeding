# Copyright © 2026 TU Wien

"""Public entry points for building and loading regression inputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from acib.common.tables import read_table as read_configured_table

from .aggregation import (
    add_derived_regression_columns,
    aggregate_regression_input,
    broad_subject_publication_counts,
    coauthor_concentration_by_professor,
    empty_research_field_shares,
    parse_subject_publication_count_entries,
    primary_asjc_field,
    regression_field_share_source_column,
    regression_grouping_column,
    safe_divide,
    slugify_subject_category,
)
from .assembly import (
    RegressionInputBuildResult,
    build_professor_article_input,
    build_regression_input,
    build_regression_inputs,
)
from .linkage import (
    add_author_subject_summary_from_articles,
    author_id_lookup_frame,
    author_identity_columns,
    author_merge_frame,
    filter_regression_article_impacts,
    merge_author_article_regression_data,
    merge_professor_article_data,
    professor_publication_key_columns,
    restore_article_asjc_field_column,
    select_professor_article_output_columns,
    selected_author_ids_lookup_frame,
)
from .publications import (
    author_identifier_values,
    merge_article_impact_indicators,
    normalize_article_impact_columns,
    normalize_author_identifier,
    normalize_fractional_top_columns,
    parse_python_literal,
    prepare_author_articles,
    research_subtype_articles,
)
from .sample import (
    add_subject_publication_count_columns,
    filter_regression_authors,
    prepare_author_summary,
    research_first_years,
    safe_divide_missing_zero_denominator,
)

__all__ = [
    "RegressionInputBuildResult",
    "add_author_subject_summary_from_articles",
    "add_derived_regression_columns",
    "add_subject_publication_count_columns",
    "aggregate_regression_input",
    "author_id_lookup_frame",
    "author_identifier_values",
    "author_identity_columns",
    "author_merge_frame",
    "broad_subject_publication_counts",
    "build_professor_article_input",
    "build_regression_input",
    "build_regression_inputs",
    "coauthor_concentration_by_professor",
    "empty_research_field_shares",
    "filter_regression_article_impacts",
    "filter_regression_authors",
    "merge_article_impact_indicators",
    "merge_author_article_regression_data",
    "merge_professor_article_data",
    "normalize_article_impact_columns",
    "normalize_author_identifier",
    "normalize_fractional_top_columns",
    "parse_python_literal",
    "parse_subject_publication_count_entries",
    "prepare_author_articles",
    "prepare_author_summary",
    "primary_asjc_field",
    "professor_publication_key_columns",
    "read_table",
    "regression_field_share_source_column",
    "regression_grouping_column",
    "research_first_years",
    "research_subtype_articles",
    "restore_article_asjc_field_column",
    "safe_divide",
    "safe_divide_missing_zero_denominator",
    "select_professor_article_output_columns",
    "selected_author_ids_lookup_frame",
    "slugify_subject_category",
]


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet regression table using the existing defaults.

    :param path: Input table path.
    :return: Loaded table.
    """
    return read_configured_table(path)
