# Copyright © 2026 TU Wien

"""Public interfaces for publication field shares and regression covariates."""

from acib.constants import (
    DOMAIN_SHARE_COLUMNS,
    FIELD_SHARE_COLUMNS,
)
from acib.mobility.input import general_asjc_subject_area_dict
from acib.name_disambiguation.asjc import ASJC_TAXONOMY

from .impact import (
    IMPACT_CLASS_NAME_ALIASES,
    add_impact_class_name,
    best_impact_class_name_segments,
    impact_asjc_major_codes,
    impact_asjc_subject_area,
    impact_class_name_asjc_map,
    impact_class_name_tokens,
    matched_impact_class_name_labels,
    normalize_impact_class_name,
    parse_impact_class_name_labels,
    unmatched_impact_class_name_labels,
)
from .shares import (
    FieldShareResult,
    aggregate_domain_counts,
    aggregate_field_shares,
    field_share_diagnostics,
    fractional_publication_field_contributions,
    metric_row,
    professor_field_shares,
    publication_field_names,
    publication_has_classified_field,
    publication_major_codes,
    unclassified_publication_count,
)
from .taxonomy import (
    ASJC_CODE_DOMAIN,
    ASJC_DOMAIN_CODES,
    ASJC_DOMAIN_NAMES,
    ASJC_FIELD_NAMES,
    ASJC_MAJOR_FIELDS,
    major_asjc_code,
)
from .terms import (
    domain_share_columns,
    field_share_columns,
    included_domain_share_terms,
    included_field_share_terms,
    omitted_reference_domain,
    omitted_reference_field,
)

__all__ = [
    "ASJC_CODE_DOMAIN",
    "ASJC_DOMAIN_CODES",
    "ASJC_DOMAIN_NAMES",
    "ASJC_FIELD_NAMES",
    "ASJC_MAJOR_FIELDS",
    "ASJC_TAXONOMY",
    "DOMAIN_SHARE_COLUMNS",
    "FIELD_SHARE_COLUMNS",
    "IMPACT_CLASS_NAME_ALIASES",
    "FieldShareResult",
    "add_impact_class_name",
    "aggregate_domain_counts",
    "aggregate_field_shares",
    "best_impact_class_name_segments",
    "domain_share_columns",
    "field_share_columns",
    "field_share_diagnostics",
    "fractional_publication_field_contributions",
    "general_asjc_subject_area_dict",
    "impact_asjc_major_codes",
    "impact_asjc_subject_area",
    "impact_class_name_asjc_map",
    "impact_class_name_tokens",
    "included_domain_share_terms",
    "included_field_share_terms",
    "major_asjc_code",
    "matched_impact_class_name_labels",
    "metric_row",
    "normalize_impact_class_name",
    "omitted_reference_domain",
    "omitted_reference_field",
    "parse_impact_class_name_labels",
    "professor_field_shares",
    "publication_field_names",
    "publication_has_classified_field",
    "publication_major_codes",
    "unclassified_publication_count",
    "unmatched_impact_class_name_labels",
]
