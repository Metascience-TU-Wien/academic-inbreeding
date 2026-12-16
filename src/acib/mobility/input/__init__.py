# Copyright © 2026 TU Wien

"""Public entry points for loading and preparing Mobility inputs."""

from acib.common.asjc import parse_subject_area_code

from ._parsing import (
    coerce_int_column,
    ensure_column,
    normalize_identifier,
    parse_literal,
    parse_mapping,
    parse_sequence,
    parse_single_identifier,
)
from .affiliations import (
    apply_parent_affiliation_id_and_idx,
    clean_affiliations,
    explode_affiliations,
    explode_articles_to_author_affiliations,
    get_affiliation_id_map,
    get_articles_per_author,
    parallelize_dataframe,
)
from .assembly import process_input_data
from .loading import (
    MobilityInputs,
    load_mobility_inputs,
)
from .profiles import (
    add_mobility_author_profile_ids,
    apply_disambiguated_author_ids,
    apply_historical_author_ids,
    author_profile_set_key,
    empty_cluster_frame,
    empty_history_frame,
    enrich_authors_with_researcher_metadata,
    keep_resolved_authors,
    mobility_profile_id,
    resolved_author_id_column,
    resolved_author_ids,
    selected_author_cluster_long,
    selected_author_profile_tuple,
    selected_history_long,
    with_resolved_scopus_history,
)
from .publications import (
    attach_publication_author_counts,
    attach_publication_general_asjc_subject_areas,
    count_publication_authors,
    extract_publication_general_asjc_subject_areas,
    general_asjc_subject_area_dict,
    parse_subject_area_code_tokens,
    subject_area_codes,
    subject_area_codes_from_entry,
)

__all__ = [
    "MobilityInputs",
    "add_mobility_author_profile_ids",
    "apply_disambiguated_author_ids",
    "apply_historical_author_ids",
    "apply_parent_affiliation_id_and_idx",
    "attach_publication_author_counts",
    "attach_publication_general_asjc_subject_areas",
    "author_profile_set_key",
    "clean_affiliations",
    "coerce_int_column",
    "count_publication_authors",
    "empty_cluster_frame",
    "empty_history_frame",
    "enrich_authors_with_researcher_metadata",
    "ensure_column",
    "explode_affiliations",
    "explode_articles_to_author_affiliations",
    "extract_publication_general_asjc_subject_areas",
    "general_asjc_subject_area_dict",
    "get_affiliation_id_map",
    "get_articles_per_author",
    "keep_resolved_authors",
    "load_mobility_inputs",
    "mobility_profile_id",
    "normalize_identifier",
    "parallelize_dataframe",
    "parse_literal",
    "parse_mapping",
    "parse_sequence",
    "parse_single_identifier",
    "parse_subject_area_code",
    "parse_subject_area_code_tokens",
    "process_input_data",
    "resolved_author_id_column",
    "resolved_author_ids",
    "selected_author_cluster_long",
    "selected_author_profile_tuple",
    "selected_history_long",
    "subject_area_codes",
    "subject_area_codes_from_entry",
    "with_resolved_scopus_history",
]
