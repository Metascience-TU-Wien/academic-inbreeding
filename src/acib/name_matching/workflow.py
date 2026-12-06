# Copyright © 2026 TU Wien

"""CSV input, matching, and output workflow for the name-matching stage."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import structlog

from acib.common.subjects import (
    ASJC_PARENT_LABELS,
    map_staff_to_asjc_codes,
    parent_code,
)
from acib.constants import (
    AFFILIATION_ID,
    AFFILIATION_ID_CURRENT,
    AFFILIATION_ID_PARENT,
    AFFILIATION_ID_PARENT_CHATGPT,
    AFFILIATION_ID_PARENT_SPLINK_CHATGPT,
    AFFILIATION_IDS_CURRENT,
    AFFILIATION_IDS_CURRENT_PARENT,
    AFFILIATION_NAME,
    AUTHOR_ID,
    EID,
    GIVEN_NAME,
    GIVEN_NAME_PREFERRED,
    RESEARCHER_ID,
    SURNAME,
    SURNAME_PREFERRED,
    UNIVERSITY_NAME,
)
from acib.name_matching.config import NameMatchingConfig
from acib.name_matching.constants import (
    CURRENT_AFFILIATION,
    IS_ALTERNATIVE,
    MATCH_PRIORITY,
    MATCHING_OUTPUT_COLUMNS,
    NAME,
    ORGANIZATION_NAME,
    PARENT_AFFILIATION_COLUMNS,
    PERSON_FULLNAME,
    RESEARCHER_GIVEN_NAME,
    RESEARCHER_NAME,
    RESEARCHER_SURNAME,
    SCOPUS_ID_MAPPING,
)
from acib.name_matching.input import (
    load_name_matching_inputs,
    prepare_name_matching_inputs,
)
from acib.name_matching.matching import ResearcherMatchResult, match_researchers
from acib.name_matching.output import (
    save_name_matching_results,
    validate_name_matching_output_path,
)
from acib.name_matching.results import NameMatchingInputs, NameMatchingResult
from acib.schemas import (
    MatchingOutputSchema,
)

_logger = structlog.getLogger(__name__)

_SOURCE_OUTPUT_COLUMN_ORDER = (
    "sc_id",
    "person_title",
    "person_fullname",
    "person_role",
    "person_link",
    "person_functions",
    "institute_link",
    "organization",
    "university_name",
    "person_grade",
    "person_email",
    "person_phone",
    "person_location_link",
    "orcid",
    "scopus",
    "researchgate",
    "organization_names",
    "organization_names_relevant",
    "organization_names_json",
    "organization_names_relevant_json",
    "cv_link",
    "is_alternative",
    "person_surname",
    "person_name",
    "initials",
    "author_id",
    "priority",
    "researcher_name",
    "eid",
    "name",
    "indexed_name",
    "given_name",
    "surname",
    "publication_range",
    "name_variants",
    "subject_areas",
    "historical_identifier",
    "affiliation_id",
    "affiliation_id_parent",
    "affiliation_name",
    "affiliation_id_parent_chatgpt",
    "affiliation_id_parent_splink_chatgpt",
    "affiliation_ids_current",
    AFFILIATION_IDS_CURRENT_PARENT,
    "author_name",
)

INFERRED_ASJC_CODES_COLUMN = "inferred_asjc_codes"
INFERRED_ASJC_LABELS_COLUMN = "inferred_asjc_labels"
ORGANIZATION_ASJC_SOURCE_COLUMNS = (ORGANIZATION_NAME, "institute_name", "faculty", "faculty_name")
_INFERRED_ASJC_PREFIX = "inferred_asjc_"
_INFERRED_ASJC_FLAG = "has_inferred_asjc"
_PERSON_ROLE_COLUMN = "person_role"


def normalize_existing_scopus_author_id(value: object) -> object:
    """Normalize a pre-existing Scopus identifier as the source runner did."""
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return pd.NA
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def split_researchers_with_existing_scopus_ids(
    researchers: pd.DataFrame,
    column: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate rows with known Scopus IDs from names to be matched.

    :param researchers: Input researcher rows.
    :param column: Optional column containing existing author IDs.
    :return: Rows to match and pre-resolved rows, respectively.
    :raises KeyError: If a configured ID column does not exist.
    """
    if column is None:
        return researchers, researchers.iloc[0:0].copy()
    if column not in researchers:
        raise KeyError(f"Configured existing Scopus author ID column is missing: {column!r}")
    normalized = researchers[column].map(normalize_existing_scopus_author_id)
    has_id = normalized.notna()
    to_match = researchers.loc[~has_id].copy()
    resolved = researchers.loc[has_id].copy()
    resolved[AUTHOR_ID] = normalized.loc[has_id].to_numpy()
    if column != AUTHOR_ID:
        resolved = resolved.drop(columns=[column])
    resolved[MATCH_PRIORITY] = 0
    return to_match, resolved


def prepare_scopus_author_affiliations(authors: pd.DataFrame) -> pd.DataFrame:
    """Resolve preferred parents and collect current affiliations with and without fallback.

    :param authors: Scopus profiles with one row per affiliation.
    :return: Prepared rows with the existing mapped IDs and explicit-current-parent lists.
    :raises KeyError: If the direct affiliation column is missing.
    """
    result = authors.copy()
    if AFFILIATION_ID not in result:
        raise KeyError("Author input must contain an 'affiliation_id' column")
    if AFFILIATION_ID_PARENT not in result:
        result[AFFILIATION_ID_PARENT] = pd.NA
    for column in PARENT_AFFILIATION_COLUMNS:
        if column not in result:
            result[column] = pd.NA
    populated_parent_columns = [
        column for column in PARENT_AFFILIATION_COLUMNS if result[column].notna().any()
    ]
    parent_columns = populated_parent_columns or [PARENT_AFFILIATION_COLUMNS[0]]
    parent_ids = result[parent_columns[0]]
    for column in parent_columns[1:]:
        parent_ids = parent_ids.combine_first(result[column])
    result[AFFILIATION_ID_PARENT] = parent_ids
    result[AFFILIATION_ID] = np.where(parent_ids.notna(), parent_ids, result[AFFILIATION_ID])
    result[AFFILIATION_ID] = result[AFFILIATION_ID].astype("int64")
    if CURRENT_AFFILIATION in result:
        current_flags = (
            result[CURRENT_AFFILIATION].fillna(False).astype(str).str.strip().str.lower()
        )
        current_mask = current_flags.isin({"true", "1", "yes", "y"})
    else:
        current_mask = pd.Series(False, index=result.index)
    if AUTHOR_ID in result:
        current = result.loc[current_mask]
        result[AFFILIATION_IDS_CURRENT] = _current_affiliation_lists(
            result[AUTHOR_ID], current, AFFILIATION_ID
        )
        result[AFFILIATION_IDS_CURRENT_PARENT] = _current_affiliation_lists(
            result[AUTHOR_ID], current, AFFILIATION_ID_PARENT
        )
        result[AFFILIATION_ID_CURRENT] = result[AFFILIATION_IDS_CURRENT].map(
            lambda values: values[0] if values else -9999
        )
    return result


def _current_affiliation_lists(
    author_ids: pd.Series, current: pd.DataFrame, column: str
) -> pd.Series:
    """Collect sorted, unique nonmissing IDs from current rows for each profile.

    :param author_ids: Author IDs for the rows receiving the lists.
    :param current: Affiliation rows marked current.
    :param column: Resolved affiliation or explicit-parent column.
    :return: One list per author row, empty when no ID is available.
    """
    affiliations = current.loc[:, [AUTHOR_ID, column]].dropna(subset=[column]).drop_duplicates()
    affiliations[column] = affiliations[column].astype("int64")
    affiliations = affiliations.sort_values([AUTHOR_ID, column], kind="mergesort")
    grouped = affiliations.groupby(AUTHOR_ID)[column].agg(list)
    return author_ids.map(grouped).map(lambda value: value if isinstance(value, list) else [])


def sort_resolved_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Sort output stably using the source runner's available output columns."""
    columns = [
        column
        for column in (
            RESEARCHER_ID,
            MATCH_PRIORITY,
            AUTHOR_ID,
            EID,
            AFFILIATION_ID,
            AFFILIATION_ID_PARENT,
            AFFILIATION_ID_PARENT_CHATGPT,
            AFFILIATION_ID_PARENT_SPLINK_CHATGPT,
            AFFILIATION_NAME,
        )
        if column in matches
    ]
    if not columns:
        return matches.reset_index(drop=True)
    return matches.sort_values(columns, kind="mergesort", na_position="last").reset_index(drop=True)


def _without_inferred_asjc(researchers: pd.DataFrame) -> pd.DataFrame:
    """Drop previously derived ASJC fields without removing source subject data."""
    columns = [
        column
        for column in researchers
        if str(column).startswith(_INFERRED_ASJC_PREFIX) or column == _INFERRED_ASJC_FLAG
    ]
    return researchers.drop(columns=columns)


def add_inferred_asjc_columns(researchers: pd.DataFrame) -> pd.DataFrame:
    """Recompute Staff ASJC from organization and eligible explicit role evidence.

    :param researchers: Researcher metadata rows.
    :return: A copy with newly inferred evidence, or empty evidence without source labels.
    """
    result = _without_inferred_asjc(researchers)
    result[INFERRED_ASJC_CODES_COLUMN] = ""
    result[INFERRED_ASJC_LABELS_COLUMN] = ""
    source_columns = [column for column in ORGANIZATION_ASJC_SOURCE_COLUMNS if column in result]
    if not source_columns and _PERSON_ROLE_COLUMN not in result:
        return result
    for index, row in result.iterrows():
        university = row.get(UNIVERSITY_NAME)
        codes = map_staff_to_asjc_codes(
            [row[column] for column in source_columns],
            person_role=row.get(_PERSON_ROLE_COLUMN),
            university_name=university if isinstance(university, str) else None,
        )
        if not codes:
            continue
        result.at[index, INFERRED_ASJC_CODES_COLUMN] = ",".join(map(str, codes))
        labels = sorted(
            {
                ASJC_PARENT_LABELS[parent_code(code)]
                for code in codes
                if parent_code(code) in ASJC_PARENT_LABELS
            }
        )
        result.at[index, INFERRED_ASJC_LABELS_COLUMN] = ";".join(labels)
    return result


def _preferred_names_by_author(authors: pd.DataFrame, column: str) -> pd.Series:
    """Index an original name field without choosing between conflicting rows.

    :param authors: Validated candidate rows before name preparation.
    :param column: Original structured name field.
    :return: Nonblank preferred names indexed by Scopus author ID.
    """
    if column not in authors:
        return pd.Series(dtype="string")
    names = authors[column].astype("string").str.strip()
    unique_names = (
        authors[[AUTHOR_ID]]
        .assign(**{column: names})
        .loc[names.notna() & names.ne("")]
        .drop_duplicates()
        .drop_duplicates(subset=AUTHOR_ID, keep=False)
    )
    return unique_names.set_index(AUTHOR_ID)[column]


def compute_name_matching(
    inputs: NameMatchingInputs,
    config: NameMatchingConfig,
) -> NameMatchingResult:
    """Compute validated researcher-to-author matches without file output.

    :param inputs: Validated researcher and candidate-author DataFrames.
    :param config: Settings loaded from the ``[name_matching]`` TOML table.
    :return: Validated resolved researcher-to-author records.
    :raises ValueError: If researcher metadata uses a reserved preferred-name column.
    :raises RuntimeError: If researcher metadata restoration changes the row count.
    """
    inputs = prepare_name_matching_inputs(
        inputs.researchers,
        inputs.candidate_authors,
        researcher_output_metadata=inputs.researcher_output_metadata,
    )
    researcher_metadata = inputs.researchers
    researcher_output_metadata = inputs.researcher_output_metadata
    metadata = (
        researcher_metadata if researcher_output_metadata is None else researcher_output_metadata
    )
    for column in (SURNAME_PREFERRED, GIVEN_NAME_PREFERRED):
        if column in metadata:
            raise ValueError(f"Researcher metadata uses the reserved column {column!r}")
    if config.enable_organisation_filter and UNIVERSITY_NAME not in researcher_metadata:
        raise ValueError(
            f"Researcher input requires {UNIVERSITY_NAME!r} when organization filtering is enabled"
        )

    matching_columns = (
        RESEARCHER_ID,
        UNIVERSITY_NAME,
        RESEARCHER_NAME,
        NAME,
        PERSON_FULLNAME,
        RESEARCHER_GIVEN_NAME,
        RESEARCHER_SURNAME,
        config.existing_scopus_author_id_column,
    )
    researchers = researcher_metadata.loc[
        :,
        [
            column
            for column in matching_columns
            if column is not None and column in researcher_metadata
        ],
    ].copy()
    authors = inputs.candidate_authors
    _logger.info(
        "Loaded name matching inputs",
        researcher_rows=len(researcher_metadata),
        candidate_author_rows=len(authors),
    )
    pre_resolved = researchers.iloc[0:0].copy()
    researchers, pre_resolved = split_researchers_with_existing_scopus_ids(
        researchers, config.existing_scopus_author_id_column
    )
    if config.existing_scopus_author_id_column is not None:
        _logger.info(
            "Skipping researchers with existing Scopus author IDs",
            skipped_rows=len(pre_resolved),
            existing_scopus_author_id_column=config.existing_scopus_author_id_column,
        )
    authors = prepare_scopus_author_affiliations(authors)
    org_mapping: dict[str, list[int | str]] = {
        organization: list(ids) for organization, ids in SCOPUS_ID_MAPPING.items()
    }
    pre_resolved = pre_resolved.loc[
        :,
        [column for column in (RESEARCHER_ID, AUTHOR_ID, MATCH_PRIORITY) if column in pre_resolved],
    ].copy()
    matches = researchers.iloc[0:0].copy()
    matching_details: ResearcherMatchResult | None = None
    if not researchers.empty:
        _logger.info(
            "Preparing researcher and candidate author names",
            researcher_rows=len(researchers),
            candidate_author_rows=len(authors),
        )
        matching_details = match_researchers(
            researchers,
            authors,
            org_mapping=org_mapping,
            enable_given_name_aliases=config.enable_given_name_aliases,
            enable_organisation_filter=config.enable_organisation_filter,
            max_workers=config.max_workers,
        )
        matches = matching_details.matched
    resolved = pd.concat([pre_resolved, matches], ignore_index=True, sort=False)
    # Keep researcher input values authoritative. The resolved matching frame
    # contains projected researcher fields used during matching, some of which
    # overlap with the original input metadata; retain only match-owned output
    # fields before joining so pandas suffix precedence cannot replace metadata.
    matching_metadata_columns = {
        RESEARCHER_ID,
        RESEARCHER_NAME,
        *MATCHING_OUTPUT_COLUMNS,
    }
    resolved = resolved.loc[
        :, [column for column in resolved.columns if column in matching_metadata_columns]
    ]
    researcher_output_metadata = _without_inferred_asjc(metadata)
    researcher_output_metadata[RESEARCHER_ID] = researcher_metadata[RESEARCHER_ID].array
    if config.existing_scopus_author_id_column is not None:
        researcher_output_metadata = researcher_output_metadata.drop(
            columns=[config.existing_scopus_author_id_column],
            errors="ignore",
        )
    resolved_row_count = len(resolved)
    output = researcher_output_metadata.merge(
        resolved,
        on=RESEARCHER_ID,
        how="inner",
        sort=False,
        validate="one_to_many",
    )
    if len(output) != resolved_row_count:
        raise RuntimeError(
            "Restoring researcher metadata changed the number of resolved match rows"
        )
    output = sort_resolved_matches(output)
    if IS_ALTERNATIVE in output:
        output[IS_ALTERNATIVE] = output[MATCH_PRIORITY].eq(0).map({True: False, False: pd.NA})
    if "initials" not in output:
        output["initials"] = pd.NA
    output.loc[output[MATCH_PRIORITY].eq(0), "initials"] = False
    for column in MATCHING_OUTPUT_COLUMNS:
        if column not in output:
            if output.empty and column in {RESEARCHER_ID, AUTHOR_ID, MATCH_PRIORITY}:
                output[column] = pd.Series(index=output.index, dtype="int64")
            else:
                output[column] = pd.Series(pd.NA, index=output.index, dtype="object")
    # Coerce passthrough author IDs before looking up the original profile name.
    output = MatchingOutputSchema.validate(output, lazy=True)
    current_parents = authors.drop_duplicates(subset=[AUTHOR_ID]).set_index(AUTHOR_ID)[
        AFFILIATION_IDS_CURRENT_PARENT
    ]
    output[AFFILIATION_IDS_CURRENT_PARENT] = (
        output[AUTHOR_ID]
        .map(current_parents)
        .map(lambda value: value if isinstance(value, list) else [])
    )
    ordered_columns = [column for column in _SOURCE_OUTPUT_COLUMN_ORDER if column in output]
    ordered_columns.extend(column for column in output.columns if column not in ordered_columns)
    output = output.loc[:, ordered_columns].assign(
        **{
            SURNAME_PREFERRED: output[AUTHOR_ID]
            .map(_preferred_names_by_author(inputs.candidate_authors, SURNAME))
            .astype("string"),
            GIVEN_NAME_PREFERRED: output[AUTHOR_ID]
            .map(_preferred_names_by_author(inputs.candidate_authors, GIVEN_NAME))
            .astype("string"),
        }
    )
    output = MatchingOutputSchema.validate(output, lazy=True)
    return NameMatchingResult(
        resolved_researchers=output,
        matching_details=matching_details,
    )


def run_name_matching(config: NameMatchingConfig, *, overwrite: bool = False) -> pd.DataFrame:
    """Run matching from configured CSVs and persist the legacy artifact.

    This compatibility wrapper preserves the existing return type and output behavior.

    :param config: Settings loaded from the ``[name_matching]`` TOML table.
    :param overwrite: Whether an existing resolved-researchers artifact may be replaced.
    :return: The validated rows written to the resolved-matches output.
    :raises FileNotFoundError: If either configured input does not exist.
    :raises FileExistsError: If output exists and overwrite was not requested.
    """
    started_at = time.perf_counter()
    output_path = config.outputs.resolved_researchers
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Name-matching output already exists: {output_path}. "
            "Pass overwrite=True explicitly to replace it."
        )
    config.check_paths_exist()
    validate_name_matching_output_path(config, overwrite=overwrite)
    _logger.info(
        "Loading name matching inputs",
        researcher_file_path=str(config.researcher_file_path),
        candidate_authors_file=str(config.candidate_authors_file),
    )
    inputs = load_name_matching_inputs(config)
    result = compute_name_matching(inputs, config)
    _logger.info(
        "Writing resolved name matches",
        output_rows=len(result.resolved_researchers),
        output_path=str(output_path),
    )
    save_name_matching_results(result, config, overwrite=overwrite)
    _logger.info(
        "Finished name matching run",
        total_runtime_seconds=round(time.perf_counter() - started_at, 3),
    )
    return result.resolved_researchers
