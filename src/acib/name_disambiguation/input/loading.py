# Copyright © 2026 TU Wien

"""Loading and validation for name-disambiguation inputs."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

from acib.common.geography import CityCountry
from acib.common.names import normalize_person_name
from acib.common.tables import read_table
from acib.constants import AFFILIATION_ID, AUTHOR_ID, GIVEN_NAME, SUBJECT_AREAS, SURNAME
from acib.name_disambiguation.affiliations.addresses import (
    build_address_indices,
    read_affiliation_layer,
)
from acib.name_disambiguation.affiliations.current import (
    CurrentAffiliationIndex,
    index_current_affiliations,
)
from acib.name_disambiguation.asjc import asjc_entry
from acib.name_disambiguation.config import NameDisambiguationConfig
from acib.name_disambiguation.constants import (
    ARTICLE_AUTHOR_EVIDENCE_INPUT_COLUMNS,
    ARTICLE_REFERENCE_INPUT_COLUMNS,
    ORCID,
)
from acib.name_disambiguation.input.history import scopus_aliases_from_profiles
from acib.name_disambiguation.models import StructuredProfileName
from acib.name_disambiguation.normalization import strip_parenthesized_given_name_text
from acib.name_disambiguation.parsing import (
    parse_subject_area_triplet_codes,
    parse_subject_areas,
)
from acib.name_disambiguation.results import NameDisambiguationInputs
from acib.name_matching.constants import (
    CURRENT_AFFILIATION,
    MATCHING_OUTPUT_COLUMNS,
    PARENT_AFFILIATION_COLUMNS,
)
from acib.name_matching.workflow import prepare_scopus_author_affiliations
from acib.schemas.affiliations import parse_nullable_affiliation_ids
from acib.schemas.matching import (
    MATCHING_AFFILIATION_ID_DTYPES,
    MatchingOutputSchema,
    validate_matching_csv_rows,
)
from acib.schemas.publications import (
    ArticleAuthorEvidenceSchema,
    ArticleReferenceSchema,
)


def validate_matching_artifact(path: str | Path) -> pd.DataFrame:
    """Load and validate the producer-owned name-matching artifact.

    :param path: Canonical resolved-researchers CSV path.
    :return: Validated researcher-to-author candidate rows.
    :raises FileNotFoundError: If the required artifact is missing.
    :raises ValueError: If the file cannot be read or violates its contract.
    """
    artifact = Path(path)
    if not artifact.is_file():
        raise FileNotFoundError(f"Name-matching upstream artifact is missing: {artifact}")
    try:
        frame = pd.read_csv(artifact, low_memory=False, dtype=MATCHING_AFFILIATION_ID_DTYPES)
        return validate_matching_csv_rows(frame)
    except Exception as exc:
        raise ValueError(f"Invalid name-matching upstream artifact {artifact}: {exc}") from exc


def read_dataframe(path: Path) -> pd.DataFrame:
    """Read one configured CSV or Parquet evidence dataset.

    :param path: External evidence file path.
    :return: Dataset rows without changing source column names.
    :raises ValueError: If the file cannot be read or has an unsupported extension.
    """
    if path.suffix.casefold() not in {".csv", ".parquet"}:
        raise ValueError(f"Unsupported input format for {path}; expected CSV or Parquet")
    try:
        return read_table(path, low_memory=False, case_insensitive_suffix=True)
    except (OSError, ValueError, ImportError) as exc:
        raise ValueError(f"Could not read configured input {path}: {exc}") from exc


def prepare_name_disambiguation_inputs(
    matched_researchers: pd.DataFrame,
    article_authors: pd.DataFrame,
    article_references: pd.DataFrame,
) -> NameDisambiguationInputs:
    """Validate caller-provided DataFrames at the stage input boundary.

    :param matched_researchers: Rows produced by name matching.
    :param article_authors: Publication-author evidence rows.
    :param article_references: Citation edges.
    :return: Validated inputs suitable for in-memory disambiguation.
    """
    return NameDisambiguationInputs(
        matched_researchers=MatchingOutputSchema.validate(matched_researchers, lazy=True),
        article_authors=_validate_article_authors(article_authors),
        article_references=_validate_article_references(article_references),
    )


def load_name_disambiguation_inputs(
    config: NameDisambiguationConfig,
) -> NameDisambiguationInputs:
    """Load configured matcher and external evidence inputs.

    :param config: Resolved canonical input paths.
    :return: Validated in-memory input tables.
    :raises FileNotFoundError: If the matcher artifact or an external dataset is absent.
    :raises ValueError: If an input cannot be read or violates its stage contract.
    """
    config.check_external_inputs_exist()
    matching = validate_matching_artifact(config.matching_output)
    article_authors = read_dataframe(config.article_author_file_path)
    article_references = read_dataframe(config.article_reference_file_path)
    author_addresses: dict[str, frozenset[CityCountry]] = {}
    affiliation_addresses: dict[str, CityCountry] = {}
    structured_profile_names: dict[str, StructuredProfileName] = {}
    candidate_orcids: dict[int, str] = {}
    aliases: dict[str, str] | None = None
    active_profiles: pd.DataFrame | None = None
    picker_profile_asjc: dict[str, frozenset[int]] = {}
    current_affiliations: CurrentAffiliationIndex | None = None
    if config.candidate_authors_file is not None:
        candidates, aliases = _read_matched_candidates(
            config.candidate_authors_file,
            matching,
            encoding=config.candidate_authors_encoding,
            include_affiliations=config.author_affiliations_file_path is not None,
        )
        structured_profile_names = _index_structured_profile_names(candidates)
        candidate_orcids = _index_candidate_orcids(candidates)
        picker_profile_asjc = _index_picker_profile_asjc(candidates)
        affiliation_layer = None
        if config.author_affiliations_file_path is not None:
            affiliation_layer = read_affiliation_layer(config.author_affiliations_file_path)
            author_addresses, affiliation_addresses = build_address_indices(
                config.author_affiliations_file_path,
                candidates,
                affiliation_layer=affiliation_layer,
            )
        current_affiliations = index_current_affiliations(candidates, affiliation_layer)
        if aliases:
            targets = matching[AUTHOR_ID].astype(str).map(aliases).dropna().astype("int64")
            active_profiles = candidates.loc[candidates[AUTHOR_ID].isin(targets)].copy()
            if (
                not active_profiles.empty
                and AFFILIATION_ID in active_profiles
                and active_profiles[AFFILIATION_ID].notna().all()
            ):
                for column in (AFFILIATION_ID, *PARENT_AFFILIATION_COLUMNS):
                    if column in active_profiles:
                        active_profiles[column] = parse_nullable_affiliation_ids(
                            active_profiles[column]
                        )
                active_profiles = prepare_scopus_author_affiliations(active_profiles)
    return NameDisambiguationInputs(
        matched_researchers=matching,
        article_authors=_validate_article_authors(article_authors),
        article_references=_validate_article_references(article_references),
        author_addresses=author_addresses,
        affiliation_addresses=affiliation_addresses,
        structured_profile_names=structured_profile_names,
        candidate_orcids=candidate_orcids,
        author_aliases=aliases,
        active_profiles=active_profiles,
        picker_profile_asjc=picker_profile_asjc,
        current_affiliations=current_affiliations,
    )


def _index_picker_profile_asjc(profiles: pd.DataFrame) -> dict[str, frozenset[int]]:
    """Keep only profiles with a single distinct nonempty set of recognized codes.

    :param profiles: Candidate export rows, including repeated active IDs.
    :return: Recognized codes in either input format, indexed by the exact source ID.
    """
    if SUBJECT_AREAS not in profiles:
        return {}
    by_id: dict[str, set[frozenset[int]]] = defaultdict(set)
    for author_id, raw in profiles[[AUTHOR_ID, SUBJECT_AREAS]].itertuples(index=False, name=None):
        codes = {area.code for area in parse_subject_areas(raw) if area.code is not None}
        codes.update(parse_subject_area_triplet_codes(raw))
        recognized = frozenset(code for code in codes if asjc_entry(code) is not None)
        if recognized:
            by_id[str(author_id)].add(recognized)
    return {author_id: next(iter(codes)) for author_id, codes in by_id.items() if len(codes) == 1}


def _read_matched_candidates(
    path: Path,
    matching: pd.DataFrame,
    *,
    encoding: str,
    include_affiliations: bool,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read profile evidence and resolve redirects from the canonical candidate CSV.

    :param path: Canonical candidate CSV path.
    :param matching: Validated upstream rows identifying the candidate profiles.
    :param encoding: CSV encoding shared with name matching.
    :param include_affiliations: Require and validate direct affiliations for the address rules.
    :return: Original rows for matched profiles and their active targets, and resolved aliases.
    :raises ValueError: If the CSV or its required identifier columns are invalid.
    """
    required = {AUTHOR_ID, AFFILIATION_ID} if include_affiliations else {AUTHOR_ID}
    columns = required | {
        *MATCHING_OUTPUT_COLUMNS,
        *PARENT_AFFILIATION_COLUMNS,
        CURRENT_AFFILIATION,
        ORCID,
    }
    try:
        rows = pd.read_csv(
            path, usecols=lambda column: column in columns, dtype="string", encoding=encoding
        )
        if missing := required.difference(rows.columns):
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        rows[AUTHOR_ID] = parse_nullable_affiliation_ids(rows[AUTHOR_ID])
        aliases = scopus_aliases_from_profiles(rows)
        targets = matching[AUTHOR_ID].astype(str).map(aliases).dropna().astype("int64")
        relevant = set(matching[AUTHOR_ID]) | set(targets)
        matched = rows.loc[rows[AUTHOR_ID].isin(relevant)].copy()
        if include_affiliations:
            matched[AFFILIATION_ID] = parse_nullable_affiliation_ids(matched[AFFILIATION_ID])
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid original candidate CSV {path}: {exc}") from exc
    return matched, aliases


def _index_candidate_orcids(rows: pd.DataFrame) -> dict[int, str]:
    """Keep one canonical-format ORCID per profile without choosing among conflicts.

    :param rows: Original candidate rows for matched Scopus profiles.
    :return: ORCIDs keyed by Scopus author ID; missing or conflicting evidence is omitted.
    """
    if ORCID not in rows:
        return {}
    values = rows[ORCID].str.strip().str.upper()
    valid = values.str.fullmatch(r"[0-9]{4}(?:-[0-9]{4}){2}-[0-9]{3}[0-9X]", na=False)
    pairs = rows[[AUTHOR_ID]].assign(**{ORCID: values}).loc[valid].drop_duplicates()
    unambiguous = pairs.drop_duplicates(subset=AUTHOR_ID, keep=False)
    return dict(zip(unambiguous[AUTHOR_ID], unambiguous[ORCID], strict=True))


def _index_structured_profile_names(rows: pd.DataFrame) -> dict[str, StructuredProfileName]:
    """Keep a structured surname only if all nonempty normalized values agree.

    :param rows: Original rows for matched profiles; affiliations may repeat names.
    :return: Names keyed by Scopus ID, with ambiguous given names omitted.
    """
    if SURNAME not in rows:
        return {}
    names = rows.reindex(columns=[AUTHOR_ID, SURNAME, GIVEN_NAME]).drop_duplicates()
    names[GIVEN_NAME] = names[GIVEN_NAME].fillna("").map(strip_parenthesized_given_name_text)
    for column in (SURNAME, GIVEN_NAME):
        names[column] = (
            names[column]
            .fillna("")
            .map(lambda value: " ".join(normalize_person_name(value).split()))
        )
    result: dict[str, StructuredProfileName] = {}
    for author_id, group in names.groupby(AUTHOR_ID, sort=False):
        surnames = set(group[SURNAME]) - {""}
        if len(surnames) == 1:
            given_names = set(group[GIVEN_NAME]) - {""}
            result[str(author_id)] = StructuredProfileName(
                next(iter(surnames)), next(iter(given_names)) if len(given_names) == 1 else ""
            )
    return result


def _validate_article_authors(frame: pd.DataFrame) -> pd.DataFrame:
    """Project article evidence fields and validate their schema.

    :param frame: Caller- or file-provided article-author data.
    :return: Validated evidence columns, preserving their source ordering.
    """
    projected = frame.loc[
        :,
        [column for column in ARTICLE_AUTHOR_EVIDENCE_INPUT_COLUMNS if column in frame.columns],
    ]
    return ArticleAuthorEvidenceSchema.validate(projected, lazy=True)


def _validate_article_references(frame: pd.DataFrame) -> pd.DataFrame:
    """Project citation-edge fields and validate their schema.

    :param frame: Caller- or file-provided citation edges.
    :return: Validated citation columns, preserving their source ordering.
    """
    projected = frame.loc[
        :,
        [column for column in ARTICLE_REFERENCE_INPUT_COLUMNS if column in frame.columns],
    ]
    return ArticleReferenceSchema.validate(projected, lazy=True)
