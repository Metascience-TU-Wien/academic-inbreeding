# Copyright © 2026 TU Wien

"""Name matching algorithms and researcher-to-author orchestration."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd
import structlog

from acib.common.names import (
    normalize_person_name,
    surname_compatible,
)
from acib.constants import (
    AFFILIATION_ID,
    AUTHOR_ID,
    EID,
    GIVEN_NAME,
    RESEARCHER_ID,
    SURNAME,
    UNIVERSITY_NAME,
)
from acib.name_matching.constants import (
    AUTHOR_COLUMNS,
    AUTHOR_NAME,
    AUTHOR_NAME_PREFIX,
    MAPPING_ID,
    MATCH_PRIORITY,
    NAME,
    PARENT_AFFILIATION_COLUMNS,
    PERSON_FULLNAME,
    RESEARCHER_COLUMNS,
    RESEARCHER_GIVEN_NAME,
    RESEARCHER_NAME,
    RESEARCHER_SURNAME,
)
from acib.name_matching.preprocessing import format_names
from acib.name_matching.strategies import compound as _compound
from acib.name_matching.strategies.approximate import (
    find_fuzzy_matches,
    fuzzy_name_merge,
    names_match,
    normalize_name,
    token_set_ratio,
)
from acib.name_matching.strategies.compound import compound_name_merge
from acib.name_matching.strategies.containment import containment_name_merge
from acib.name_matching.strategies.exact import exact_name_merge

__all__ = [
    "ResearcherMatchResult",
    "compound_name_merge",
    "containment_name_merge",
    "exact_name_merge",
    "find_fuzzy_matches",
    "fuzzy_name_merge",
    "match_researchers",
    "names_match",
    "normalize_name",
    "simple_name_merge",
    "token_set_ratio",
]

# Keep the existing imports used by the disambiguation picker.
_first_full_given_name = _compound._first_full_given_name
_structured_variant_match = _compound._structured_variant_match

_logger = structlog.getLogger(__name__)
_INPUT_RESEARCHER_GIVEN_NAME_COLUMN = "_input_researcher_given_name"
_INPUT_RESEARCHER_SURNAME_COLUMN = "_input_researcher_surname"
_WESTERN_SURNAME_PARTICLES = {"van", "von", "de", "der", "den", "la", "le", "di", "da", "del"}


def simple_name_merge(
    researcher_df: pd.DataFrame,
    author_df: pd.DataFrame,
    *,
    enable_given_name_aliases: bool = False,
) -> pd.DataFrame:
    """Combine exact, containment, fuzzy, and compound matches by legacy priority.

    :param researcher_df: Researcher records.
    :param author_df: Author candidate records.
    :param enable_given_name_aliases: Enable the source's opt-in alias rules.
    :return: Deduplicated matches, with the strongest strategy ranked first.
    """
    exact = exact_name_merge(researcher_df, author_df)
    containment = containment_name_merge(researcher_df, author_df)
    fuzzy = fuzzy_name_merge(researcher_df, author_df)
    compound = compound_name_merge(
        researcher_df, author_df, enable_given_name_aliases=enable_given_name_aliases
    )
    for frame, priority in ((exact, 1), (containment, 2), (fuzzy, 3), (compound, 4)):
        frame[MATCH_PRIORITY] = priority
    result = pd.concat([exact, containment, fuzzy, compound], ignore_index=True).loc[
        :, lambda frame: ~frame.columns.str.startswith("_")
    ]
    dedupe = [column for column in (RESEARCHER_ID, AUTHOR_ID, AFFILIATION_ID) if column in result]
    if dedupe:
        result = result.drop_duplicates(dedupe)
    entities = [column for column in (RESEARCHER_ID, EID) if column in result]
    result = result.sort_values(MATCH_PRIORITY)
    if entities:
        result = result.drop_duplicates(subset=entities)
    return result.sort_values(RESEARCHER_ID).reset_index(drop=True)


@dataclass(frozen=True)
class ResearcherMatchResult:
    """Matching results for matched, unmatched, and candidate researcher rows."""

    matched: pd.DataFrame
    possibilities: pd.DataFrame
    unmatched: pd.DataFrame

    @property
    def has_unmatched(self) -> bool:
        """Return whether any researcher was left unmatched."""
        return not self.unmatched.empty


def _preprocess_name_frame(frame: pd.DataFrame, *, researcher: bool) -> pd.DataFrame:
    """Apply the source name formatter and adapt its fields for matching.

    :param frame: Researcher or candidate-author rows.
    :param researcher: Whether the rows represent researchers.
    :return: Rows with source-compatible normalized name fields.
    """
    result = frame.copy()
    if researcher:
        result[_INPUT_RESEARCHER_GIVEN_NAME_COLUMN] = result.get(
            RESEARCHER_GIVEN_NAME, pd.Series("", index=result.index)
        )
        result[_INPUT_RESEARCHER_SURNAME_COLUMN] = result.get(
            RESEARCHER_SURNAME, pd.Series("", index=result.index)
        )
        if PERSON_FULLNAME in result:
            result[NAME] = result[PERSON_FULLNAME]
        else:
            result[NAME] = (
                result.get(RESEARCHER_GIVEN_NAME, "").astype(str)
                + " "
                + result.get(RESEARCHER_SURNAME, "").astype(str)
            )
        result[GIVEN_NAME] = result.get(RESEARCHER_GIVEN_NAME, pd.Series("", index=result.index))
        result = format_names(result)
        result[RESEARCHER_GIVEN_NAME] = result[GIVEN_NAME]
        result[RESEARCHER_SURNAME] = result[SURNAME]
        # The corrected input contains the historical source's post-swap Vetmed
        # name components, so they are used directly rather than swapped here.
        if UNIVERSITY_NAME in result:
            corrected_vetmed = result[UNIVERSITY_NAME].eq("Vet meduni Wien")
            result.loc[corrected_vetmed, RESEARCHER_GIVEN_NAME] = result.loc[
                corrected_vetmed, _INPUT_RESEARCHER_GIVEN_NAME_COLUMN
            ]
            result.loc[corrected_vetmed, RESEARCHER_SURNAME] = result.loc[
                corrected_vetmed, _INPUT_RESEARCHER_SURNAME_COLUMN
            ]
        result = result.drop(
            columns=[_INPUT_RESEARCHER_GIVEN_NAME_COLUMN, _INPUT_RESEARCHER_SURNAME_COLUMN]
        )
    else:
        if AUTHOR_NAME in result:
            if NAME not in result:
                result[NAME] = result[AUTHOR_NAME]
            else:
                display_name = result[NAME].astype("string").str.strip()
                missing_display_name = display_name.isna() | display_name.eq("")
                result.loc[missing_display_name, NAME] = result.loc[
                    missing_display_name, AUTHOR_NAME
                ]
        elif NAME not in result:
            result[NAME] = ""
        result = format_names(result)
        split = result[NAME].astype(str).str.split(",", n=1, expand=True)
        split = split.reindex(columns=[0, 1], fill_value="")
        split_surname = split[0].fillna("").str.strip()
        split_given = split[1].fillna("").str.strip()
        structured_surname = result.get(SURNAME, pd.Series(pd.NA, index=result.index))
        structured_given = result.get(GIVEN_NAME, pd.Series(pd.NA, index=result.index))
        compatible = structured_surname.notna() & structured_surname.astype(str).str.strip().ne("")
        compatible &= split_surname.ne("")
        compatible &= pd.Series(
            [
                surname_compatible(str(left), str(right))
                for left, right in zip(structured_surname, split_surname, strict=True)
            ],
            index=result.index,
        )
        final_surname = split_surname.copy()
        final_given = split_given.copy()
        for index in result.index[compatible]:
            surname_options = [split_surname.at[index], str(structured_surname.at[index])]
            given_options = [split_given.at[index], str(structured_given.at[index])]
            final_surname.at[index] = max(surname_options, key=len)
            final_given.at[index] = max(given_options, key=len)
        result[SURNAME] = final_surname
        result[GIVEN_NAME] = final_given
        result[AUTHOR_NAME] = result.apply(
            lambda row: f"{normalize_person_name(str(row[SURNAME]))}, "
            f"{normalize_person_name(str(row[GIVEN_NAME]))}".strip(", "),
            axis=1,
        )
        valid = result[SURNAME].astype(str).str.strip().ne("")
        valid &= result[GIVEN_NAME].astype(str).str.strip().ne("")
        result = result.loc[valid]
    if researcher:
        result[RESEARCHER_NAME] = result.apply(
            lambda row: f"{normalize_person_name(str(row[RESEARCHER_SURNAME]))}, "
            f"{normalize_person_name(str(row[RESEARCHER_GIVEN_NAME]))}".strip(", "),
            axis=1,
        )
    return result.reset_index(drop=True)


def _western_name_to_comma_format(value: object) -> str:
    """Convert source display names to the legacy ``surname, given`` form."""
    if pd.isna(value) or not str(value).strip():
        return ""
    name = re.sub(r"\s+", " ", str(value).strip())
    name = re.sub(r"(?<=\.)(?=[A-ZÄÖÜ])", " ", name)
    if "," in name:
        surname, given = name.split(",", 1)
        return f"{surname.strip()}, {given.strip()}"
    tokens = name.split()
    if len(tokens) == 1:
        return f"{tokens[0]}, "
    if tokens[0].lower() in _WESTERN_SURNAME_PARTICLES:
        index = 1
        while index < len(tokens) and tokens[index].lower() in _WESTERN_SURNAME_PARTICLES:
            index += 1
        if index < len(tokens) and tokens[index][0].isupper() and not tokens[index].endswith("."):
            index += 1
        return f"{' '.join(tokens[:index])}, {' '.join(tokens[index:])}"
    surname_tokens = [tokens[-1]]
    index = len(tokens) - 2
    while index >= 0 and tokens[index].lower() in _WESTERN_SURNAME_PARTICLES:
        surname_tokens.insert(0, tokens[index])
        index -= 1
    return f"{' '.join(surname_tokens)}, {' '.join(tokens[:index + 1])}"


def _possibilities(researchers: pd.DataFrame, authors: pd.DataFrame) -> pd.DataFrame:
    """Construct prefix-blocked author possibilities for each researcher."""
    frame = researchers.copy()
    frame[AUTHOR_NAME_PREFIX] = frame[RESEARCHER_NAME].astype("string").str[:3]
    author_names = authors[AUTHOR_NAME].astype("string")
    for column in (AUTHOR_ID, AUTHOR_NAME):
        frame[column] = frame[AUTHOR_NAME_PREFIX].apply(
            lambda prefix, column=column: authors.loc[
                author_names.str.startswith(prefix, na=False), column
            ].tolist()
        )
    frame = frame.explode([AUTHOR_ID, AUTHOR_NAME]).reset_index(drop=True)
    repeated_columns = frame.columns.difference([RESEARCHER_ID, AUTHOR_NAME, AUTHOR_ID])
    repeated = frame.groupby(RESEARCHER_ID).cumcount().ne(0)
    frame.loc[repeated, repeated_columns] = pd.NA
    return frame


def _safe_concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate non-empty result frames, returning an empty frame if needed.

    :param frames: Per-organization result frames.
    :return: Their concatenated rows, or an empty frame when all are empty.
    """
    non_empty_frames = [frame for frame in frames if not frame.empty]
    if not non_empty_frames:
        return pd.DataFrame()
    return pd.concat(non_empty_frames, ignore_index=True)


def match_researchers(
    researcher_df: pd.DataFrame,
    author_df: pd.DataFrame,
    org_mapping: dict[str, list[int | str]] | None = None,
    *,
    enable_given_name_aliases: bool = False,
    enable_organisation_filter: bool = True,
    max_workers: int = 3,
) -> ResearcherMatchResult:
    """Match researcher names to source-author profiles.

    :param researcher_df: Researcher rows containing names and organization.
    :param author_df: Candidate author rows.
    :param org_mapping: Optional organization-to-affiliation identifiers.
    :param enable_given_name_aliases: Enable conservative given-name aliases.
    :param enable_organisation_filter: Restrict candidates to mapped organizations.
    :param max_workers: Retained pipeline setting; matching currently runs in-process.
    :return: Matched, candidate, and unmatched row sets.
    """
    del max_workers
    researchers = _preprocess_name_frame(researcher_df, researcher=True)
    authors = _preprocess_name_frame(author_df, researcher=False)
    if org_mapping and enable_organisation_filter:
        if AFFILIATION_ID in authors:
            parent_ids = pd.Series(pd.NA, index=authors.index)
            for column in PARENT_AFFILIATION_COLUMNS:
                if column in authors:
                    parent_ids = parent_ids.combine_first(authors[column])
            authors[MAPPING_ID] = parent_ids.combine_first(authors[AFFILIATION_ID])
        results = []
        for organization, mapped_ids in org_mapping.items():
            _logger.info("Matching researchers for organization", organization=organization)
            selected_researchers = (
                researchers.loc[researchers[UNIVERSITY_NAME].str.lower().eq(organization.lower())]
                if UNIVERSITY_NAME in researchers
                else researchers.iloc[0:0]
            )
            if selected_researchers.empty:
                _logger.info(
                    "Skipping organization without researchers",
                    organization=organization,
                )
                continue
            selected_researchers = selected_researchers.drop_duplicates(
                subset=RESEARCHER_NAME
            ).sort_values(RESEARCHER_NAME, kind="mergesort")
            selected_authors = (
                authors.loc[authors[MAPPING_ID].isin(mapped_ids)]
                if MAPPING_ID in authors
                else authors.iloc[0:0]
            )
            selected_researchers = selected_researchers.loc[
                :, selected_researchers.columns.intersection(RESEARCHER_COLUMNS)
            ]
            selected_authors = selected_authors.loc[
                :, selected_authors.columns.intersection(AUTHOR_COLUMNS)
            ]
            result = _match_frames(
                selected_researchers, selected_authors, enable_given_name_aliases
            )
            _logger.info(
                "Finished organization matching",
                organization=organization,
                matched_researchers=len(result.matched),
                total_researchers=len(result.matched) + len(result.unmatched),
            )
            results.append(result)
        _logger.info("Aggregating organization match results", organization_count=len(results))
        matched = _safe_concat([result.matched for result in results])
        unmatched = _safe_concat([result.unmatched for result in results])
        possibilities = _safe_concat([result.possibilities for result in results])
        return ResearcherMatchResult(matched, possibilities, unmatched)
    researchers = researchers.loc[:, researchers.columns.intersection(RESEARCHER_COLUMNS)]
    authors = authors.loc[:, authors.columns.intersection(AUTHOR_COLUMNS)]
    result = _match_frames(researchers, authors, enable_given_name_aliases)
    _logger.info(
        "Finished matching",
        matched_researchers=len(result.matched),
        total_researchers=len(result.matched) + len(result.unmatched),
    )
    return result


def _match_frames(
    researchers: pd.DataFrame, authors: pd.DataFrame, aliases: bool
) -> ResearcherMatchResult:
    matched = simple_name_merge(researchers, authors, enable_given_name_aliases=aliases)
    matched_ids = matched[RESEARCHER_ID].dropna().unique() if RESEARCHER_ID in matched else []
    unmatched = researchers.loc[~researchers[RESEARCHER_ID].isin(matched_ids)]
    return ResearcherMatchResult(matched, _possibilities(researchers, authors), unmatched)
