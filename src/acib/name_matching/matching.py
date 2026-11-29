# Copyright © 2026 TU Wien

"""Name matching algorithms and researcher-to-author orchestration."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher

import pandas as pd
import structlog
from fuzzywuzzy import fuzz

from acib.common.names import (
    compound_match,
    given_name_compatible,
    normalize_person_name,
    split_name,
    surname_compatible,
    surname_match_keys,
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
    _SPLIT_GIVEN_NAME_COLUMN,
    _SPLIT_SURNAME_COLUMN,
    AUTHOR_COLUMNS,
    AUTHOR_NAME,
    AUTHOR_NAME_PREFIX,
    MAPPING_ID,
    MATCH_PRIORITY,
    NAME,
    NAME_VARIANTS,
    PARENT_AFFILIATION_COLUMNS,
    PERSON_FULLNAME,
    RESEARCHER_COLUMNS,
    RESEARCHER_GIVEN_NAME,
    RESEARCHER_NAME,
    RESEARCHER_SURNAME,
)
from acib.name_matching.preprocessing import format_names

_logger = structlog.getLogger(__name__)
_NORMALIZED_NAME_COLUMN = "norm_name"
_INPUT_RESEARCHER_GIVEN_NAME_COLUMN = "_input_researcher_given_name"
_INPUT_RESEARCHER_SURNAME_COLUMN = "_input_researcher_surname"
_P4_DISPLACED_GIVEN_NAME_ROLE_TOKENS = frozenset({"bernadette", "johann"})
_METADATA_ARTIFACTS = frozenset({"and", "und", "wien"})
_P4_SURNAME_FIELD_ARTIFACTS = frozenset(
    {"and", "und", "wien", "graz", "boku", "gasteditor", "institute", "instituts"}
)
_FUZZY_TOKEN_SIMILARITY_THRESHOLD = 0.8
_FUZZY_CANDIDATE_OVERLAP_THRESHOLD = 0.5
_FUZZY_NAME_STOPWORDS = frozenset(
    {
        "prof",
        "dr",
        "ing",
        "dipl",
        "von",
        "der",
        "van",
        "de",
        "la",
        "und",
        "für",
        "applied",
        "mathematics",
        "rezensiert",
    }
)


def normalize_name(name: str) -> list[str]:
    """Tokenize a name for the fuzzy candidate guardrails."""
    name = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", name.lower())).strip()
    return [
        token for token in name.split() if len(token) >= 3 and token not in _FUZZY_NAME_STOPWORDS
    ]


def token_set_ratio(left: str, right: str) -> float:
    """Return the legacy FuzzyWuzzy token-set score."""
    return float(fuzz.token_set_ratio(left, right))


def names_match(
    name_a: str,
    name_b: str,
    min_shared_tokens: int = 2,
    min_fuzzy_ratio: int = 90,
) -> tuple[bool, float]:
    """Match researcher and candidate names using compatible name evidence.

    For explicit surname-first names, substantive candidate surname tokens
    must be accounted for by the researcher name. This check intentionally
    makes the relocated-surname path directional: researcher names are passed
    first and candidate names second.

    :param name_a: Researcher name.
    :param name_b: Candidate author name.
    :param min_shared_tokens: Minimum number of shared normalized tokens.
    :param min_fuzzy_ratio: Minimum mean token similarity, on a 0–100 scale.
    :return: Whether both name parts are compatible and the best score.
    """
    if not name_a or not name_b:
        return False, 0.0

    title_sequences = (
        ("univ", "prof"),
        ("dr", "rer", "nat"),
        ("dr", "med"),
        ("dr", "techn"),
        ("dipl", "ing"),
        ("ph", "d"),
        ("m", "sc"),
        ("b", "sc"),
        ("m", "a"),
        ("m", "b", "a"),
        ("s", "j"),
        ("o", "p"),
    )
    single_titles = {
        "di",
        "dipl",
        "ing",
        "maga",
        "mag",
        "dr",
        "prof",
        "phd",
        "msc",
        "bsc",
        "ma",
        "mba",
        "sj",
        "op",
    }
    ambiguous_suffixes = {("di",), ("d", "i"), ("m", "a"), ("s", "j"), ("o", "p")}

    def strip_titles(value: str) -> str:
        """Remove recognized title tokens at name boundaries."""
        parts = [part.strip() for part in value.split(",")]
        tokens_by_part = [normalize_person_name(part).split() for part in parts]

        # Remove titles from the outside edges, including title-only comma
        # components. Ambiguous suffixes are removed only when a real name
        # remains in another component.
        changed = True
        while changed:
            changed = False
            for index in (0, len(parts) - 1):
                tokens = tokens_by_part[index]
                if not tokens:
                    continue
                matched = 0
                for sequence in sorted(title_sequences, key=len, reverse=True):
                    if index == 0 and tuple(tokens[: len(sequence)]) == sequence:
                        matched = len(sequence)
                        break
                    if index == len(parts) - 1 and tuple(tokens[-len(sequence) :]) == sequence:
                        matched = len(sequence)
                        break
                if matched:
                    if index == 0:
                        tokens_by_part[index] = tokens[matched:]
                    else:
                        tokens_by_part[index] = tokens[:-matched]
                    changed = True
                    break

                token = tokens[0] if index == 0 else tokens[-1]
                if token in single_titles:
                    remaining = tokens[1:] if index == 0 else tokens[:-1]
                    if remaining or len(parts) > 1:
                        tokens_by_part[index] = remaining
                        changed = True
                        break

                if index == len(parts) - 1 and len(parts) > 1:
                    suffix = tuple(tokens[-2:]) if len(tokens) >= 2 else tuple(tokens)
                    if suffix in ambiguous_suffixes and any(tokens_by_part[:-1]):
                        tokens_by_part[index] = tokens[: -len(suffix)]
                        changed = True
                        break

        remaining_parts = [" ".join(tokens) for tokens in tokens_by_part if tokens]
        if len(remaining_parts) > 1:
            return ", ".join(remaining_parts)
        return remaining_parts[0] if remaining_parts else ""

    name_a = strip_titles(name_a)
    name_b = strip_titles(name_b)
    if not name_a or not name_b:
        return False, 0.0

    if "," in name_a and "," in name_b:
        source_surname, source_given = _name_variants(name_a)[0]
        candidate_surname, _ = _name_variants(name_b)[0]
        substantive_candidate_surname = tuple(
            token for token in candidate_surname if len(token) > 1
        )
        explained_surname = _matching_name_tokens(
            substantive_candidate_surname,
            source_surname + source_given,
            min_coverage=1.0,
        )
        if substantive_candidate_surname and len(explained_surname) < len(
            substantive_candidate_surname
        ):
            return False, 0.0

    best_score = 0.0
    for surname_a, given_a in _name_variants(name_a):
        for surname_b, given_b in _name_variants(name_b):
            for candidate_surname, candidate_given in (
                (surname_b, given_b),
                (given_b, surname_b),
            ):
                surname_scores = _matching_name_tokens(
                    surname_a,
                    candidate_surname,
                    allow_initials=True,
                    min_coverage=0.5,
                )
                given_scores = _matching_name_tokens(
                    given_a,
                    candidate_given,
                    allow_initials=True,
                )
                full_given_a = tuple(token for token in given_a if len(token) > 1)
                full_given_candidate = tuple(token for token in candidate_given if len(token) > 1)
                if (
                    full_given_a
                    and full_given_candidate
                    and not _matching_name_tokens(full_given_a, full_given_candidate)
                ):
                    continue
                if not surname_scores or not given_scores:
                    continue
                if len(surname_scores) + len(given_scores) < min_shared_tokens:
                    continue
                score = (
                    sum(surname_scores) / len(surname_scores)
                    + sum(given_scores) / len(given_scores)
                ) / 2
                best_score = max(best_score, score)

            best_score = max(
                best_score,
                _relocated_surname_score(
                    surname_a,
                    given_a,
                    surname_b,
                    given_b,
                    min_shared_tokens=min_shared_tokens,
                ),
                _relocated_surname_score(
                    surname_b,
                    given_b,
                    surname_a,
                    given_a,
                    min_shared_tokens=min_shared_tokens,
                ),
            )
            full_a = surname_a + given_a
            full_b = surname_b + given_b
            surname_evidence_a = _matching_name_tokens(
                surname_a, full_b, allow_initials=False, min_coverage=0.5
            )
            surname_evidence_b = _matching_name_tokens(
                surname_b, full_a, allow_initials=False, min_coverage=0.5
            )
            full_given_evidence = _matching_name_tokens(
                given_a,
                given_b,
                allow_initials=False,
            )
            evidence_scores = surname_evidence_a + surname_evidence_b + full_given_evidence
            effective_shared_tokens = max(
                len(surname_evidence_a),
                len(surname_evidence_b),
            ) + len(full_given_evidence)
            if (
                surname_evidence_a
                and surname_evidence_b
                and full_given_evidence
                and effective_shared_tokens >= min_shared_tokens
            ):
                best_score = max(best_score, sum(evidence_scores) / len(evidence_scores))
    matched = best_score >= min_fuzzy_ratio
    if matched and "," in name_a and "," in name_b:
        surname_a, given_a = _name_variants(name_a)[0]
        surname_b, given_b = _name_variants(name_b)[0]
        if surname_a == surname_b:
            full_given_a = tuple(token for token in given_a if len(token) > 1)
            full_given_b = tuple(token for token in given_b if len(token) > 1)
            full_given_scores = _matching_name_tokens(
                full_given_a,
                full_given_b,
                min_coverage=0.0,
            )
            if (
                full_given_a
                and full_given_b
                and not any(score >= 85.0 for score in full_given_scores)
            ):
                return False, 0.0
    if matched:
        return True, best_score

    fallback_score = _compound_surname_fallback_score(
        name_a,
        name_b,
        min_shared_tokens=min_shared_tokens,
    )
    return fallback_score >= min_fuzzy_ratio, max(best_score, fallback_score)


def _compound_surname_fallback_score(
    name_a: str,
    name_b: str,
    *,
    min_shared_tokens: int,
) -> float:
    """Score names whose compound-surname components are parsed differently.

    Only explicit comma-delimited surname fields are considered. At least one
    surname component must appear in both surname fields, and at least one
    additional component must have shifted into the opposite given-name field.

    :param name_a: First title-stripped candidate name.
    :param name_b: Second title-stripped candidate name.
    :param min_shared_tokens: Minimum matched surname and given-name evidence.
    :return: Best fallback score, or zero when the alignment is unsupported.
    """
    variants_a = _name_variants(name_a)
    variants_b = _name_variants(name_b)
    if not variants_a or not variants_b or "," not in name_a or "," not in name_b:
        return 0.0

    best_score = 0.0
    surname_particles = {"de", "del", "da", "dos", "van", "von", "la", "der"}
    for surname_a, given_a in variants_a:
        for surname_b, given_b in variants_b:
            surname_set_a = set(surname_a)
            surname_set_b = set(surname_b)
            shared_surname = {
                token
                for token in surname_set_a & surname_set_b
                if len(token) >= 3 and token not in surname_particles
            }
            if not shared_surname:
                continue

            shifted_a = (surname_set_a - surname_set_b) & set(given_b)
            shifted_b = (surname_set_b - surname_set_a) & set(given_a)
            if not shifted_a and not shifted_b:
                continue

            remaining_given_a = tuple(token for token in given_a if token not in shifted_b)
            remaining_given_b = tuple(token for token in given_b if token not in shifted_a)
            full_given_a = tuple(token for token in remaining_given_a if len(token) > 1)
            full_given_b = tuple(token for token in remaining_given_b if len(token) > 1)
            full_scores = _matching_name_tokens(
                full_given_a,
                full_given_b,
                min_coverage=0.0,
            )
            if full_given_a and full_given_b and not any(score >= 85.0 for score in full_scores):
                continue

            given_scores = full_scores or _matching_name_tokens(
                remaining_given_a,
                remaining_given_b,
                allow_initials=True,
                min_coverage=0.0,
            )
            if not given_scores:
                continue
            if len(shared_surname) + len(given_scores) < min_shared_tokens:
                continue

            evidence = [100.0] * len(shared_surname) + given_scores
            best_score = max(best_score, sum(evidence) / len(evidence))
    return best_score


def _relocated_surname_score(
    source_surname: tuple[str, ...],
    source_given: tuple[str, ...],
    candidate_surname: tuple[str, ...],
    candidate_given: tuple[str, ...],
    *,
    min_shared_tokens: int,
) -> float:
    """Score a surname appearing as a trailing token in the other name.

    :param source_surname: Surname tokens from the source name.
    :param source_given: Given-name tokens that may end with the surname.
    :param candidate_surname: Surname from the second record.
    :param candidate_given: Given-name tokens from the second record.
    :param min_shared_tokens: Minimum number of matched name tokens.
    :return: Best supported score, or zero if the structure does not match.
    """
    if len(source_given) < 2 or not candidate_surname:
        return 0.0

    best_score = 0.0
    for suffix_start in range(1, len(source_given)):
        relocated_surname = source_given[suffix_start:]
        substantive_candidate_surname = tuple(
            token for token in candidate_surname if len(token) > 1
        )
        accounted_surname_tokens = _matching_name_tokens(
            substantive_candidate_surname,
            source_surname + source_given,
            min_coverage=1.0,
        )
        if substantive_candidate_surname and len(accounted_surname_tokens) < len(
            substantive_candidate_surname
        ):
            continue
        surname_scores = _matching_name_tokens(
            relocated_surname,
            candidate_surname,
        )
        given_scores = _matching_name_tokens(
            source_given[:suffix_start],
            candidate_given,
            allow_initials=True,
        )
        full_source_given = tuple(token for token in source_given if len(token) > 1)
        full_candidate_given = tuple(token for token in candidate_given if len(token) > 1)
        if (
            full_source_given
            and full_candidate_given
            and not _matching_name_tokens(full_source_given, full_candidate_given)
        ):
            continue
        if (
            not surname_scores
            or not given_scores
            or len(surname_scores) + len(given_scores) < min_shared_tokens
        ):
            continue
        score = (
            sum(surname_scores) / len(surname_scores) + sum(given_scores) / len(given_scores)
        ) / 2
        best_score = max(best_score, score)
    return best_score


def _name_variants(name: str) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Return plausible surname/given-name partitions for a name.

    Comma-delimited inputs provide an explicit surname. For names without a
    comma, both outer-token surname interpretations are considered.

    :param name: Original name string.
    :return: Ordered surname and given-name token pairs.
    """
    if "," in name:
        surname, given = name.split(",", maxsplit=1)
        return [
            (
                _name_tokens(surname),
                _name_tokens(given, allow_initials=True),
            )
        ]

    tokens = _name_tokens(name, allow_initials=True)
    if len(tokens) < 2:
        return []
    return [
        ((tokens[0],), tokens[1:]),
        ((tokens[-1],), tokens[:-1]),
    ]


def _name_tokens(value: str, *, allow_initials: bool = False) -> tuple[str, ...]:
    """Normalize name-part tokens without dropping meaningful initials.

    :param value: Surname or given-name text.
    :param allow_initials: Whether single-letter given-name initials are kept.
    :return: Unique tokens in source order.
    """
    tokens = normalize_person_name(value).split()
    return tuple(
        dict.fromkeys(
            token
            for token in tokens
            if token not in _FUZZY_NAME_STOPWORDS and (len(token) > 1 or allow_initials)
        )
    )


def _fuzzy_candidate_tokens(name: str) -> set[str]:
    """Return blocking tokens including one-letter name initials.

    :param name: Candidate name.
    :return: Normalized tokens suitable for fuzzy-candidate indexing.
    """
    return set(_name_tokens(name, allow_initials=True))


def _matching_name_tokens(
    left: tuple[str, ...],
    right: tuple[str, ...],
    *,
    allow_initials: bool = False,
    min_coverage: float = _FUZZY_TOKEN_SIMILARITY_THRESHOLD,
) -> list[float]:
    """Return one-to-one fuzzy token matches covering most of the shorter part.

    :param left: Tokens from the first parsed name part.
    :param right: Tokens from the second parsed name part.
    :param allow_initials: Whether a one-letter token can match a full token.
    :param min_coverage: Required coverage of the shorter token sequence.
    :return: Similarity scores, or an empty list when parts are incompatible.
    """
    if not left or not right:
        return []

    candidates: list[tuple[float, int, int]] = []
    for index_left, token_left in enumerate(left):
        for index_right, token_right in enumerate(right):
            if token_left == token_right:
                score = 100.0
            elif allow_initials and min(len(token_left), len(token_right)) == 1:
                score = 90.0 if token_left[0] == token_right[0] else 0.0
            elif min(len(token_left), len(token_right)) >= 3:
                score = SequenceMatcher(None, token_left, token_right).ratio() * 100
            else:
                score = 0.0
            if score >= _FUZZY_TOKEN_SIMILARITY_THRESHOLD * 100:
                candidates.append((score, index_left, index_right))

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_left: set[int] = set()
    used_right: set[int] = set()
    scores: list[float] = []
    for score, index_left, index_right in candidates:
        if index_left not in used_left and index_right not in used_right:
            used_left.add(index_left)
            used_right.add(index_right)
            scores.append(score)

    if len(scores) / min(len(left), len(right)) < min_coverage:
        return []
    return scores


def find_fuzzy_matches(
    name: str,
    author_df: pd.DataFrame,
    name_col: str,
    min_ratio: float = 100,
    author_names: list[str] | None = None,
    author_tokens_by_row: list[set[str]] | None = None,
    author_token_index: dict[str, list[int]] | None = None,
) -> list[str]:
    """Return names passing the legacy guarded token-set matching rule.

    ``min_ratio`` and the optional blocking index are retained for API
    compatibility; the historical call path applies :func:`names_match`'s
    default score threshold.
    """
    del min_ratio
    if not name or not name.strip():
        return []
    if author_names is None or author_tokens_by_row is None or author_token_index is None:
        author_names = [getattr(row, name_col) for row in author_df.itertuples()]
        candidate_indices: range | list[int] = range(len(author_names))
    else:
        tokens = _fuzzy_candidate_tokens(name)
        if not tokens:
            return []
        counts: Counter[int] = Counter()
        for token in tokens:
            counts.update(author_token_index.get(token, ()))
        candidate_indices = []
        for index, count in counts.items():
            tokens_for_author = author_tokens_by_row[index]
            if (
                tokens_for_author
                and count >= 2
                and count / min(len(tokens), len(tokens_for_author))
                >= _FUZZY_CANDIDATE_OVERLAP_THRESHOLD
            ):
                candidate_indices.append(index)
        candidate_indices.sort()
    matches: list[str] = []
    for index in candidate_indices:
        candidate = author_names[index]
        if candidate and candidate.strip() and names_match(name, " ".join(candidate.split()))[0]:
            matches.append(candidate)
    return matches


def fuzzy_name_merge(
    researcher_df: pd.DataFrame,
    author_df: pd.DataFrame,
    author_col: str = AUTHOR_NAME,
    researcher_col: str = RESEARCHER_NAME,
) -> pd.DataFrame:
    """Join researcher and author rows whose names pass guarded fuzzy matching.

    :param researcher_df: Researcher records.
    :param author_df: Author candidate records.
    :param author_col: Candidate-name column.
    :param researcher_col: Researcher-name column.
    :return: Merged rows for accepted fuzzy matches.
    """
    key = _NORMALIZED_NAME_COLUMN
    researcher, author = (
        researcher_df.reset_index(drop=True).copy(),
        author_df.reset_index(drop=True).copy(),
    )
    researcher[key] = researcher[researcher_col].str.lower().str.strip()
    author[key] = author[author_col].astype("string").str.lower().str.strip()
    author_names = author[key].fillna("").astype(str).tolist()
    tokens_by_row = [_fuzzy_candidate_tokens(name) for name in author_names]
    token_index: dict[str, list[int]] = defaultdict(list)
    for index, tokens in enumerate(tokens_by_row):
        for token in tokens:
            token_index[token].append(index)
    researcher[key] = researcher[key].apply(
        lambda value: find_fuzzy_matches(
            value,
            author,
            key,
            author_names=author_names,
            author_tokens_by_row=tokens_by_row,
            author_token_index=token_index,
        )
    )
    researcher = researcher.explode(key).reset_index(drop=True)
    result = researcher.merge(author, on=key, how="inner", suffixes=("_researcher", "_author"))
    return result.drop(columns=[key])


def exact_name_merge(researcher_df: pd.DataFrame, author_df: pd.DataFrame) -> pd.DataFrame:
    """Merge names equal after lowercase and surrounding-whitespace normalization.

    :param researcher_df: Researcher records.
    :param author_df: Author candidate records.
    :return: Inner-joined exact matches.
    """
    researcher, author = researcher_df.copy(), author_df.copy()
    EXACT_NAME_COLUMN = "_exact"
    researcher[EXACT_NAME_COLUMN] = (
        researcher[RESEARCHER_NAME].astype("string").str.lower().str.strip()
    )
    author[EXACT_NAME_COLUMN] = author[AUTHOR_NAME].astype("string").str.lower().str.strip()
    return researcher.merge(author, on=EXACT_NAME_COLUMN, how="inner")


def _split_name_column(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    if frame.empty:
        frame[[_SPLIT_SURNAME_COLUMN, _SPLIT_GIVEN_NAME_COLUMN]] = None
    else:
        frame[[_SPLIT_SURNAME_COLUMN, _SPLIT_GIVEN_NAME_COLUMN]] = frame[column].apply(
            lambda value: pd.Series(split_name(value))
        )
    return frame


def containment_name_merge(researcher_df: pd.DataFrame, author_df: pd.DataFrame) -> pd.DataFrame:
    """Match equal surnames when one given-name token set contains the other.

    :param researcher_df: Researcher records.
    :param author_df: Author candidate records.
    :return: Rows satisfying the containment rule.
    """
    researcher = _split_name_column(researcher_df.copy(), RESEARCHER_NAME)
    author = _split_name_column(author_df.copy(), AUTHOR_NAME)
    candidates = researcher.merge(author, on=_SPLIT_SURNAME_COLUMN, how="inner")
    if candidates.empty:
        return candidates
    contained = candidates.apply(
        lambda row: _given_name_contained(
            row[f"{_SPLIT_GIVEN_NAME_COLUMN}_x"], row[f"{_SPLIT_GIVEN_NAME_COLUMN}_y"]
        ),
        axis=1,
    )
    return candidates.loc[contained]


def _given_name_contained(left: str, right: str) -> bool:
    left_tokens, right_tokens = set(left.split()), set(right.split())
    return bool(
        left_tokens
        and right_tokens
        and (left_tokens.issubset(right_tokens) or right_tokens.issubset(left_tokens))
    )


def compound_name_merge(
    researcher_df: pd.DataFrame,
    author_df: pd.DataFrame,
    *,
    enable_given_name_aliases: bool = False,
) -> pd.DataFrame:
    """Match compound surnames, multi-part given names, and initials.

    :param researcher_df: Researcher records.
    :param author_df: Author candidate records.
    :param enable_given_name_aliases: Enable the source's opt-in alias rules.
    :return: Rows satisfying compound-name compatibility.
    """
    authors, researchers = author_df.copy(), researcher_df.copy()
    if authors.empty or researchers.empty:
        return authors.iloc[0:0].copy()
    SURNAME_TEMP_COLUMN = "_s"
    GIVEN_TEMP_COLUMN = "_g"
    SURNAME_TOKEN_TEMP_COLUMN = "_st"
    GIVEN_TOKEN_TEMP_COLUMN = "_g_split"
    authors[[SURNAME_TEMP_COLUMN, GIVEN_TEMP_COLUMN]] = authors[AUTHOR_NAME].apply(
        lambda value: pd.Series(split_name(value))
    )
    researchers[[SURNAME_TEMP_COLUMN, GIVEN_TEMP_COLUMN]] = researchers[RESEARCHER_NAME].apply(
        lambda value: pd.Series(split_name(value))
    )
    authors[SURNAME_TOKEN_TEMP_COLUMN] = authors[SURNAME_TEMP_COLUMN].apply(
        lambda value: list(surname_match_keys(value)) if isinstance(value, str) else []
    )
    researchers[SURNAME_TOKEN_TEMP_COLUMN] = researchers[SURNAME_TEMP_COLUMN].apply(
        lambda value: list(surname_match_keys(value)) if isinstance(value, str) else []
    )
    author_expanded = authors.explode(SURNAME_TOKEN_TEMP_COLUMN)
    researcher_expanded = researchers.explode(SURNAME_TOKEN_TEMP_COLUMN)
    swapped = author_expanded.copy()
    swapped[GIVEN_TOKEN_TEMP_COLUMN] = swapped[GIVEN_TEMP_COLUMN].str.split(" ")
    swapped = (
        swapped.explode(GIVEN_TOKEN_TEMP_COLUMN)
        .drop(columns=SURNAME_TOKEN_TEMP_COLUMN)
        .rename(columns={GIVEN_TOKEN_TEMP_COLUMN: SURNAME_TOKEN_TEMP_COLUMN})
    )
    author_expanded = pd.concat([author_expanded, swapped], ignore_index=True)
    candidates = researcher_expanded.merge(
        author_expanded, on=SURNAME_TOKEN_TEMP_COLUMN, how="inner", suffixes=("_r", "_a")
    )
    mask = candidates.apply(
        lambda row: compound_match(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            enable_given_name_aliases=enable_given_name_aliases,
        )
        or _p4_fused_compound_surname_match(row[RESEARCHER_NAME], row[AUTHOR_NAME])
        or _p4_surname_spelling_match(row[RESEARCHER_NAME], row[AUTHOR_NAME])
        or _structured_variant_match(
            row[RESEARCHER_NAME],
            row,
            enable_given_name_aliases=enable_given_name_aliases,
        )
        or _misassigned_name_component_match(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            enable_given_name_aliases=enable_given_name_aliases,
        )
        or _p4_metadata_initial_match(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            raw_given_name=row.get(f"{GIVEN_NAME}_a", row.get(GIVEN_NAME)),
        )
        or _p4_full_name_surname_metadata_match(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            raw_given_name=row.get(f"{GIVEN_NAME}_a", row.get(GIVEN_NAME)),
        ),
        axis=1,
    )
    metadata_artifact_match = candidates.apply(
        lambda row: _p4_surname_field_artifact_match(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            raw_given_name=row.get(f"{GIVEN_NAME}_a", row.get(GIVEN_NAME)),
        ),
        axis=1,
    )
    invalid_artifact_position = candidates.apply(
        lambda row: _p4_invalid_surname_artifact_position(
            row[RESEARCHER_NAME],
            row[AUTHOR_NAME],
            raw_given_name=row.get(f"{GIVEN_NAME}_a", row.get(GIVEN_NAME)),
        ),
        axis=1,
    )
    matches = (
        candidates.loc[(mask | metadata_artifact_match) & ~invalid_artifact_position]
        if not candidates.empty
        else candidates.copy()
    )
    return matches.drop(
        columns=[column for column in matches.columns if column.startswith("_")]
    ).reset_index(drop=True)


def _p4_surname_field_artifact_match(
    researcher_name: str,
    author_name: str,
    *,
    raw_given_name: object = None,
) -> bool:
    """Match a complete researcher name shifted behind one known surname artifact.

    :param researcher_name: Researcher name in surname-first format.
    :param author_name: Candidate author name in surname-first format.
    :param raw_given_name: Structured candidate given-name field, when present.
    :return: Whether the exact artifact field-shift structure matches.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    candidate_surname, parsed_candidate_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, candidate_surname, parsed_candidate_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert candidate_surname is not None and parsed_candidate_given is not None

    surname_tokens = normalize_person_name(researcher_surname).split()
    given_tokens = normalize_person_name(researcher_given).split()
    candidate_surname_tokens = normalize_person_name(candidate_surname).split()
    if (
        not surname_tokens
        or not given_tokens
        or any(len(token) == 1 for token in (*surname_tokens, *given_tokens))
        or len(candidate_surname_tokens) != 1
        or candidate_surname_tokens[0] not in _P4_SURNAME_FIELD_ARTIFACTS
    ):
        return False

    candidate_given = (
        raw_given_name.strip()
        if isinstance(raw_given_name, str) and raw_given_name.strip()
        else parsed_candidate_given
    )
    candidate_given_tokens = normalize_person_name(candidate_given).split()
    return candidate_given_tokens == [*given_tokens, *surname_tokens]


def _p4_invalid_surname_artifact_position(
    researcher_name: str,
    author_name: str,
    *,
    raw_given_name: object = None,
) -> bool:
    """Reject recognized field artifacts outside their exact supported structure.

    :param researcher_name: Researcher name in surname-first format.
    :param author_name: Candidate author name in surname-first format.
    :param raw_given_name: Structured candidate given-name field, when present.
    :return: Whether a metadata-like field shift lacks a supported alignment.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    author_surname, parsed_author_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, author_surname, parsed_author_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert author_surname is not None and parsed_author_given is not None

    candidate_given = (
        raw_given_name.strip()
        if isinstance(raw_given_name, str) and raw_given_name.strip()
        else parsed_author_given
    )
    candidate_surname_tokens = normalize_person_name(author_surname).split()
    candidate_given_tokens = normalize_person_name(candidate_given).split()
    researcher_full_name = [
        *normalize_person_name(researcher_given).split(),
        *normalize_person_name(researcher_surname).split(),
    ]
    surname_artifact = (
        len(candidate_surname_tokens) == 1
        and candidate_surname_tokens[0] in _P4_SURNAME_FIELD_ARTIFACTS
    )
    given_artifact = any(token in _P4_SURNAME_FIELD_ARTIFACTS for token in candidate_given_tokens)
    complete_name_in_given = candidate_given_tokens == researcher_full_name
    if not (surname_artifact or given_artifact or complete_name_in_given):
        return False
    if _p4_surname_field_artifact_match(
        researcher_name,
        author_name,
        raw_given_name=raw_given_name,
    ):
        return False
    return not (
        _p4_metadata_initial_match(
            researcher_name,
            author_name,
            raw_given_name=raw_given_name,
        )
        or _p4_full_name_surname_metadata_match(
            researcher_name,
            author_name,
            raw_given_name=raw_given_name,
        )
    )


def _p4_fused_compound_surname_match(researcher_name: str, author_name: str) -> bool:
    """Recover an exact fused compound surname with one complete shifted component.

    :param researcher_name: Researcher name in surname-first format.
    :param author_name: Candidate author name in surname-first format.
    :return: Whether all surname and given-name components align exactly.
    """
    for left, right in ((researcher_name, author_name), (author_name, researcher_name)):
        researcher_surname, researcher_given = split_name(left)
        candidate_surname, candidate_given = split_name(right)
        if not all((researcher_surname, researcher_given, candidate_surname, candidate_given)):
            continue
        assert researcher_surname is not None and researcher_given is not None
        assert candidate_surname is not None and candidate_given is not None
        surname_tokens = normalize_person_name(researcher_surname).split()
        given_tokens = normalize_person_name(researcher_given).split()
        candidate_surname_tokens = normalize_person_name(candidate_surname).split()
        candidate_given_tokens = normalize_person_name(candidate_given).split()
        if len(surname_tokens) < 2 or not all(
            token for token in (*surname_tokens, *given_tokens, *candidate_surname_tokens)
        ):
            continue

        shifted_tokens = [
            token
            for token in candidate_surname_tokens
            if token in given_tokens and token not in surname_tokens
        ]
        remaining_surname = [
            token for token in candidate_surname_tokens if token not in shifted_tokens
        ]
        expected_fused_surname = "".join(surname_tokens)
        aligned_given = [token for token in given_tokens if token not in shifted_tokens]
        if (
            shifted_tokens
            and remaining_surname == [expected_fused_surname]
            and candidate_given_tokens == aligned_given
        ):
            return True
    return False


def _p4_surname_spelling_match(researcher_name: str, author_name: str) -> bool:
    """Match only the approved ``rn``/``m`` and ``de``/``den`` surname variants.

    All other surname components and the ordered given-name components must
    match exactly; at most one ``rn``/``m`` substitution is allowed.

    :param researcher_name: Researcher name in surname-first format.
    :param author_name: Candidate author name in surname-first format.
    :return: Whether one of the constrained P4 surname variants matches.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    author_surname, author_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, author_surname, author_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert author_surname is not None and author_given is not None
    if (
        normalize_person_name(researcher_given).split()
        != normalize_person_name(author_given).split()
    ):
        return False

    left = normalize_person_name(researcher_surname).split()
    right = normalize_person_name(author_surname).split()
    if len(left) != len(right) or not left:
        return False
    differences = [
        (first, second) for first, second in zip(left, right, strict=True) if first != second
    ]
    if len(differences) != 1:
        return False

    first, second = differences[0]
    if (first, second) in {("de", "den"), ("den", "de")}:
        return True
    return (first.count("rn") == 1 and first.replace("rn", "m") == second) or (
        second.count("rn") == 1 and second.replace("rn", "m") == first
    )


def _p4_full_name_surname_metadata_match(
    researcher_name: str,
    author_name: str,
    *,
    raw_given_name: object = None,
) -> bool:
    """Match an exact full-name sequence misplaced in the surname field.

    The candidate surname must be exactly the researcher's complete given-name
    tokens followed by the complete surname tokens. Its given-name field must
    contain exactly one recognized metadata-artifact token.

    :param researcher_name: Researcher name in surname-first form.
    :param author_name: Candidate Scopus name in surname-first form.
    :param raw_given_name: Unnormalized structured candidate given-name field.
    :return: Whether the exact misplaced-name structure is supported.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    author_surname, parsed_author_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, author_surname, parsed_author_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert author_surname is not None and parsed_author_given is not None

    given_tokens = normalize_person_name(researcher_given).split()
    surname_tokens = normalize_person_name(researcher_surname).split()
    candidate_surname_tokens = normalize_person_name(author_surname).split()
    if not given_tokens or not surname_tokens or any(len(token) == 1 for token in given_tokens):
        return False
    if candidate_surname_tokens != [*given_tokens, *surname_tokens]:
        return False

    candidate_given = (
        raw_given_name.strip()
        if isinstance(raw_given_name, str) and raw_given_name.strip()
        else parsed_author_given
    )
    candidate_given_tokens = normalize_person_name(candidate_given).split()
    return len(candidate_given_tokens) == 1 and candidate_given_tokens[0] in _METADATA_ARTIFACTS


def _p4_metadata_initial_match(
    researcher_name: str,
    author_name: str,
    *,
    raw_given_name: object = None,
) -> bool:
    """Match positional initials with narrowly identified Scopus metadata artifacts.

    The candidate surname must exactly equal the researcher surname after
    existing name normalization. Supported structures are either a complete
    sequence of positional given-name initials preceded by a leading
    conjunction, or positional exact-prefix abbreviations with explicit
    punctuation evidence. This helper is reached only after existing P4 rules
    reject the pair.

    :param researcher_name: Researcher name in surname-first form.
    :param author_name: Candidate Scopus name in surname-first form.
    :param raw_given_name: Unnormalized structured candidate given-name field.
    :return: Whether the constrained metadata/initial pattern matches.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    author_surname, parsed_author_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, author_surname, parsed_author_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert author_surname is not None and parsed_author_given is not None
    if normalize_person_name(researcher_surname) != normalize_person_name(author_surname):
        return False

    full_names = normalize_person_name(researcher_given).split()
    if not full_names or any(len(token) == 1 for token in full_names):
        return False
    candidate_given = (
        raw_given_name.strip()
        if isinstance(raw_given_name, str) and raw_given_name.strip()
        else parsed_author_given
    )
    raw_tokens = re.findall(r"[^\W_]+\.?", candidate_given, flags=re.UNICODE)
    normalized_tokens = [normalize_person_name(token) for token in raw_tokens]
    if any(not token for token in normalized_tokens):
        return False

    if (
        len(normalized_tokens) == len(full_names) + 1
        and normalized_tokens[0] in {"and", "und"}
        and all(len(token) == 1 for token in normalized_tokens[1:])
    ):
        return normalized_tokens[1:] == [name[0] for name in full_names]

    if len(normalized_tokens) != len(full_names):
        return False
    explicit_initial_evidence = any(
        len(token.rstrip(".")) == 1 and token.endswith(".") for token in raw_tokens
    )
    if not explicit_initial_evidence:
        return False
    abbreviations = [token.rstrip(".") for token in raw_tokens]
    return all(
        1 <= len(abbreviation) < len(full_name) and full_name.startswith(abbreviation.casefold())
        for abbreviation, full_name in zip(abbreviations, full_names, strict=True)
    )


def _misassigned_name_component_match(
    researcher_name: str,
    author_name: str,
    *,
    enable_given_name_aliases: bool,
) -> bool:
    """Recognize a narrowly supported Scopus surname/given-name field shift.

    The researcher's complete surname followed immediately by the first
    fully spelled given name must occur, in order, at the start of the Scopus
    given-name component. Every token in the Scopus surname component must be
    in the P4-only given-name-role registry. The registry establishes only a
    plausible name role; existing given-name compatibility rules still validate
    the reconstructed given-name tokens.

    :param researcher_name: Researcher name in surname-first form.
    :param author_name: Scopus name in surname-first form.
    :param enable_given_name_aliases: Whether existing name aliases are enabled.
    :return: Whether the exact structural reconstruction is supported.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    author_surname, author_given = split_name(author_name)
    if not all((researcher_surname, researcher_given, author_surname, author_given)):
        return False
    assert researcher_surname is not None and researcher_given is not None
    assert author_surname is not None and author_given is not None

    researcher_surname_tokens = tuple(normalize_person_name(researcher_surname).split())
    researcher_given_tokens = tuple(normalize_person_name(researcher_given).split())
    author_surname_tokens = tuple(normalize_person_name(author_surname).split())
    author_given_tokens = tuple(normalize_person_name(author_given).split())
    if not all(
        (
            researcher_surname_tokens,
            researcher_given_tokens,
            author_surname_tokens,
            author_given_tokens,
        )
    ):
        return False

    first_full_given_name = next(
        (token for token in researcher_given_tokens if len(token) > 1),
        None,
    )
    if first_full_given_name is None:
        return False

    expected_given_prefix = (*researcher_surname_tokens, first_full_given_name)
    if author_given_tokens[: len(expected_given_prefix)] != expected_given_prefix:
        return False
    if any(token not in _P4_DISPLACED_GIVEN_NAME_ROLE_TOKENS for token in author_surname_tokens):
        return False

    reconstructed_given_tokens = author_given_tokens[len(researcher_surname_tokens) :]
    researcher_full_given_names = tuple(
        token for token in researcher_given_tokens if len(token) > 1
    )
    for token in reconstructed_given_tokens:
        if len(token) > 1:
            if not any(
                given_name_compatible(
                    token,
                    researcher_token,
                    enable_given_name_aliases=enable_given_name_aliases,
                )
                for researcher_token in researcher_full_given_names
            ):
                return False
        elif token not in {name[0] for name in researcher_full_given_names} | {
            name for name in researcher_given_tokens if len(name) == 1
        }:
            return False

    return True


def _structured_variant_match(
    researcher_name: str,
    author_row: pd.Series,
    *,
    enable_given_name_aliases: bool,
) -> bool:
    """Match only structured alternatives whose first full given name agrees.

    Scopus can preserve a better complete-name record than an initial-only
    primary display. A conflicting fully spelled primary first name blocks the
    variant, and positional first-name agreement prevents an unrelated shared
    middle name from making an alternative sufficient evidence.

    :param researcher_name: Parsed researcher name.
    :param author_row: Candidate-author record.
    :param enable_given_name_aliases: Whether configured aliases are enabled.
    :return: Whether a structured name or recorded variant supports P4 matching.
    """
    researcher_surname, researcher_given = split_name(researcher_name)
    if not researcher_surname or not researcher_given:
        return False
    researcher_first = _first_full_given_name(researcher_given)
    if not researcher_first:
        return False
    primary_surname, primary_given = split_name(str(author_row.get(AUTHOR_NAME, "")))
    if not primary_surname or not primary_given:
        return False
    primary_first = _first_full_given_name(primary_given)
    if primary_first and primary_first != researcher_first:
        return False

    alternatives: list[tuple[object, object]] = []
    alternatives.append(
        (
            author_row.get(f"{SURNAME}_a", author_row.get(SURNAME)),
            author_row.get(f"{GIVEN_NAME}_a", author_row.get(GIVEN_NAME)),
        )
    )
    raw_variants = author_row.get(NAME_VARIANTS)
    if isinstance(raw_variants, str):
        try:
            raw_variants = json.loads(raw_variants)
        except json.JSONDecodeError:
            raw_variants = []
    if isinstance(raw_variants, list):
        alternatives.extend(
            (variant.get("surname"), variant.get("given_name"))
            for variant in raw_variants
            if isinstance(variant, dict)
        )

    for surname, given in alternatives:
        if not isinstance(surname, str) or not isinstance(given, str):
            continue
        surname = surname.strip()
        given = given.strip()
        if not surname or not given:
            continue
        if _first_full_given_name(given) != researcher_first:
            continue
        if compound_match(
            researcher_name,
            f"{surname}, {given}",
            enable_given_name_aliases=enable_given_name_aliases,
        ):
            return True
    return False


def _first_full_given_name(value: str) -> str:
    """Return the first given-name token only when it is fully spelled.

    :param value: Given-name component.
    :return: First normalized full token, or an empty string when it is initial-only.
    """
    tokens = _name_tokens(value, allow_initials=True)
    return tokens[0] if tokens and len(tokens[0]) > 1 else ""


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
    particles = {"van", "von", "de", "der", "den", "la", "le", "di", "da", "del"}
    if tokens[0].lower() in particles:
        index = 1
        while index < len(tokens) and tokens[index].lower() in particles:
            index += 1
        if index < len(tokens) and tokens[index][0].isupper() and not tokens[index].endswith("."):
            index += 1
        return f"{' '.join(tokens[:index])}, {' '.join(tokens[index:])}"
    surname_tokens = [tokens[-1]]
    index = len(tokens) - 2
    while index >= 0 and tokens[index].lower() in particles:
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
