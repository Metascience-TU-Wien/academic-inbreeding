# Copyright © 2026 TU Wien

"""Find and score approximate name matches (P3)."""

from __future__ import annotations

import re
from collections import (
    Counter,
    defaultdict,
)
from difflib import SequenceMatcher

import pandas as pd
from fuzzywuzzy import fuzz

from acib.common.names import normalize_person_name
from acib.name_matching.constants import (
    AUTHOR_NAME,
    RESEARCHER_NAME,
)
from acib.name_matching.strategies._tokens import (
    _FUZZY_NAME_STOPWORDS,
    _name_tokens,
)

_NORMALIZED_NAME_COLUMN = "norm_name"
_FUZZY_TOKEN_SIMILARITY_THRESHOLD = 0.8
_FUZZY_CANDIDATE_OVERLAP_THRESHOLD = 0.5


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
