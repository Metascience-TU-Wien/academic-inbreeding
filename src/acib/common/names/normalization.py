# Copyright © 2026 TU Wien

"""Normalize name spelling and split person names into components."""

from __future__ import annotations

import re
import unicodedata

try:
    import regex
except ModuleNotFoundError:  # pragma: no cover - optional acceleration
    regex = None


def normalize_person_name(name: str) -> str:
    """Normalize a name using the pipeline's transliteration rules.

    :param name: Raw person-name component.
    :return: Lowercase normalized text with punctuation and diacritics removed.
    """
    if not name or not name.strip():
        return ""
    try:
        name = name.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    name = unicodedata.normalize("NFKD", name)
    replacements = {
        "ä": "a",
        "ö": "o",
        "ü": "u",
        "Ä": "A",
        "Ö": "O",
        "Ü": "U",
        "ß": "ss",
        "ć": "c",
        "Ş": "S",
        "ae": "a",
        "oe": "o",
        "ue": "u",
        "Ae": "A",
        "Oe": "O",
        "Ue": "U",
    }
    for source, replacement in replacements.items():
        name = name.replace(source, replacement)
    for source, replacement in (
        ("æ", "a"),
        ("ø", "o"),
        ("å", "a"),
        ("Æ", "A"),
        ("Ø", "O"),
        ("Å", "A"),
    ):
        name = name.replace(source, replacement)
    name = "".join(character for character in name if not unicodedata.combining(character))
    if regex is not None:
        name = regex.sub(r"\p{Pd}+", " ", name)
        name = regex.sub(r"\s+", " ", name)
    else:
        name = re.sub(r"[-\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]+", " ", name)
        name = re.sub(r"\s+", " ", name)
    name = "".join(
        character
        for character in name
        if unicodedata.category(character).startswith("L") or character.isspace()
    )
    return name.lower()


def split_name(name: str, separator: str = ",") -> tuple[str | None, str | None]:
    """Split a normalized ``surname, given`` name.

    :param name: Full name in comma-separated surname-first form.
    :param separator: Delimiter used between surname and given name.
    :return: Lowercase surname and given name, or ``(None, None)`` if unsplittable.
    """
    if not isinstance(name, str) or not name or "," not in name:
        return None, None
    surname, given = name.split(sep=separator, maxsplit=1)
    return surname.strip().lower(), given.strip().lower()


def surname_tokens(surname: str) -> set[str]:
    """Return separator-delimited surname tokens."""
    return set(re.split(r"[-\s]+", surname))


def given_tokens(given_name: str) -> set[str]:
    return {token.rstrip(".") for token in re.split(r"[-\s]+", given_name) if token}
