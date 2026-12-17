# Copyright © 2026 TU Wien

"""Identify authorship roles and build role-specific regression outcomes."""

from .positions import (
    AUTHORSHIP_POSITION_VALUES,
    SINGLE_FIRST_LAST_POSITIONS,
    AuthorshipPosition,
    decode_authorship_positions,
    publication_authorship_positions,
)

__all__ = [
    "AUTHORSHIP_POSITION_VALUES",
    "SINGLE_FIRST_LAST_POSITIONS",
    "AuthorshipPosition",
    "decode_authorship_positions",
    "publication_authorship_positions",
]
