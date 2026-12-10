# Copyright © 2026 TU Wien

"""Check authorship roles and the backward-compatible professor-article contract."""

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from acib.regression.authorship import publication_authorship_positions
from acib.regression.constants import AUTHORSHIP_POSITIONS
from acib.regression.schemas import ProfessorArticleOutputSchema


@pytest.mark.parametrize(
    ("slots", "selected", "expected"),
    [
        ([], {"10"}, []),
        (["10"], {"10"}, ["single"]),
        (["10", None, "20"], {"10"}, ["first"]),
        ([None, "10", None], {"10"}, ["middle"]),
        (["20", None, "10"], {"10"}, ["last"]),
        (["20", "10"], {"10"}, ["last"]),
        (["10", "20"], {"10", "20"}, ["first", "last"]),
        (["20", "10", "30", "20"], {"10", "30"}, ["middle", "middle"]),
        (["10", "10"], {"10"}, ["first", "last"]),
        ([None], {"10"}, []),
    ],
)
def test_positions_use_all_original_author_slots(
    slots: list[str | None], selected: set[str], expected: list[str]
) -> None:
    """Keep author slot order, unknown slots, and all matched roles."""
    assert publication_authorship_positions(slots, selected) == expected


@pytest.fixture
def professor_article() -> pd.DataFrame:
    """Provide one synthetic row compatible with old professor-article artifacts."""
    return pd.DataFrame(
        {
            "eid": ["fictional-paper"],
            "author_ids": ["10"],
            "sc_id": [1],
            "title": ["Full Prof."],
            "is_inbred": [False],
        }
    )


@pytest.mark.parametrize("positions", [[], ["first", "last"], '["single"]'])
def test_article_schema_accepts_role_lists_and_persisted_json(
    professor_article: pd.DataFrame, positions: list[str] | str
) -> None:
    """Accept old tables and both representations of the new column."""
    ProfessorArticleOutputSchema.validate(professor_article, lazy=True)
    annotated = professor_article.assign(**{AUTHORSHIP_POSITIONS: [positions]})
    ProfessorArticleOutputSchema.validate(annotated, lazy=True)


@pytest.mark.parametrize("positions", [None, "first", '{"role":"last"}', ["senior"], [1]])
def test_article_schema_rejects_invalid_authorship_roles(
    professor_article: pd.DataFrame, positions: object
) -> None:
    """Reject missing or unsupported values when the additive column is present."""
    annotated = professor_article.assign(**{AUTHORSHIP_POSITIONS: [positions]})
    with pytest.raises(SchemaErrors, match=AUTHORSHIP_POSITIONS):
        ProfessorArticleOutputSchema.validate(annotated, lazy=True)
