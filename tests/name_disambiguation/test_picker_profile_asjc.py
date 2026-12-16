# Copyright © 2026 TU Wien

"""Verify that recovering missing profile metadata only affects final selection."""

import pandas as pd
import pytest

from acib.name_disambiguation.input.loading import _index_picker_profile_asjc
from acib.name_disambiguation.service import disambiguate_batches


@pytest.mark.parametrize(
    ("raw", "other_code", "selected"),
    [("", None, ["9901"]), ("[]", 3304, []), ('[{"code": 1700}]', None, []), ("bad", None, [])],
)
def test_profile_recovery_only_uses_empty_rows_and_unambiguous_same_id_codes(
    raw: str, other_code: int | None, selected: list[str]
) -> None:
    """Keep conflicted, malformed, and nonempty source evidence unchanged.

    :param raw: Profile evidence in the fictional matching row.
    :param other_code: Optional conflicting code in the external export.
    :param selected: Expected automatic selection, or no selection.
    """
    rows = [{"author_id": 9901, "subject_areas": '[{"code": 1202}]'}]
    if other_code is not None:
        rows.append({"author_id": 9901, "subject_areas": f'[{{"code": {other_code}}}]'})
    rows.append({"author_id": 9902, "subject_areas": '[{"code": 1202}]'})
    external = _index_picker_profile_asjc(pd.DataFrame(rows))
    authors = pd.DataFrame(
        [
            {
                "sc_id": "fictional",
                "author_id": "9901",
                "eid": "fictional-profile",
                "name": "Telvora, Elina",
                "indexed_name": "Telvora E.",
                "given_name": "Elina",
                "surname": "Telvora",
                "researcher_name": "Telvora, Elina",
                "inferred_asjc_codes": "1202",
                "subject_areas": raw,
                "name_variants": "[]",
                "publication_range": "[2001, 2001]",
            }
        ]
    )
    (before,) = disambiguate_batches(authors)
    (after,) = disambiguate_batches(authors, picker_profile_asjc=external)

    assert before.final_selection.selected_author_ids == []
    assert after.final_selection.selected_author_ids == selected
    pd.testing.assert_frame_equal(before.decisions, after.decisions)
    pd.testing.assert_frame_equal(before.clusters, after.clusters)
    assert authors["subject_areas"].tolist() == [raw]
