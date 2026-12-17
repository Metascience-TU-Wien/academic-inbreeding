# Copyright © 2026 TU Wien

"""Verify how Disambiguation applies resolved Scopus history to evidence."""

from pathlib import Path

import pandas as pd
import pytest
from structlog.testing import capture_logs

from acib.constants import SURNAME_PREFERRED
from acib.name_disambiguation.affiliations.addresses import coauthor_address_pairs
from acib.name_disambiguation.config import (
    NameDisambiguationConfig,
    NameDisambiguationOutputs,
)
from acib.name_disambiguation.input.history import (
    canonicalize_candidates,
    scopus_aliases_from_profiles,
)
from acib.name_disambiguation.input.loading import prepare_name_disambiguation_inputs
from acib.name_disambiguation.scoring.context import build_publication_evidence_index
from acib.name_disambiguation.workflow import compute_name_disambiguation


def test_profile_history_logs_unusable_claims_without_applying_them() -> None:
    """Report a missing owner, a split alias, and a cycle with neither applied."""
    profiles = pd.DataFrame(
        {
            "author_id": [4102, 4103, 4104, 4105, None, 4111, 4111],
            "historical_identifier": [
                "[4101]",
                "[4101]",
                "[4105]",
                "[4104]",
                "[4106]",
                "[4110]",
                "[4110]",
            ],
        }
    )

    with capture_logs() as logs:
        aliases = scopus_aliases_from_profiles(profiles)

    assert aliases == {"4110": "4111"}
    warnings = {
        item["historical_author_id"]: item["reason"]
        for item in logs
        if item["log_level"] == "warning"
    }
    assert warnings.keys() == {"4101", "4104", "4105", "4106"}
    assert "conflicting targets" in warnings["4101"]
    assert "cycle" in warnings["4104"] and "cycle" in warnings["4105"]
    assert "missing target ID" in warnings["4106"]


@pytest.mark.parametrize(
    ("same_match", "profile_surname", "expected"),
    [
        (True, None, "Vossel-Darwen"),
        (False, "Vossel-Darwen", "Vossel-Darwen"),
        (False, None, None),
    ],
    ids=["active-match", "active-profile-with-preferred", "active-profile-without-preferred"],
)
def test_history_never_carries_a_retired_profiles_preferred_surname(
    same_match: bool, profile_surname: str | None, expected: str | None
) -> None:
    """Keep the active name if available, or discard the retired name."""
    matching = pd.DataFrame(
        [
            {"sc_id": 1, "author_id": 101, "priority": 1, SURNAME_PREFERRED: "Harlowe"},
            *(
                [{"sc_id": 1, "author_id": 102, "priority": 2, SURNAME_PREFERRED: "Vossel-Darwen"}]
                if same_match
                else []
            ),
        ]
    )
    active = pd.DataFrame({"author_id": [102], "name": ["Vossel, Nella"]})
    if profile_surname is not None:
        active[SURNAME_PREFERRED] = profile_surname

    result = canonicalize_candidates(matching, aliases={"101": "102"}, profiles=active)

    assert result["author_id"].tolist() == [102]
    actual = result.iloc[0][SURNAME_PREFERRED]
    if expected is None:
        assert pd.isna(actual)
    else:
        assert actual == expected


def test_history_retains_publication_and_citation_evidence_at_the_original_positions() -> None:
    """Unite EIDs across historical IDs without shifting author or affiliation slots."""
    articles = pd.DataFrame(
        [
            ("fictional-a", "4110;4101", "501;502", '[{"code": 3312}]'),
            ("fictional-a", "4102;4110", "503;501", '[{"code": 3320}]'),
            ("fictional-b", "4103;4101", "502;503", '[{"code": 3312}]'),
            ("fictional-c", "4104;4111", "504;505", "[]"),
            ("fictional-d", "4102;4112", "509", "[]"),
        ],
        columns=["eid", "author_ids", "author_afids", "subject_areas"],
    )
    citations = pd.DataFrame(
        [
            ("fictional-a", "fictional-c"),
            ("fictional-outside", "fictional-a"),
        ],
        columns=["citing_eid", "cited_eid"],
    )
    aliases = {"4101": "4103", "4102": "4103"}
    original = articles.copy(deep=True)

    index = build_publication_evidence_index(
        articles,
        article_reference_df=citations,
        candidate_author_ids={"4103", "4104"},
        author_aliases=aliases,
        index_addresses=True,
    )

    assert index is not None
    assert index.author_articles == {
        "4103": {"fictional-a", "fictional-b", "fictional-d"},
        "4104": {"fictional-c"},
    }
    assert index.author_specific_asjc_eids["4103"] == {"fictional-a", "fictional-b"}
    assert index.author_specific_asjc_shares["4103"] == {3312: 0.5, 3320: 1 / 6}
    assert index.author_publication_asjc_codes == {
        "4103": {"fictional-a": {3312, 3320}, "fictional-b": {3312}}
    }
    assert index.author_cited_references["4103"] == {"fictional-c"}
    assert index.citing_papers_by_cited_article["fictional-a"] == {"fictional-outside"}
    assert index.author_coauthor_ids["4103"] == {"4110", "4112"}
    assert index.article_address_rows["fictional-a"] == [
        ("4110;4101", "501;502"),
        ("4102;4110", "503;501"),
    ]
    assert index.article_address_rows["fictional-b"] == [("4103;4101", "502;503")]
    assert "fictional-d" not in index.article_address_rows
    assert coauthor_address_pairs(
        "4103",
        "4104",
        index.author_articles["4103"],
        index.article_address_rows,
        {
            "501": ("fictional-coauthor-city", "FIC"),
            "502": ("fictional-active-city", "FIC"),
            "503": ("fictional-historical-city", "FIC"),
            "509": ("fictional-unaligned-city", "FIC"),
        },
        author_aliases=aliases,
    ) == {("fictional-coauthor-city", "FIC")}
    pd.testing.assert_frame_equal(articles, original)


def test_collapsing_candidates_keeps_the_original_common_name_cutoff(tmp_path: Path) -> None:
    """Do not change name weights when removing a row at the frequency boundary."""
    profiles = pd.DataFrame(
        [
            {
                "sc_id": sc_id,
                "author_id": author_id,
                "priority": 1,
                "eid": f"fictional-profile-{author_id}",
                "name": f"{surname}, Rinola",
                "researcher_name": f"{surname}, Rinola",
                "author_name": f"{surname}, Rinola",
                "given_name": "Rinola",
                "surname": surname,
                "indexed_name": f"{surname} R.",
                "initials": "R",
                "publication_range": "[2020, 2024]",
                "name_variants": "[]",
                "subject_areas": "[]",
                "historical_identifier": "[4101]" if author_id == 4103 else "",
            }
            for sc_id, author_id, surname in [
                (1, 4101, "Zelmere"),
                (1, 4103, "Zelmere"),
                (1, 4104, "Zelmere"),
                *[(i, 4200 + i, "Velstrake") for i in range(2, 9)],
            ]
        ]
    )
    inputs = prepare_name_disambiguation_inputs(
        profiles,
        pd.DataFrame(columns=["eid", "author_ids"]),
        pd.DataFrame(columns=["citing_eid", "cited_eid"]),
    )
    config = NameDisambiguationConfig(
        matching_output=tmp_path / "matches.csv",
        article_author_file_path=tmp_path / "articles.csv",
        article_reference_file_path=tmp_path / "references.csv",
        outputs=NameDisambiguationOutputs(directory=tmp_path / "outputs"),
    )

    result = compute_name_disambiguation(inputs, config)

    assert len(result.pair_decisions) == 1
    row = result.pair_decisions.iloc[0]
    assert {row["left_author_id"], row["right_author_id"]} == {"4103", "4104"}
    assert {c["label"]: c["weight"] for c in row["components"]}["shared_first_name_general"] == 3.0
    assert row["raw_score"] == 3.0
    assert row["label"] == "possible_same_author"
    assert not config.outputs.directory.exists()
