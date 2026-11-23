# Copyright © 2026 TU Wien

import pytest

from acib.name_disambiguation import gender


@pytest.fixture
def synthetic_gender_lexicon(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install isolated synthetic tokens for deterministic gender tests."""
    monkeypatch.setattr(gender, "_AMBIGUOUS_GIVEN_NAMES", {"syntheticneutral"})
    monkeypatch.setattr(
        gender,
        "_GENDER_BY_NAME",
        {"syntheticfemale": "female", "syntheticmale": "male"},
    )


def test_gender_detection_uses_synthetic_given_name_tokens(
    synthetic_gender_lexicon: None,
) -> None:
    assert gender.infer_gender_from_given_name("SyntheticFemale").gender == "female"
    assert gender.infer_gender_from_given_name("SyntheticMale").gender == "male"
    assert gender.infer_gender_from_given_name("SyntheticNeutral").gender == "ambiguous"
    assert gender.infer_gender_from_given_name("UnknownToken").gender == "unknown"


def test_gender_detection_parses_synthetic_full_names_and_initials(
    synthetic_gender_lexicon: None,
) -> None:
    assert gender.infer_gender_from_full_name("SyntheticFamily, SyntheticFemale").gender == "female"
    assert gender.infer_gender_from_full_name("SyntheticFamily, SyntheticMale").gender == "male"
    assert gender.infer_gender_from_given_name("SyntheticFemale Q.").gender == "female"
    assert gender.infer_gender_from_given_name("SyntheticFemale").gender == "female"


def test_gender_detection_keeps_unrecognized_name_tokens_neutral(
    synthetic_gender_lexicon: None,
) -> None:
    assert gender.infer_gender_from_given_name("UnknownToken").gender == "unknown"
    assert gender.infer_gender_from_given_name("SyntheticNeutral").gender == "ambiguous"
